"""Experiment 005: few-shot personalization from an athlete's earliest recorded runs.

Training split only; the held-out test set is never read (Exp 001's guarded loader).
Folds and metric are those of Experiments 001-004; the *targets* are new.

Every earlier experiment scored only targets with at least 10 prior comparable runs in
the window (frozen eligibility v2), so "short history" there meant a long history cut
short. Here the evaluation cohort (early-history eligibility e5-v1, experiment-specific;
the frozen rule and split are unchanged) is:

- a primary-tier comparable run of a training-split athlete, with at least one prior
  comparable run in the 182.625-day window and the newest within 60 days (as v2);
- with k <= 10 visible priors only if every comparable run the athlete has recorded
  before it is visible, so the k priors are the athlete's first k recorded comparable
  runs (first *recorded* in this dataset, not first ever);
- with k > 10, at most 10 random targets per athlete (bounded cost).

For outer fold f, models are fitted on the other folds as before (NN training folds
f+2..f+4, validation fold v = f+1). Conventional models: population ridge, Exp 001's
static offset, Exp 002's decayed offset, Exp 003's D, Exp 004's A and B (Exp 004's
tuned settings), B retuned on early-history validation targets (B_fs), and Exp 004's
trees retrained exactly (GBM_tok, GBM) plus trees trained and selected for few shots
(GBM_fs). Neural: Exp 003's network (NN, loaded), the same architecture trained for
few shots (NN_fs), and a compact few-shot architecture (FS), three seeds each.

Run with `python -m fitrec.hr.exp005 --config configs/exp005.json`.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import platform
import time
import warnings
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import FILTER_VERSION, EligibilityConfig, SplitConfig
from .baselines import personalized_offset
from .boosting import VARIANTS, SampleBlock, fit_boosting, predict_at
from .conventional import design, personal_coefficients, workout_moments
from .exp003 import EXTRA_COLUMNS as EXP003_COLUMNS
from .exp003 import FoldContext, strata_table, wrong_athlete_donors
from .exp003 import load_config as load_exp003_config
from .exp004 import Boosted, Shared, View, augmented_mask, capped_windows, matching_predict, tune_matching, best_params
from .exp004 import load_config as load_exp004_config
from .experiment import Exp001Config, _git_commit, build_samples, cluster_bootstrap, load_sequences, load_training_workouts, target_set
from .features import FEATURES, FeatureConfig
from .history import TOKEN_FIELDS, history_index, relation_features, workout_summaries
from .matching import MatchParams, aggregate, usual_speed_range, workout_profiles
from .nets import HistoryConditioned, TrainConfig, mlp, predict_workouts, set_determinism, train_history_model
from .temporal import TemporalGrid, target_offsets

log = logging.getLogger("fitrec.exp005")

EXTRA_COLUMNS = (*EXP003_COLUMNS, "recorded_runs_prior_n")
BINS = (("1", 1, 1), ("2-3", 2, 3), ("4-5", 4, 5), ("6-10", 6, 10), (">10", 11, None))


@dataclass(frozen=True)
class CohortConfig:
    """Early-history evaluation eligibility e5-v1 (the frozen v2 rule is unchanged)."""

    version: str = "e5-v1"
    max_days_since_prior: float = 60.0
    genuine_max_prior: int = 10          # k <= this: every recorded comparable prior must be visible
    long_targets_per_athlete: int = 10   # k > genuine_max_prior: random sample per athlete


@dataclass(frozen=True)
class Exp005Config:
    seed: int = 5
    bootstrap_reps: int = 2000
    cohort: CohortConfig = field(default_factory=CohortConfig)
    few_shot_val_max_prior: int = 5      # validation targets that tune B_fs, select GBM_fs, and stop NN_fs/FS
    truncate_prob: float = 0.6           # few-shot history augmentation (Exp 003: 0.3, keep uniform up to n)
    truncate_max: int = 10               # truncated histories keep 1..min(n, truncate_max) priors
    nn_seeds: tuple = (51, 52, 53)
    posthoc_patience: int = 10           # post hoc (added after fold 0): NN_fs_long, FS_long; 0 disables
    fs_basis: tuple = ("speed_120s", "grade_60s", "elapsed_min", "speed_600s")
    success_bins: tuple = (1, 3)         # pre-registered: k in [1, 3]
    success_margin_bpm: float = 0.3
    truncation_bins: tuple = ((1, 1), (2, 3), (4, 5), (6, 10))
    new_models: bool = True
    exp003_config: str = "configs/exp003.json"
    exp004_config: str = "configs/exp004.json"


def load_config(path: Path | None) -> Exp005Config:
    cfg = Exp005Config()
    if path is None:
        return cfg
    raw = json.loads(Path(path).read_text())

    def tup(v):
        return tuple(tup(x) for x in v) if isinstance(v, list) else v

    top = {k: tup(v) for k, v in raw.get("experiment", {}).items()}
    unknown = set(top) - {f.name for f in fields(Exp005Config)}
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    cohort = replace(cfg.cohort, **raw.get("cohort", {}))
    return replace(cfg, cohort=cohort, **top)


# Cohort --------------------------------------------------------------------------

def select_cohort(users: np.ndarray, n_window: np.ndarray, n_recorded: np.ndarray, days_since: np.ndarray,
                  cc: CohortConfig, seed: int) -> np.ndarray:
    """k (visible priors) for every selected target row, 0 for rows not selected.

    `n_window` counts comparable priors in the window, `n_recorded` all comparable
    priors the athlete recorded, `days_since` days from the newest prior's end.
    """
    k = np.asarray(n_window)
    ok = (k >= 1) & (days_since <= cc.max_days_since_prior)
    genuine = ok & (k <= cc.genuine_max_prior) & (n_recorded == k)
    rows = np.flatnonzero(ok & (k > cc.genuine_max_prior))
    shuffled = rows[np.random.default_rng(seed).permutation(len(rows))]
    rank = pd.Series(users[shuffled]).groupby(users[shuffled]).cumcount().to_numpy()
    long = np.zeros(len(k), dtype=bool)
    long[shuffled[rank < cc.long_targets_per_athlete]] = True
    return np.where(genuine | long, k, 0)


def bin_labels(k: np.ndarray) -> np.ndarray:
    out = np.full(len(k), "", dtype=object)
    for label, lo, hi in BINS:
        out[(k >= lo) & ((k <= hi) if hi is not None else True)] = label
    return out


def matched_donors(users: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each target, a target of another athlete in the same stratum (same number of priors)."""
    donor = np.arange(len(users))
    for value in np.unique(strata):
        idx = np.flatnonzero(strata == value)
        donor[idx] = idx[wrong_athlete_donors(users[idx], rng)]
    return donor


def capped_mask(mask: np.ndarray, rng: np.random.Generator, drop: float, truncate: float, max_keep: int) -> np.ndarray:
    """History augmentation for few shots: truncated histories keep 1..min(n, max_keep) most recent priors."""
    u = rng.random(len(mask))
    n = np.minimum(mask.sum(axis=1), max_keep)
    keep = (rng.random(len(mask)) * n).astype(int) + 1
    positions = np.arange(mask.shape[1])[None, :]
    cut = (u >= drop) & (u < drop + truncate)
    return mask & (u >= drop)[:, None] & ~(cut[:, None] & (positions >= keep[:, None]))


# Compact few-shot architecture -----------------------------------------------------

class FewShot(nn.Module):
    """Population network plus a low-dimensional personal correction, shrunk by evidence.

    HR = base(x) + sum_j theta_j u_j(x), with u = (1, a few standardized inputs). theta is
    read from attention-pooled history tokens (as in Exp 003's network) and multiplied by
    n / (n + kappa_j), a learned empirical-Bayes shrinkage in the number of priors n, so it
    is exactly zero without history and grows with evidence. The personal part can only
    shift and tilt the population response, which is the inductive bias for few shots.
    """

    def __init__(self, n_in: int, n_token: int, basis: list[int], cfg: TrainConfig, hr_mean: float, hr_std: float):
        super().__init__()
        h, p = cfg.token_hidden, len(basis) + 1
        self.token = nn.Sequential(nn.Linear(n_token, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.null = nn.Parameter(torch.zeros(h))
        self.score = nn.Linear(h, 1)
        self.to_theta = nn.Linear(h, p)
        self.log_kappa = nn.Parameter(torch.zeros(p))
        self.base = mlp(n_in, cfg.hidden, cfg.dropout)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.long))
        self.register_buffer("hr_mean", torch.tensor(hr_mean, dtype=torch.float32))
        self.register_buffer("hr_std", torch.tensor(hr_std, dtype=torch.float32))

    def encode(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = tokens.shape[0]
        h = torch.cat([self.null.expand(b, 1, -1), self.token(tokens)], dim=1)
        full_mask = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        attn = torch.softmax(self.score(h).squeeze(-1).masked_fill(~full_mask, float("-inf")), dim=1)
        pooled = (attn.unsqueeze(-1) * h).sum(dim=1)
        n = mask.sum(dim=1, keepdim=True).float()
        gate = n / (n + nn.functional.softplus(self.log_kappa))
        return gate * self.to_theta(pooled), attn

    def predict(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        u = torch.cat([torch.ones(len(x), 1), x[:, self.basis]], dim=1)
        return (self.base(x).squeeze(-1) + (theta * u).sum(dim=1)) * self.hr_std + self.hr_mean


# One fold ------------------------------------------------------------------------

NN_MODELS = ("NN", "NN_fs", "FS", "NN_fs_long", "FS_long")
POSTHOC = ["NN_fs_long", "FS_long"]
CONVENTIONAL = ["static", "decay60", "D", "A", "B", "B_fs", "GBM_tok", "GBM", "GBM_fs"]
NEURAL = ["NN", "NN_fs", "FS"]
MAIN = ["population_ridge", *CONVENTIONAL, *NEURAL]
TREES = ("GBM_tok", "GBM", "GBM_fs")
CONTROL_MODELS = ["static", "B", "B_fs", "GBM", "GBM_fs", "NN", "NN_fs", "FS"]
NULL_MODELS = ["GBM", "GBM_fs", "NN", "NN_fs", "FS"]
TRUNC_MODELS = ["static", "D", "B", "B_fs", "GBM_tok", "GBM", "GBM_fs", "NN", "NN_fs", "FS"]
OOR_MODELS = ["static", "B", "B_fs", "GBM", "GBM_fs", "NN", "NN_fs", "FS"]


class Evaluator:
    """Per-sample predictions of every model for one target set and any history view."""

    def __init__(self, fm: SimpleNamespace, ts):
        sh, ctx = fm.sh, fm.ctx
        self.fm, self.ts = fm, ts
        hist = ts.history
        self.rows = ts.targets["row"].to_numpy()
        self.resid4 = np.nan_to_num(ctx.fit4.resid_mean[hist["row"].to_numpy()])
        self.hrows = hist["row"].to_numpy()
        self.end_h, self.start_t = hist["end_ts"].to_numpy(), ts.targets["start_ts"].to_numpy()
        self.u_t = design(sh.samples.X[ts.in_target])
        self.block = SampleBlock(np.flatnonzero(ts.in_target), ts.t_idx)
        self.cells = {"A": sh.cells_a[ts.in_target], "B": sh.cells_b[ts.in_target]}
        self.ridge3_t = ctx.fit3.pred[ts.in_target]

    def own(self) -> View:
        return View(self.rows, self.fm.sh.mask[self.rows])

    def offsets(self, windows, names) -> dict:
        fm, ts, out = self.fm, self.ts, {}
        k4 = fm.ctx.fit4.k
        if "static" in names:
            out["static"] = ts.pred_t + personalized_offset(self.resid4, windows, k4, None)[ts.t_idx]
        if "decay60" in names:
            off = target_offsets(self.resid4, self.end_h, windows, self.start_t, k4, TemporalGrid(decay_days=(60.0,), slope_lambdas=()))
            out["decay60"] = ts.pred_t + off["decay_60d"].to_numpy()[ts.t_idx]
        if "D" in names:
            th = personal_coefficients(fm.M4[self.hrows], fm.m4[self.hrows], ts.history, windows, ts.targets, k4, fm.pcfg,
                                       fm.d_settings["route_weight"], fm.d_settings["slope_lambda"])
            out["D"] = ts.pred_t + (self.u_t * th[ts.t_idx]).sum(axis=1)
        return out

    def predict(self, view: View, names, windows=None) -> dict:
        """Predictions keyed by model; seeded neural models as `name#i`."""
        fm, ts, out = self.fm, self.ts, {}
        if windows is not None:
            out.update(self.offsets(windows, names))
        for name in ("A", "B", "B_fs"):
            if name in names:
                p4, q4, grid = fm.matching[name[0]]
                est, _, _ = matching_predict(fm.sh, view, p4, q4, self.cells[name[0]], ts.t_idx, grid, fm.params[name], fm.ctx.fit4.k)
                out[name] = ts.pred_t + est
        trees = [t for t in TREES if t in names and t in fm.trees]
        if trees:
            src = fm.boosted.inputs(view, self.block)
            for t in trees:
                model, n_iter, groups = fm.trees[t]
                X = fm.boosted.matrix(self.block, groups, {g: src for g in groups})
                out[t] = self.ridge3_t + predict_at(model, X, n_iter)
        for name in NN_MODELS:
            if name in names:
                for i, model in enumerate(fm.nets.get(name, [])):
                    out[f"{name}#{i}"] = predict_workouts(model, fm.ctx.data, self.rows, fm.ctx.data.tokens[view.rows],
                                                          torch.from_numpy(view.mask))[0]
        return out

    def score(self, preds: dict, suffix: str = "") -> dict:
        """Per-target MAE; seeded models get each seed, the seed mean of MAE, and the seed ensemble."""
        out, seeded = {}, {}
        for key, p in preds.items():
            name, _, i = key.partition("#")
            if i:
                seeded.setdefault(name, []).append(p)
            else:
                out[name + suffix] = self.ts.mae(p)
        for name, ps in seeded.items():
            maes = [self.ts.mae(p) for p in ps]
            if len(ps) == 1:
                out[name + suffix] = maes[0]
                continue
            for i, m in enumerate(maes):
                out[f"{name}_s{i}{suffix}"] = m
            out[name + suffix] = np.mean(maes, axis=0)
            out[f"{name}_ens{suffix}"] = self.ts.mae(np.mean(ps, axis=0))
        return out


def train_trees(fm, cfg: Exp005Config, cfg3, cfg4, fold: int, cache: Path, costs: list) -> pd.DataFrame:
    """Exp 004's GBM_tok and GBM, retrained exactly; GBM_fs with few-shot augmentation and selection. Cached per fold."""
    sh, ctx, s = fm.sh, fm.ctx, fm.sh.samples
    bcfg = cfg4.boost
    rng = np.random.default_rng(cfg4.seed + fold)  # Exp 004's draws, in Exp 004's order
    n_prior = sh.workouts["n_prior_window"].to_numpy()
    train_rows = np.flatnonzero(ctx.train_row & (n_prior >= 1))
    pick = sh.start[train_rows][:, None] + (rng.random((len(train_rows), bcfg.samples_per_workout)) * sh.count[train_rows][:, None]).astype(np.int64)
    pos = np.repeat(np.arange(len(train_rows)), bcfg.samples_per_workout)
    pick = pick.reshape(-1)
    keep = s.w[pick] > 0
    block = SampleBlock(pick[keep], pos[keep])
    views = {
        "exp004": View(train_rows, augmented_mask(sh.mask[train_rows], rng, cfg3.train.history_drop_prob, cfg3.train.history_truncate_prob)),
        "few_shot": View(train_rows, capped_mask(sh.mask[train_rows], np.random.default_rng(cfg.seed + 300 + fold),
                                                 cfg3.train.history_drop_prob, cfg.truncate_prob, cfg.truncate_max)),
    }
    key = {"boost": asdict(bcfg), "truncate_prob": cfg.truncate_prob, "truncate_max": cfg.truncate_max,
           "few_shot_val_max_prior": cfg.few_shot_val_max_prior}
    path = cache / f"trees_fold{fold}.joblib"
    import joblib

    if path.exists():
        stored = joblib.load(path)
        if stored["key"] == key:
            fm.trees = stored["trees"]
            costs.append({"fold": fold, "model": "trees", "stage": "loaded from cache", "seconds": 0.0, "samples": None})
            return stored["tables"]

    y = (s.hr[block.idx] - ctx.fit3.pred[block.idx]).astype(np.float64)
    w = s.w[block.idx].astype(np.float64)
    val = {"exp004": ctx.ts_val, "few_shot": fm.ts_fs_val}
    val_src = {name: fm.boosted.inputs(View(t.targets["row"].to_numpy(), sh.mask[t.targets["row"].to_numpy()]),
                                       SampleBlock(np.flatnonzero(t.in_target), t.t_idx)) for name, t in val.items()}
    train_src = {name: fm.boosted.inputs(v, block) for name, v in views.items()}
    tables = []
    for name, groups, regime in (("GBM_tok", VARIANTS["GBM_tok"], "exp004"), ("GBM", VARIANTS["GBM"], "exp004"),
                                 ("GBM_fs", VARIANTS["GBM"], "few_shot")):
        started = time.time()
        t = val[regime]
        vblock = SampleBlock(np.flatnonzero(t.in_target), t.t_idx)
        Xtr = fm.boosted.matrix(block, groups, {g: train_src[regime] for g in groups})
        Xval = fm.boosted.matrix(vblock, groups, {g: val_src[regime] for g in groups})

        def score_val(resid_pred, t=t):
            return ctx.athlete_mae(t, t.mae(t.pred_t + resid_pred))

        model, n_iter, table = fit_boosting(Xtr, y, w, Xval, score_val, bcfg, cfg4.seed + fold)
        fm.trees[name] = (model, n_iter, groups)
        tables.append(table.assign(fold=fold, model=name))
        costs.append({"fold": fold, "model": name, "stage": "train+tune", "seconds": time.time() - started, "samples": len(Xtr)})
        del Xtr, Xval
    tables = pd.concat(tables, ignore_index=True)
    joblib.dump({"key": key, "trees": fm.trees, "tables": tables}, path)
    return tables


def train_nets(fm, cfg: Exp005Config, cfg3, fold: int, cache: Path, costs: list) -> list:
    """NN_fs (Exp 003's architecture) and FS, few-shot augmentation and early stopping, one model per seed.

    With `posthoc_patience`, both are also trained with that early-stopping patience
    (NN_fs_long, FS_long): a training-budget sensitivity added after fold 0 was seen.
    """
    ctx, workouts = fm.ctx, fm.sh.workouts
    train_rows = np.flatnonzero(ctx.train_row & (workouts["n_prior_window"].to_numpy() >= 1))
    tcfg = replace(cfg3.train, history_truncate_prob=cfg.truncate_prob, history_truncate_max=cfg.truncate_max)
    specs = [("NN_fs", "NN", tcfg), ("FS", "FS", tcfg)]
    if cfg.posthoc_patience > 0:
        long = replace(tcfg, workout_patience=cfg.posthoc_patience)
        specs += [("NN_fs_long", "NN", long), ("FS_long", "FS", long)]
    val_rows = fm.ts_fs_val.targets["row"].to_numpy()

    def validate(model):
        pred, _ = predict_workouts(model, ctx.data, val_rows)
        return ctx.athlete_mae(fm.ts_fs_val, fm.ts_fs_val.mae(pred))

    basis = [FEATURES.index(f) for f in cfg.fs_basis]
    path = cache / f"nets_fold{fold}.pt"
    stored = torch.load(path, weights_only=True) if path.exists() else {}
    curves = []
    for name, arch, train_cfg in specs:
        fm.nets[name] = []
        for seed in cfg.nn_seeds:
            set_determinism(seed + fold, cfg3.train.threads)
            if arch == "FS":
                model = FewShot(len(FEATURES), len(TOKEN_FIELDS), basis, train_cfg, ctx.hr_mean, ctx.hr_std)
            else:
                model = HistoryConditioned(len(FEATURES), len(TOKEN_FIELDS), train_cfg, ctx.hr_mean, ctx.hr_std, True)
            key = f"{name}_{seed}"
            started = time.time()
            if key in stored:
                model.load_state_dict(stored[key])
                curves += stored[f"{key}_curve"]
                stage = "loaded from cache"
            else:
                model, curve = train_history_model(model, ctx.data, train_rows, validate, train_cfg, seed + fold)
                rows = [{"fold": fold, "model": name, "seed": seed, **row} for row in curve.epochs]
                curves += rows
                stored[key], stored[f"{key}_curve"] = model.state_dict(), rows
                stage = "train"
            costs.append({"fold": fold, "model": name, "stage": stage, "seconds": time.time() - started, "samples": None})
            fm.nets[name].append(model)
    torch.save(stored, path)
    return curves


def run_fold(fold: int, sh: Shared, cohort: pd.DataFrame, cfg: Exp005Config, cfg3, cfg4, elig, cfg1, d_settings: dict,
             ab_params: dict, exp004: pd.DataFrame, exp003_dir: Path, cache: Path) -> dict:
    t0 = time.time()
    s, workouts = sh.samples, sh.workouts
    n_rows = len(workouts)
    costs: list[dict] = []
    ctx = FoldContext(fold, workouts, s, cfg3, elig, cfg1, sh.raw_tokens, sh.mask, sh.start, sh.count)
    k_all = cohort["k"].to_numpy()
    in_cohort = k_all > 0
    ts = target_set(ctx.eval_row, workouts.assign(eligible=in_cohort), s, ctx.fit4, elig.window_days)
    fs_val = in_cohort & (k_all <= cfg.few_shot_val_max_prior)
    ts_fs_val = target_set(ctx.val_row, workouts.assign(eligible=fs_val), s, ctx.fit3, elig.window_days)
    ts_long = target_set(ctx.eval_row, workouts.assign(eligible=k_all > cfg.cohort.genuine_max_prior), s, ctx.fit4, elig.window_days)

    fm = SimpleNamespace(sh=sh, ctx=ctx, ts_fs_val=ts_fs_val, pcfg=cfg3.personal, d_settings=d_settings, trees={}, nets={})
    u_all = design(s.X)
    fm.M4, fm.m4 = workout_moments(u_all, s.hr - ctx.fit4.pred, s.w, s.row, n_rows)
    del u_all

    # Exp 003's network, loaded.
    state = torch.load(exp003_dir / f"models_fold{fold}.pt", weights_only=True)
    nn_model = HistoryConditioned(s.X.shape[1], len(TOKEN_FIELDS), cfg3.train, ctx.hr_mean, ctx.hr_std, True)
    nn_model.load_state_dict(state["C"])
    fm.nets["NN"] = [nn_model]

    # Matching: Exp 004's settings for A and B; B_fs retuned on early-history validation targets.
    resid3, resid4 = s.hr - ctx.fit3.pred, s.hr - ctx.fit4.pred
    fm.params = {"A": ab_params["A"], "B": ab_params["B"]}
    started = time.time()
    p3, q3 = workout_profiles(sh.cells_b, resid3, s.w, s.row, n_rows, cfg4.grid_b.n_cells)
    bws = [(a, b, c) for a in cfg4.b_speed_bandwidths for b in cfg4.b_grade_bandwidths for c in cfg4.b_elapsed_bandwidths]
    b_fs_table = tune_matching(sh, SimpleNamespace(ts_val=ts_fs_val, athlete_mae=ctx.athlete_mae), p3, q3, sh.cells_b, cfg4.grid_b,
                               cfg4.b_decay_days, cfg4.b_route_weights, bws, cfg4.b_kappas, ctx.fit3.k)
    fm.params["B_fs"] = best_params(b_fs_table)
    costs.append({"fold": fold, "model": "B_fs", "stage": "tune", "seconds": time.time() - started, "samples": None})
    del p3, q3
    fm.matching = {"A": (*workout_profiles(sh.cells_a, resid4, s.w, s.row, n_rows, cfg4.grid_a.n_cells), cfg4.grid_a),
                   "B": (*workout_profiles(sh.cells_b, resid4, s.w, s.row, n_rows, cfg4.grid_b.n_cells), cfg4.grid_b)}

    fm.boosted = Boosted(sh, ctx, cfg4, ab_params["A"], ab_params["B"])
    tree_tables = train_trees(fm, cfg, cfg3, cfg4, fold, cache, costs)
    curves = train_nets(fm, cfg, cfg3, fold, cache, costs) if cfg.new_models else []

    # Own history, every model.
    ev = Evaluator(fm, ts)
    targets = ts.targets
    rows = ev.rows
    n_t = len(targets)
    own = ev.own()
    started = time.time()
    preds = ev.predict(own, MAIN + POSTHOC, ts.windows)
    preds["population_ridge"] = ts.pred_t
    costs.append({"fold": fold, "model": "all", "stage": "predict (own history)", "seconds": time.time() - started, "samples": len(ts.hr_t)})
    result = targets[["userId", "id", "link_group"]].copy()
    result["fold"] = fold
    result = result.join(cohort.iloc[rows].set_index(targets.index))
    for name, v in ev.score(preds).items():
        result[name] = v

    # Controls: no history, and another athlete's history with the same number of priors.
    empty = View(rows, np.zeros_like(own.mask))
    for name, v in ev.score(ev.predict(empty, NULL_MODELS), "_null").items():
        result[name] = v
    k_t = k_all[rows]
    donor = matched_donors(targets["userId"].to_numpy(), np.minimum(k_t, cfg.cohort.genuine_max_prior + 1),
                           np.random.default_rng(cfg.seed + 100 + fold))
    dview = View(rows[donor], sh.mask[rows[donor]])
    for name, v in ev.score(ev.predict(dview, CONTROL_MODELS, ts.windows.iloc[donor]), "_wrong").items():
        result[name] = v
    result["donor_same_athlete"] = targets["userId"].to_numpy()[donor] == targets["userId"].to_numpy()

    # Samples below or above the athlete's usual speed range (central 90% of prior time, unweighted priors).
    p4a, q4a, _ = fm.matching["A"]
    S, _ = aggregate(p4a, q4a, sh.index[rows], own.mask.astype(float))
    usual = usual_speed_range(S, cfg4.a_speed_edges)
    cell = ev.cells["A"]
    side = np.where(usual[ts.t_idx, 0] < 0, 0, np.where(cell < usual[ts.t_idx, 0], -1, np.where(cell > usual[ts.t_idx, 1], 1, 0)))
    for label, sel in (("below_usual", side == -1), ("above_usual", side == 1)):
        den = np.bincount(ts.t_idx[sel], weights=ts.w_t[sel], minlength=n_t)
        result[f"share_{label}"] = den / np.bincount(ts.t_idx, weights=ts.w_t, minlength=n_t)
        for name in OOR_MODELS:
            seeded = [preds[key] for key in preds if key.startswith(name + "#")]
            if name not in preds and not seeded:
                continue
            p = preds[name] if name in preds else np.mean(seeded, axis=0)
            num = np.bincount(ts.t_idx[sel], weights=(ts.w_t * np.abs(ts.hr_t - p))[sel], minlength=n_t)
            with np.errstate(invalid="ignore", divide="ignore"):
                result[f"{name}__{label}"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    # Long histories truncated to few-shot sizes: the same caps for every model (Exp 004's protocol).
    ev_long = Evaluator(fm, ts_long)
    rng_cap = np.random.default_rng(cfg.seed + 200 + fold)
    own_long = ev_long.own()
    trunc_rows = []
    for lo, hi in cfg.truncation_bins:
        cap = rng_cap.integers(lo, hi + 1, len(ev_long.rows))
        view = View(ev_long.rows, own_long.mask & (np.arange(own_long.mask.shape[1])[None, :] < cap[:, None]))
        scores = ev_long.score(ev_long.predict(view, TRUNC_MODELS, capped_windows(ts_long.windows, cap)))
        label = f"{lo}" if lo == hi else f"{lo}-{hi}"
        frame = ts_long.targets[["userId", "id", "link_group"]].assign(fold=fold, history=label, cap=cap)
        trunc_rows.append(frame.assign(**{m: v for m, v in scores.items()}))
    truncated = pd.concat(trunc_rows, ignore_index=True)

    # Reproduction: Exp 004's trees on Exp 004's targets.
    ev4 = Evaluator(fm, ctx.ts)
    repro_scores = ev4.score(ev4.predict(ev4.own(), ("GBM_tok", "GBM")))
    ref = ctx.ts.targets[["userId", "id"]].merge(exp004, on=["userId", "id"], how="left")
    repro = {f"max_abs_diff_exp004_{m}": float(np.nanmax(np.abs(repro_scores[m] - ref[m].to_numpy()))) for m in ("GBM_tok", "GBM")}

    info = {"fold": fold, "val_fold": ctx.val_fold, "targets": n_t, "athletes": int(targets["userId"].nunique()),
            "few_shot_val_targets": len(ts_fs_val.targets), "long_targets": len(ts_long.targets),
            "B_fs_params": str(asdict(fm.params["B_fs"])),
            **{f"{t}_trees": int(fm.trees[t][1]) for t in TREES}, **{f"{t}_leaves": int(fm.trees[t][0].max_leaf_nodes) for t in TREES},
            "donors_same_athlete": int(result["donor_same_athlete"].sum()), **repro, "seconds": round(time.time() - t0, 1)}
    log.info("fold %s: %s", fold, {m: round(float(result[m].mean()), 3) for m in MAIN if m in result})
    n_params = {name: sum(v.numel() for v in fm.nets[name][0].state_dict().values() if v.dtype.is_floating_point)
                for name in fm.nets}
    return dict(result=result, truncated=truncated, costs=costs, info=info, curves=curves, b_fs_tuning=b_fs_table.assign(fold=fold),
                tree_tuning=tree_tables, n_params=n_params)


# Shared arrays ---------------------------------------------------------------------

def build_shared(processed: Path, sequence_dir: Path, cfg4, cfg3, elig, cfg1, workouts: pd.DataFrame | None = None) -> Shared:
    """Exp 004's fold-independent arrays (identical rows, history, and normalizer inputs).

    `workouts` defaults to the training split; only Exp 008 passes another frame."""
    if workouts is None:
        workouts = load_training_workouts(processed, EXTRA_COLUMNS)
    table = load_sequences(sequence_dir, workouts)
    samples, checks = build_samples(table, cfg1, FeatureConfig())
    del table
    workouts = pd.concat([workouts, checks], axis=1)
    n_rows = len(workouts)
    start = np.searchsorted(samples.row, np.arange(n_rows))
    count = np.diff(np.r_[start, len(samples.row)])
    summaries = workout_summaries(samples.hr, samples.X, samples.w, samples.row, samples.elapsed, n_rows)
    index, n_prior = history_index(workouts, elig.window_days, cfg3.max_tokens)
    workouts["n_prior_window"] = n_prior
    relation = relation_features(workouts, index, cfg3.route_radius_km)
    mask = index >= 0
    safe = np.where(mask, index, 0)
    raw_tokens = np.concatenate([summaries.to_numpy()[safe], relation], axis=-1)
    raw_tokens[~mask] = 0.0
    return Shared(workouts, samples, raw_tokens, mask, index, relation, index, relation, start, count,
                  cfg4.grid_a.index(samples.X, samples.elapsed), cfg4.grid_b.index(samples.X, samples.elapsed))


def build_cohort(sh: Shared, cfg: Exp005Config, elig) -> pd.DataFrame:
    """Selection and descriptors for every workout row (k = 0: not a target)."""
    w = sh.workouts
    _, n_recorded = history_index(w, 1e9, 1)
    newest = sh.index[:, 0]
    days_since = np.where(newest >= 0, (w["start_ts"].to_numpy() - w["end_ts"].to_numpy()[np.maximum(newest, 0)]) / 86_400, np.inf)
    k = select_cohort(w["userId"].to_numpy(), w["n_prior_window"].to_numpy(), n_recorded, days_since, cfg.cohort, cfg.seed)
    speed = w["gps_speed_moving_kmh"].to_numpy()
    prior_speed = np.where(sh.mask, speed[np.where(sh.mask, sh.index, 0)], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without priors
        pace_diff = speed - np.nanmean(prior_speed, axis=1)
    later_eligible = w.groupby("userId")["eligible"].transform("any").to_numpy()
    return pd.DataFrame({
        "k": k, "bin": bin_labels(k), "n_prior_recorded": n_recorded, "days_since_last_prior": days_since,
        "new_route": ~((sh.relation[..., 2] > 0.5) & sh.mask).any(axis=1),
        "pace_diff_kmh": pace_diff, "unusual_pace": np.abs(pace_diff) >= 1.5,
        "later_eligible": later_eligible, "v2_eligible": w["eligible"].to_numpy(),
        "recorded_runs_prior_n": w["recorded_runs_prior_n"].to_numpy(),
        "target_speed_kmh": speed,
    })


def cohort_table(cohort: pd.DataFrame, workouts: pd.DataFrame) -> pd.DataFrame:
    sel = cohort[cohort["k"] > 0].join(workouts[["userId", "link_group", "cv_fold"]])
    rows = []
    for label, sub in [(b[0], sel[sel["bin"].eq(b[0])]) for b in BINS] + [("1-3", sel[sel["k"].le(3)]), ("all", sel)]:
        rows.append({
            "bin": label, "targets": len(sub), "athletes": sub["userId"].nunique(), "link_groups": sub["link_group"].nunique(),
            **{f"targets_fold{f}": int(sub["cv_fold"].eq(f).sum()) for f in range(SplitConfig().cv_folds)},
            "share_athletes_later_v2_eligible": float(sub.groupby("userId")["later_eligible"].first().mean()),
            "share_targets_v2_eligible": float(sub["v2_eligible"].mean()),
            "share_new_route": float(sub["new_route"].mean()), "share_unusual_pace": float(sub["unusual_pace"].mean()),
            "median_days_since_last_prior": float(sub["days_since_last_prior"].median()),
            "share_no_other_earlier_recorded_run": float((sub["recorded_runs_prior_n"] <= sub["k"]).mean()),
            "median_recorded_runs_prior": float(sub["recorded_runs_prior_n"].median()),
        })
    return pd.DataFrame(rows)


def selection_counts(cohort: pd.DataFrame, sh: Shared, cfg: Exp005Config) -> pd.DataFrame:
    """Why runs were excluded from the early-history cohort (training-split comparable runs only)."""
    w = sh.workouts
    k_w = w["n_prior_window"].to_numpy()
    rec = cohort["n_prior_recorded"].to_numpy()
    recent = cohort["days_since_last_prior"].to_numpy() <= cfg.cohort.max_days_since_prior
    small = (k_w >= 1) & (k_w <= cfg.cohort.genuine_max_prior)
    steps = [
        ("comparable runs (training split)", np.ones(len(w), bool)),
        ("no prior comparable run in the window (first run, or none in 182.6 days)", k_w == 0),
        ("newest prior more than 60 days earlier", (k_w >= 1) & ~recent),
        ("1-10 visible priors but earlier comparable runs fall outside the window", small & recent & (rec != k_w)),
        ("selected, 1-10 priors (genuine earliest recorded)", small & recent & (rec == k_w)),
        ("over 10 priors, eligible for the long bin", (k_w > cfg.cohort.genuine_max_prior) & recent),
        ("selected, over 10 priors (sampled)", cohort["k"].to_numpy() > cfg.cohort.genuine_max_prior),
        ("frozen v2 eligible (Exp 001-004 targets)", w["eligible"].to_numpy()),
    ]
    return pd.DataFrame([{"step": s, "runs": int(m.sum()), "athletes": int(w.loc[m, "userId"].nunique())} for s, m in steps])


# Analysis ------------------------------------------------------------------------

MODEL_LABELS = {
    "population_ridge": "Population ridge (no history)", "static": "Static offset (Exp 001)", "decay60": "Time-decayed offset (Exp 002)",
    "D": "D: personal linear (Exp 003)", "A": "A: speed-band matching (Exp 004)", "B": "B: kernel matching (Exp 004)",
    "B_fs": "B retuned for few shots", "GBM_tok": "GBM, NN-matched tokens (Exp 004)", "GBM": "GBM, tokens + A/B (Exp 004)",
    "GBM_fs": "GBM trained for few shots", "NN": "NN (Exp 003, loaded)", "NN_fs": "NN trained for few shots (3 seeds)",
    "FS": "FS: compact few-shot NN (3 seeds)", "NN_fs_ens": "NN_fs, 3-seed ensemble", "FS_ens": "FS, 3-seed ensemble",
    "NN_fs_long": "NN_fs, patience 10 (post hoc)", "FS_long": "FS, patience 10 (post hoc)",
}


def subsets(results: pd.DataFrame, lo_hi: tuple) -> list[tuple[str, pd.DataFrame]]:
    lo, hi = lo_hi
    return ([(b[0], results[results["bin"].eq(b[0])]) for b in BINS]
            + [(f"{lo}-{hi}", results[results["k"].between(lo, hi)]), ("all", results)])


def per_athlete(sub: pd.DataFrame, models: list) -> pd.DataFrame:
    return sub.groupby(["userId", "link_group"])[models].mean().reset_index()


def bin_table(results: pd.DataFrame, models: list, cfg: Exp005Config) -> pd.DataFrame:
    """Per bin: every model's athlete-mean MAE, paired differences from the strongest conventional model and from NN."""
    rows = []
    for label, sub in subsets(results, cfg.success_bins):
        per = per_athlete(sub, models)
        best = min(CONVENTIONAL, key=lambda m: per[m].mean())
        vs_best = cluster_bootstrap(per, models, cfg.bootstrap_reps, cfg.seed, base=best).set_index("model")
        vs_nn = cluster_bootstrap(per, models, cfg.bootstrap_reps, cfg.seed, base="NN").set_index("model")
        for m in models:
            rows.append({"bin": label, "model": m, "targets": len(sub), "athletes": len(per),
                         "athlete_mean_mae": vs_best.loc[m, "athlete_mean_mae"], "ci_low": vs_best.loc[m, "ci_low"],
                         "ci_high": vs_best.loc[m, "ci_high"], "best_conventional": best,
                         "diff_vs_best_conv": vs_best.loc[m, f"diff_vs_{best}"], "best_ci_low": vs_best.loc[m, "diff_ci_low"],
                         "best_ci_high": vs_best.loc[m, "diff_ci_high"], "diff_vs_NN": vs_nn.loc[m, "diff_vs_NN"],
                         "nn_ci_low": vs_nn.loc[m, "diff_ci_low"], "nn_ci_high": vs_nn.loc[m, "diff_ci_high"],
                         "share_athletes_better_than_best": float((per[m] < per[best]).mean())})
    return pd.DataFrame(rows)


def analyse(results: pd.DataFrame, outs: list, cohort_t: pd.DataFrame, selection: pd.DataFrame, cfg: Exp005Config) -> dict:
    neural = [m for m in NEURAL if m in results]
    ens = [m for m in ("NN_fs_ens", "FS_ens", *POSTHOC) if m in results]
    models = ["population_ridge", *CONVENTIONAL, *neural, *ens]
    bins = bin_table(results, models, cfg)
    lo, hi = cfg.success_bins
    label = f"{lo}-{hi}"
    success = []
    for m in [x for x in ("FS", "NN_fs", "NN", "FS_ens", "NN_fs_ens", *POSTHOC) if x in results]:
        r = bins[(bins["bin"] == label) & (bins["model"] == m)].iloc[0]
        success.append({"model": m, "cohort": label, "best_conventional": r["best_conventional"], "difference": r["diff_vs_best_conv"],
                        "ci_low": r["best_ci_low"], "ci_high": r["best_ci_high"],
                        "meets_target": bool(r["diff_vs_best_conv"] <= -cfg.success_margin_bpm and r["best_ci_high"] < 0),
                        "primary": m == "FS"})
    success = pd.DataFrame(success)

    sub = results[results["k"].between(lo, hi)]
    fold_rows = []
    for f, fsub in sub.groupby("fold"):
        per = per_athlete(fsub, models)
        best = min(CONVENTIONAL, key=lambda m: per[m].mean())
        row = {"fold": f, "athletes": len(per), "best_conventional": best, **{m: per[m].mean() for m in models}}
        for m in neural:
            row[f"{m}_minus_best"] = per[m].mean() - per[best].mean()
        fold_rows.append(row)
    folds = pd.DataFrame(fold_rows)

    seed_cols = [c for c in results if c.startswith(("NN_fs_s", "FS_s", "NN_fs_long_s", "FS_long_s")) and c[-1].isdigit()]
    seeds = []
    for lbl, s in subsets(results, cfg.success_bins):
        per = per_athlete(s, seed_cols) if seed_cols else None
        for c in seed_cols:
            seeds.append({"bin": lbl, "model": c.rsplit("_s", 1)[0], "seed_index": int(c.rsplit("_s", 1)[1]), "athlete_mean_mae": per[c].mean()})
    seeds = pd.DataFrame(seeds)

    controls = []
    ctrl = ["population_ridge"] + [c for m in CONTROL_MODELS if m in results for c in (m, f"{m}_wrong")] + \
           [f"{m}_null" for m in NULL_MODELS if f"{m}_null" in results]
    for lbl, s in [(label, sub), ("4-10", results[results["k"].between(4, 10)]), (">10", results[results["bin"].eq(">10")])]:
        b = cluster_bootstrap(per_athlete(s, ctrl), ctrl, cfg.bootstrap_reps, cfg.seed, base="population_ridge")
        controls.append(b.assign(bin=lbl))
    controls = pd.concat(controls, ignore_index=True)

    trunc = pd.concat([o["truncated"] for o in outs], ignore_index=True)
    tmodels = [m for m in TRUNC_MODELS if m in trunc]
    genuine_vs = []
    for (tl, th) in cfg.truncation_bins:
        lbl = f"{tl}" if tl == th else f"{tl}-{th}"
        for kind, s in (("genuine early history", results[results["k"].between(tl, th)]), ("truncated long history", trunc[trunc["history"].eq(lbl)])):
            per = per_athlete(s, tmodels)
            best = min([m for m in tmodels if m in CONVENTIONAL], key=lambda m: per[m].mean())
            b = cluster_bootstrap(per, tmodels, cfg.bootstrap_reps, cfg.seed, base=best).rename(columns={f"diff_vs_{best}": "diff_vs_best_conv"})
            genuine_vs.append(b.assign(history=lbl, kind=kind, best_conventional=best, athletes=len(per), targets=len(s)))
    genuine_vs = pd.concat(genuine_vs, ignore_index=True)

    smodels = ["population_ridge", *CONVENTIONAL, *neural]
    best13 = success["best_conventional"].iloc[0] if len(success) else "GBM"
    strata = []
    for col in ("new_route", "unusual_pace", "later_eligible"):
        st = strata_table(sub.assign(**{col: sub[col].map({True: f"{col}: yes", False: f"{col}: no"})}), col, smodels, best13, cfg)
        strata.append(st.rename(columns={f"diff_vs_{best13}": "diff_vs_best_conv"}).assign(best_conventional=best13))
    oor = []
    for side in ("below_usual", "above_usual"):
        s = sub[sub[f"share_{side}"] >= 0.05]
        cols = [f"{m}__{side}" for m in OOR_MODELS if f"{m}__{side}" in s]
        per = s.groupby(["userId", "link_group"])[cols].mean().reset_index()
        per.columns = [c.split("__")[0] for c in per.columns]
        base = best13 if best13 in per else "GBM"
        b = cluster_bootstrap(per, [c.split("__")[0] for c in cols], cfg.bootstrap_reps, cfg.seed, base=base)
        oor.append(b.rename(columns={f"diff_vs_{base}": "diff_vs_best_conv"}).assign(
            by="samples outside usual speed range", stratum=f"{side.replace('_', ' ')} (those samples only)",
            targets=len(s), athletes=len(per), best_conventional=base))
    strata = pd.concat(strata + oor, ignore_index=True)

    info = pd.DataFrame([o["info"] for o in outs])
    costs = pd.DataFrame([c for o in outs for c in o["costs"]]).groupby(["model", "stage"], as_index=False)[["seconds"]].sum()
    curves = pd.DataFrame([c for o in outs for c in o["curves"]])
    n_params = outs[0]["n_params"]
    complexity = pd.DataFrame([{"model": m, "parameters": n_params.get(m)} for m in ("NN", "NN_fs", "FS")] +
                              [{"model": t, "parameters": int(sum(info[f"{t}_trees"]) / len(info))} for t in TREES])
    complexity.loc[complexity["model"].isin(TREES), "note"] = "mean trees per fold (leaves 31 or 127 each)"
    return {"cohort": cohort_t, "selection": selection, "bins": bins, "success": success, "folds": folds, "seeds": seeds,
            "controls": controls, "genuine_vs_truncated": genuine_vs, "strata": strata, "fold_info": info, "costs": costs,
            "complexity": complexity, "training_curves": curves,
            "b_fs_tuning": pd.concat([o["b_fs_tuning"] for o in outs]).groupby(["decay_days", "route_weight", "bandwidths", "kappa"], as_index=False)
            ["val_athlete_mae"].mean().nsmallest(5, "val_athlete_mae"),
            "tree_tuning": pd.concat([o["tree_tuning"] for o in outs]).groupby(["model", "max_leaf_nodes"], as_index=False)["val_athlete_mae"].min()}


# Run -----------------------------------------------------------------------------

def read_exp004_settings(fold_info: pd.DataFrame, fold: int) -> dict:
    row = fold_info.set_index("fold").loc[fold]
    out = {}
    for name in ("A", "B"):
        d = ast.literal_eval(row[f"{name}_params"])
        out[name] = MatchParams(d["decay_days"], d["route_weight"], tuple(d["bandwidths"]), d["kappa"])
    return out


def run(processed: Path, sequence_dir: Path, report_dir: Path, data_dir: Path, exp003_dir: Path, exp004_dir: Path,
        cfg: Exp005Config, folds: list[int] | None = None) -> dict:
    started = time.time()
    cfg1, elig = Exp001Config(), EligibilityConfig()
    cfg3 = load_exp003_config(Path(cfg.exp003_config))
    cfg4 = load_exp004_config(Path(cfg.exp004_config))
    tables, figures, cache = report_dir / "tables", report_dir / "figures", data_dir / "cache"
    for d in (tables, figures, data_dir, cache):
        d.mkdir(parents=True, exist_ok=True)

    sh = build_shared(processed, sequence_dir, cfg4, cfg3, elig, cfg1)
    cohort = build_cohort(sh, cfg, elig)
    cohort_t, selection = cohort_table(cohort, sh.workouts), selection_counts(cohort, sh, cfg)
    log.info("cohort:\n%s\n%s", selection.to_string(), cohort_t[["bin", "targets", "athletes"]].to_string())

    exp004 = pd.read_parquet(exp004_dir / "target_metrics.parquet", columns=["userId", "id", "GBM_tok", "GBM"])
    fold_info3 = pd.read_csv(Path("reports/experiments/exp003/tables/fold_info.csv")).set_index("fold")
    fold_info4 = pd.read_csv(Path("reports/experiments/exp004/tables/fold_info.csv"))
    outs = []
    for fold in folds if folds else range(SplitConfig().cv_folds):
        d_settings = {"route_weight": float(fold_info3.loc[fold, "D_route_weight"]), "slope_lambda": float(fold_info3.loc[fold, "D_slope_lambda"])}
        outs.append(run_fold(fold, sh, cohort, cfg, cfg3, cfg4, elig, cfg1, d_settings, read_exp004_settings(fold_info4, fold),
                             exp004, exp003_dir, cache))
    if folds:  # debug run: no report
        for o in outs:
            log.info("info %s", o["info"])
            log.info("costs\n%s", pd.DataFrame(o["costs"]).to_string())
        return {}

    results = pd.concat([o["result"] for o in outs], ignore_index=True)
    results.to_parquet(data_dir / "target_metrics.parquet", index=False)
    analysis = analyse(results, outs, cohort_t, selection, cfg)
    for name, frame in analysis.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    figures_out(analysis, figures, cfg)

    import sklearn

    manifest = {
        "experiment": "005", "filter_version": FILTER_VERSION, "cohort_version": cfg.cohort.version, "git_commit": _git_commit(),
        "config": asdict(cfg), "exp003_config": asdict(cfg3), "exp004_config": asdict(cfg4), "torch": torch.__version__,
        "sklearn": sklearn.__version__, "python": platform.python_version(), "targets": len(results),
        "seconds": round(time.time() - started, 1),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(render(analysis, manifest, cfg))
    return manifest


# Figures and report --------------------------------------------------------------

def figures_out(a: dict, fig_dir: Path, cfg: Exp005Config) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..report import BLUE, INK, MUTED, ORANGE, _save, _style

    _style()
    colors = {"population_ridge": "#9a9a9a", "static": MUTED, "B_fs": BLUE, "GBM": "#7a5af5", "GBM_fs": "#1baf7a",
              "NN": ORANGE, "NN_fs": "#c2410c", "FS": "#e11d74"}
    b = a["bins"]
    order = [x[0] for x in BINS]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for model, color in colors.items():
        m = b[b["model"].eq(model)].set_index("bin").reindex(order)
        if m["athlete_mean_mae"].isna().all():
            continue
        ax.plot(x, m["athlete_mean_mae"], marker="o", color=color, linewidth=2, label=MODEL_LABELS[model])
        ax.fill_between(x, m["ci_low"], m["ci_high"], color=color, alpha=0.10, linewidth=0)
    ax.set_xticks(x, order)
    ax.set_xlabel("Prior recorded comparable runs (genuine early history; >10: sampled long histories)")
    ax.set_ylabel("HR MAE (bpm), athlete mean")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.set_title("Few-shot learning curve")
    _save(fig, fig_dir / "learning_curve.png")

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    shown = [m for m in ("GBM", "GBM_fs", "NN", "NN_fs", "FS") if m in set(b["model"])]
    width = 0.8 / len(shown)
    labels = order + [f"{cfg.success_bins[0]}-{cfg.success_bins[1]}"]
    for i, model in enumerate(shown):
        m = b[b["model"].eq(model)].set_index("bin").reindex(labels)
        xi = np.arange(len(labels)) + (i - (len(shown) - 1) / 2) * width
        ax.errorbar(xi, m["diff_vs_best_conv"], yerr=[m["diff_vs_best_conv"] - m["best_ci_low"], m["best_ci_high"] - m["diff_vs_best_conv"]],
                    fmt="o", color=colors[model], capsize=2, linewidth=1.5, label=MODEL_LABELS[model])
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.axhline(-cfg.success_margin_bpm, color=INK, linewidth=0.8, linestyle="--")
    ax.text(len(labels) - 0.5, -cfg.success_margin_bpm, "target: -0.3 bpm", fontsize=7, va="bottom", ha="right", color=INK)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylim(bottom=min(ax.get_ylim()[0], -cfg.success_margin_bpm - 0.2))
    ax.set_ylabel("Minus strongest conventional (bpm)")
    ax.set_xlabel("Prior recorded comparable runs")
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    ax.set_title("Paired difference from the strongest conventional model in each bin (below 0: better)")
    _save(fig, fig_dir / "vs_best_conventional.png")

    g = a["genuine_vs_truncated"]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    hist_order = list(dict.fromkeys(g["history"]))
    for model, color in (("static", MUTED), ("GBM", "#7a5af5"), ("NN", ORANGE), ("FS", "#e11d74")):
        for kind, style in (("genuine early history", "-"), ("truncated long history", ":")):
            m = g[g["model"].eq(model) & g["kind"].eq(kind)].set_index("history").reindex(hist_order)
            if m["athlete_mean_mae"].isna().all():
                continue
            ax.plot(np.arange(len(hist_order)), m["athlete_mean_mae"], style, marker="o", color=color, linewidth=2,
                    label=f"{MODEL_LABELS[model]}, {kind.split()[0]}")
    ax.set_xticks(np.arange(len(hist_order)), hist_order)
    ax.set_xlabel("Prior runs visible")
    ax.set_ylabel("HR MAE (bpm)")
    ax.legend(fontsize=6.5, ncol=2)
    ax.set_title("Genuine early history (solid) against long histories cut short (dotted)")
    _save(fig, fig_dir / "genuine_vs_truncated.png")


def _fmt(r, d="diff_vs_best_conv", lo="best_ci_low", hi="best_ci_high") -> str:
    return f"{r[d]:+.2f} [{r[lo]:+.2f}, {r[hi]:+.2f}]"


def render(a: dict, manifest: dict, cfg: Exp005Config) -> str:
    from ..report import _md

    b = a["bins"]
    lo, hi = cfg.success_bins
    label = f"{lo}-{hi}"
    main = b[b["bin"].eq(label)][["model", "athlete_mean_mae", "ci_low", "ci_high", "diff_vs_best_conv", "best_ci_low", "best_ci_high",
                                  "diff_vs_NN", "nn_ci_low", "nn_ci_high", "share_athletes_better_than_best"]]
    main = main.assign(model=main["model"].map(MODEL_LABELS))
    wide = b.pivot_table(index="model", columns="bin", values="athlete_mean_mae").reindex(columns=[x[0] for x in BINS] + [label, "all"])
    wide = wide.reindex([m for m in MODEL_LABELS if m in wide.index]).reset_index()
    wide["model"] = wide["model"].map(MODEL_LABELS)
    best_by_bin = b.groupby("bin", sort=False)["best_conventional"].first().reset_index()
    diffs = b[b["model"].isin(["GBM_fs", "NN", "NN_fs", "FS"])].assign(
        diff=lambda d: d.apply(_fmt, axis=1)).pivot_table(index="model", columns="bin", values="diff", aggfunc="first")
    diffs = diffs.reindex(columns=[x[0] for x in BINS] + [label, "all"]).reset_index()
    return f"""# Experiment 005: few-shot personalization from the earliest recorded runs

Training split only, grouped 5-fold CV (frozen filters {manifest['filter_version']}, early-history
evaluation eligibility **{manifest['cohort_version']}**, base commit `{manifest['git_commit']}` plus uncommitted
Exp 005 code). **The held-out test set was not loaded.** The target is heart rate; nothing
here estimates VO2 max, and better HR prediction is not evidence of a fitness estimate.

## Question and pre-registered target

Can a neural network learn an unfamiliar athlete's HR response from 1-5 recorded runs
better than strong conventional methods? Fixed before any Exp 005 result was seen:

- **Primary comparison:** FS (the compact few-shot network; per-target MAE averaged over
  its {len(cfg.nn_seeds)} seeds) against the **strongest conventional model on the same cohort**, chosen as
  the conventional model with the lowest athlete-mean MAE there (this choice favours the
  baseline).
- **Cohort:** targets with {lo}-{hi} prior recorded comparable runs.
- **Target:** an improvement of at least {cfg.success_margin_bpm} bpm with the paired 95% link-group
  bootstrap interval below zero. NN_fs and the seed ensembles are secondary.

## Early-history cohort ({manifest['cohort_version']})

Every earlier experiment required at least 10 prior comparable runs in the window
(frozen v2 eligibility), which excludes every genuinely few-shot target by construction.
This experiment adds a separate, versioned evaluation rule and leaves v2 and the split unchanged:

- a primary-tier comparable run of a training-split athlete with k >= 1 prior comparable
  runs in the 182.6-day window, the newest within {cfg.cohort.max_days_since_prior:g} days (as v2);
- if k <= {cfg.cohort.genuine_max_prior}: every comparable run the athlete recorded before it must be among
  the k, so these are the athlete's **first k recorded comparable runs**. "First recorded"
  means in this dataset (itself a sample of the athletes' Endomondo use), not first
  ever; `recorded_runs_prior_n` (earlier runs of any quality in the metadata) is reported;
- if k > {cfg.cohort.genuine_max_prior}: up to {cfg.cohort.long_targets_per_athlete} random targets per athlete (seed {cfg.seed}).

{_md(a['selection'])}

{_md(a['cohort'])}

Athletes contribute at most one target per k in the genuine bins. Folds are the frozen
link-group folds; each fold's models were fitted on the other folds only.

## Results

{label} prior runs (athlete-mean MAE, bpm; differences paired, 95% link-group bootstrap):

{_md(main)}

Pre-registered test:

{_md(a['success'])}

Athlete-mean MAE by number of prior recorded runs:

{_md(wide)}

![Learning curve](figures/learning_curve.png)

Strongest conventional model per bin, and differences from it (model minus strongest
conventional, with 95% intervals):

{_md(best_by_bin)}

{_md(diffs)}

![Against conventional](figures/vs_best_conventional.png)

By fold ({label} prior runs, athlete-mean MAE; the strongest conventional model chosen per fold):

{_md(a['folds'])}

Seeds:

{_md(a['seeds'])}

{inference(a, cfg)}
## Models

| Model | History it reads | Fitted or tuned on (outer fold f) |
| --- | --- | --- |
| Population ridge | none | four other folds |
| Static offset (Exp 001) | prior workouts' mean residual, shrunk by k | k from four other folds |
| Time-decayed offset (Exp 002) | as static, 60-day decay | fixed |
| D (Exp 003) | personal linear correction from prior workouts | Exp 003's tuned settings |
| A, B (Exp 004) | per-sample residuals of priors matched by speed (A) or speed, grade, elapsed time (B) | Exp 004's tuned settings |
| B_fs | as B | retuned on validation-fold targets with 1-{cfg.few_shot_val_max_prior} priors |
| GBM_tok, GBM (Exp 004) | token summaries (GBM_tok), plus A/B estimates (GBM) | retrained exactly as Exp 004 (reproduction below) |
| GBM_fs | as GBM | few-shot augmentation (truncate p={cfg.truncate_prob}, 1-{cfg.truncate_max} priors) and tree count chosen on 1-{cfg.few_shot_val_max_prior}-prior validation targets |
| NN (Exp 003) | 32 history tokens, attention pooling | Exp 003's weights |
| NN_fs | as NN | same architecture, few-shot augmentation, early stopping on 1-{cfg.few_shot_val_max_prior}-prior validation targets; seeds {list(cfg.nn_seeds)} |
| FS | as NN | population MLP plus offset and slopes in {list(cfg.fs_basis)}, read from attention-pooled tokens and shrunk by n/(n+kappa); trained as NN_fs |
| NN_fs_long, FS_long (post hoc) | as NN | as NN_fs and FS with early-stopping patience {cfg.posthoc_patience} instead of {TrainConfig().workout_patience}; added after fold 0's overall means were seen, because some fold-0 NN_fs seeds stopped after about 20 s on the small early-history validation set; a training-budget sensitivity, not part of the pre-registered test |

Every model sees the same priors (the 32 most recent comparable runs that ended before the
target started; static, decayed and D use all window priors, which differs only for k > 32).
No model sees the target's HR, any later workout, athlete IDs, or held-out athletes.

{_md(a['complexity'])}

## Controls: personalization or something else?

"_wrong": another athlete's history **with the same number of priors** (k; >10 pooled),
the same donor for every model. "_null": history removed.

{_md(a['controls'])}

## Genuine early history against long histories cut short

The same caps for every model, drawn within each bin, on the sampled long-history targets
(Exp 004's protocol), against the genuine-early-history targets with the same number of priors:

{_md(a['genuine_vs_truncated'])}

![Genuine vs truncated](figures/genuine_vs_truncated.png)

## Routes, pace, athlete selection, unusual speeds ({label} prior runs)

New route: no visible prior started within 0.5 km. Unusual pace: target pace differs from
the priors' mean by 1.5 km/h or more. Later eligible: the athlete has at least one v2-eligible
target somewhere in the data (a long-term user). Samples outside the usual speed range: as Exp 004.

{_md(a['strata'])}

## Tuning, reproduction and cost

{_md(a['fold_info'])}

B_fs, five best settings (mean validation MAE over folds):

{_md(a['b_fs_tuning'])}

Trees, best validation MAE per leaf setting (GBM_tok, GBM: Exp 004's validation targets;
GBM_fs: 1-{cfg.few_shot_val_max_prior}-prior validation targets):

{_md(a['tree_tuning'])}

Seconds summed over the five folds (CPU, this machine). Each model was trained once, in
the run that first needed it (trees: the stage-1 runs; networks: the first full run), and
later runs loaded it from the experiment's cache with identical settings; training times
are from the run that trained it. Two jobs sometimes shared the machine, so times are approximate.

{_md(a['costs'])}

## Limitations

- HR is the target; nothing here measures aerobic fitness or VO2 max.
- "First recorded" is first in this dataset. Many athletes recorded other runs before, of any
  quality or outside the comparable tier (see `recorded_runs_prior_n` above).
- Genuine-early targets come from more athletes than the long-history cohort, including
  athletes who never reach 10 comparable runs; bins differ in who is in them, so compare
  models within a bin, not bins across athletes.
- One target per athlete per k makes the small bins noisy; intervals reflect that.
- New models: one architecture and one training recipe, three seeds; no architecture search.
- The test set was not used; these are training-split CV estimates.

Runtime: {manifest['seconds'] / 60:.0f} minutes.
"""


def inference(a: dict, cfg: Exp005Config) -> str:
    """Interpretation, with every number read from the analysis tables."""
    b = a["bins"].set_index(["bin", "model"])
    s = a["success"].set_index("model")
    lo, hi = cfg.success_bins
    label = f"{lo}-{hi}"
    if "FS" not in s.index:
        return "## What the results say\n\nStage 1 only (existing models); the new models were not run.\n\n"
    fs = s.loc["FS"]
    best = fs["best_conventional"]
    verdict = ("**met**" if fs["meets_target"] else "**not met**")

    def d(bin_, m, col="diff_vs_best_conv", lo_="best_ci_low", hi_="best_ci_high"):
        r = b.loc[(bin_, m)]
        return f"{r[col]:+.2f} [{r[lo_]:+.2f}, {r[hi_]:+.2f}]"

    def mae(bin_, m):
        return b.loc[(bin_, m), "athlete_mean_mae"]

    c = a["controls"].set_index(["bin", "model"])
    g = a["genuine_vs_truncated"].set_index(["history", "kind", "model"])
    gen1, tr1 = g.loc[("1", "genuine early history", "NN")], g.loc[("1", "truncated long history", "NN")]
    coh = a["cohort"].set_index("bin")
    st = a["strata"].set_index(["stratum", "model"])

    def sd(stratum, m):
        r = st.loc[(stratum, m)]
        return f"{r['diff_vs_best_conv']:+.2f} [{r['diff_ci_low']:+.2f}, {r['diff_ci_high']:+.2f}]"

    strata_line = (f"On samples below the athlete's usual speed range, FS {sd('below usual (those samples only)', 'FS')} and "
                   f"NN {sd('below usual (those samples only)', 'NN')}; above it, FS {sd('above usual (those samples only)', 'FS')}. "
                   f"On new routes they tie (FS {sd('new_route: yes', 'FS')}). For athletes who never become long-term "
                   f"users, NN {sd('later_eligible: no', 'NN')} and FS {sd('later_eligible: no', 'FS')}; for those who do, "
                   f"FS {sd('later_eligible: yes', 'FS')}.")
    posthoc = ""
    if (label, "NN_fs_long") in b.index:
        posthoc = (f"\nPost hoc, with early-stopping patience {cfg.posthoc_patience} (not pre-registered): "
                   f"NN_fs_long {d(label, 'NN_fs_long')}, FS_long {d(label, 'FS_long')}.")
    return f"""## What the results say

**Pre-registered target {verdict}.** On targets with {label} prior recorded runs, FS minus the
strongest conventional model ({MODEL_LABELS[best]}) is {fs['difference']:+.2f} bpm
[{fs['ci_low']:+.2f}, {fs['ci_high']:+.2f}]; the target was at most -{cfg.success_margin_bpm} with the interval below 0.
NN_fs: {d(label, 'NN_fs')}; Exp 003's NN: {d(label, 'NN')}.{posthoc}

**Learning curve.** The population ridge has no history: {mae('1', 'population_ridge'):.2f} bpm (1 prior) to
{mae('>10', 'population_ridge'):.2f} (>10). One prior run already brings the best model to {min(mae('1', m) for m in MAIN if ('1', m) in b.index):.2f}; by 6-10
it is {min(mae('6-10', m) for m in MAIN if ('6-10', m) in b.index):.2f} and with more than 10 {min(mae('>10', m) for m in MAIN if ('>10', m) in b.index):.2f}. FS minus the strongest conventional by bin:
1 {d('1', 'FS')}, 2-3 {d('2-3', 'FS')}, 4-5 {d('4-5', 'FS')}, 6-10 {d('6-10', 'FS')}, >10 {d('>10', 'FS')}.

**Personalization, not context.** With another athlete's history (same number of priors),
on {label} priors: FS {c.loc[(label, 'FS_wrong'), 'athlete_mean_mae']:.2f}, GBM {c.loc[(label, 'GBM_wrong'), 'athlete_mean_mae']:.2f}, static {c.loc[(label, 'static_wrong'), 'athlete_mean_mae']:.2f}, against
the ridge's {c.loc[(label, 'population_ridge'), 'athlete_mean_mae']:.2f} and FS's own {c.loc[(label, 'FS'), 'athlete_mean_mae']:.2f}. Without history FS gives {c.loc[(label, 'FS_null'), 'athlete_mean_mae']:.2f}.

**Why a new architecture was trained.** The pre-declared rule was to add a few-shot model only if
the existing network did not already meet the target. Stage 1 (existing models only) gave
Exp 003's NN {d(label, 'NN')} against the strongest conventional model on {label} priors, so FS and NN_fs were trained.

**Consistency across folds.** FS minus the strongest conventional model, per fold ({label} priors):
{', '.join(f"{v:+.2f}" for v in a['folds']['FS_minus_best'])}. The trees were ahead in {int((a['folds']['FS_minus_best'] > 0).sum())} of {len(a['folds'])} folds.

**Where the neural models fall behind ({label} priors).** {strata_line}

**Truncation is not the same as genuine early history.** With one prior run, the NN's error is
{gen1['athlete_mean_mae']:.2f} on genuine second runs and {tr1['athlete_mean_mae']:.2f} on long histories cut to one prior (different
targets and athletes; see the table).

**"First recorded" is not "new user".** Only {coh.loc['1', 'share_no_other_earlier_recorded_run']:.1%} of the one-prior targets have no other
earlier run in the metadata; the median is {coh.loc['1', 'median_recorded_runs_prior']:.0f} earlier runs of any quality, without HR or
outside the comparable tier. This cohort is "few usable HR runs", not "first week on the platform".
{coh.loc['1', 'share_athletes_later_v2_eligible']:.0%} of its athletes later become v2-eligible long-term users.

Everything here is HR prediction on the training split. It establishes nothing about VO2 max.

"""


TABLES = ("cohort", "selection", "bins", "success", "folds", "seeds", "controls", "genuine_vs_truncated", "strata", "fold_info",
          "costs", "complexity", "training_curves", "b_fs_tuning", "tree_tuning")


def render_from_tables(report_dir: Path, data_dir: Path, cfg: Exp005Config) -> None:
    a = {n: pd.read_csv(report_dir / "tables" / f"{n}.csv") for n in TABLES}
    manifest = json.loads((data_dir / "manifest.json").read_text())
    figures_out(a, report_dir / "figures", cfg)
    (report_dir / "summary.md").write_text(render(a, manifest, cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 005: few-shot personalization (training split only)")
    parser.add_argument("--config", type=Path, default=Path("configs/exp005.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp005"))
    parser.add_argument("--folds", type=int, nargs="*", help="debug: run only these folds (no report)")
    parser.add_argument("--stage1", action="store_true", help="existing models only (no new networks)")
    parser.add_argument("--render-only", action="store_true", help="rebuild summary.md and figures from saved tables")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config if args.config.exists() else None)
    if args.render_only:
        render_from_tables(args.report_dir, args.data_dir / "experiments" / "exp005", cfg)
        return
    if args.stage1:
        cfg = replace(cfg, new_models=False)
    report = args.report_dir / "stage1" if args.stage1 else args.report_dir
    run(args.data_dir / "processed", args.data_dir / "interim" / "hr_sequences", report,
        args.data_dir / "experiments" / "exp005", args.data_dir / "experiments" / "exp003", args.data_dir / "experiments" / "exp004",
        cfg, args.folds)


if __name__ == "__main__":
    main()
