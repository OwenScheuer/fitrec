"""Experiment 004: can conventional models with the same history match the neural network?

Training split only; the held-out test set is never read (Exp 001's guarded loader).
Folds, targets, and metric are those of Experiments 001-003. For outer fold f:

- Exp 003's baselines are recomputed (D with the settings Exp 003 tuned), and Exp 003's
  history-conditioned network (here "NN") is loaded from its saved fold-f weights, not
  retrained; both are checked against Exp 003's per-target results.
- Models A (speed-band history) and B (kernel history matching) are tuned on the
  validation fold v = (f + 1) mod 5 with the ridge fitted on the three remaining folds,
  then applied to fold f with the four-fold ridge, as Exp 003's D.
- The gradient-boosted models are trained on the same three folds as the NN, with the
  same history dropout and truncation, and their leaf count and number of trees are
  chosen on fold v.

Held-out athletes never contribute to fitting or tuning; their own earlier workouts
(ended before the target started) are inputs at prediction time only. Every model
sees the same prior set as the NN: the 32 most recent priors in the 182.625-day window.

Run with `python -m fitrec.hr.exp004 --config configs/exp004.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import FILTER_VERSION, EligibilityConfig, SplitConfig
from .baselines import personalized_offset
from .boosting import GROUPS, VARIANTS, BoostConfig, SampleBlock, assemble, feature_names, fit_boosting, predict_at, workout_features
from .conventional import design, personal_coefficients, workout_moments
from .exp003 import EXTRA_COLUMNS, FoldContext, wrong_athlete_donors
from .exp003 import load_config as load_exp003_config
from .experiment import Exp001Config, _git_commit, build_samples, cluster_bootstrap, load_sequences, load_training_workouts
from .features import FeatureConfig
from .history import TOKEN_FIELDS, history_index, relation_features, workout_summaries
from .matching import CellGrid, MatchParams, aggregate, cell_estimates, offset, prior_weights, smooth, usual_speed_range, workout_profiles
from .nets import HistoryConditioned, predict_workouts, set_determinism
from .temporal import TemporalGrid, target_offsets

log = logging.getLogger("fitrec.exp004")


@dataclass(frozen=True)
class Exp004Config:
    seed: int = 4
    bootstrap_reps: int = 2000
    history_bins: tuple = ((1, 1), (2, 5), (6, 10))  # per-target caps drawn uniformly within each; "11-32" is full history
    a_speed_edges: tuple = tuple(np.round(np.arange(6.0, 17.01, 0.5), 2))
    a_decay_days: tuple = (30.0, 60.0, 120.0)
    a_speed_bandwidths: tuple = (0.0, 0.5, 1.0, 2.0, 4.0)  # in 0.5 km/h cells
    a_kappas: tuple = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    b_speed_edges: tuple = tuple(np.arange(6.0, 17.01, 1.0))
    b_grade_edges: tuple = (-0.04, -0.015, 0.015, 0.04)
    b_elapsed_edges: tuple = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0)
    b_decay_days: tuple = (30.0, 60.0, 120.0)
    b_route_weights: tuple = (1.0, 3.0, 10.0, 30.0)
    b_speed_bandwidths: tuple = (0.0, 0.25, 0.5, 1.0, 2.0)  # in 1 km/h cells
    b_grade_bandwidths: tuple = (0.0, 1.0, 2.0)
    b_elapsed_bandwidths: tuple = (0.5, 1.5, 3.0)
    b_kappas: tuple = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    boost: BoostConfig = field(default_factory=BoostConfig)
    exp003_config: str = "configs/exp003.json"

    @property
    def grid_a(self) -> CellGrid:
        return CellGrid(self.a_speed_edges)

    @property
    def grid_b(self) -> CellGrid:
        return CellGrid(self.b_speed_edges, self.b_grade_edges, self.b_elapsed_edges)


def load_config(path: Path | None) -> Exp004Config:
    cfg = Exp004Config()
    if path is None:
        return cfg
    raw = json.loads(Path(path).read_text())

    def tup(v):
        return tuple(tup(x) for x in v) if isinstance(v, list) else v

    top = {k: tup(v) for k, v in raw.get("experiment", {}).items()}
    unknown = set(top) - {f.name for f in fields(Exp004Config)}
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    boost = replace(cfg.boost, **{k: tup(v) for k, v in raw.get("boost", {}).items()})
    return replace(cfg, boost=boost, **top)


@dataclass
class Shared:
    """Fold-independent arrays."""

    workouts: pd.DataFrame
    samples: object
    raw_tokens: np.ndarray   # (n_rows, T, F) unstandardized, relation to each row's own start included
    mask: np.ndarray         # (n_rows, T)
    index: np.ndarray        # (n_rows, T) prior rows, newest first, -1 padded
    relation: np.ndarray     # (n_rows, T, 3)
    index_all: np.ndarray    # every prior in the window (sensitivity)
    relation_all: np.ndarray
    start: np.ndarray
    count: np.ndarray
    cells_a: np.ndarray
    cells_b: np.ndarray


@dataclass
class View:
    """Whose history each target gets (rows into the history arrays) and which priors are visible."""

    rows: np.ndarray
    mask: np.ndarray


def matching_predict(sh: Shared, view: View, p, q, cells_t, t_idx, grid: CellGrid, params: MatchParams, k: float,
                     index=None, relation=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(estimate per target sample, support per target sample, offset per target)."""
    index = sh.index if index is None else index
    relation = sh.relation if relation is None else relation
    S, R = aggregate(p, q, index[view.rows], prior_weights(relation[view.rows], view.mask, params))
    est, sup = cell_estimates(S, R, grid, params, k)
    return est[t_idx, cells_t], sup[t_idx, cells_t], offset(S, R, k)


def tune_matching(sh: Shared, ctx: FoldContext, p, q, cells, grid: CellGrid, decays, route_weights, bandwidths, kappas, k) -> pd.DataFrame:
    """Validation-fold athlete MAE for every setting (ridge and profiles from the three training folds)."""
    ts = ctx.ts_val
    rows = ts.targets["row"].to_numpy()
    view = View(rows, sh.mask[rows])
    cell_t = cells[ts.in_target]
    out = []
    for tau in decays:
        for rw in route_weights:
            S, R = aggregate(p, q, sh.index[rows], prior_weights(sh.relation[rows], view.mask, MatchParams(tau, rw)))
            o_t = offset(S, R, k)[ts.t_idx]
            for bw in bandwidths:
                s_t = smooth(S, grid.shape, bw)[ts.t_idx, cell_t]
                r_t = smooth(R, grid.shape, bw)[ts.t_idx, cell_t]
                for kappa in kappas:
                    est = o_t + (r_t - o_t * s_t) / (s_t + kappa)
                    out.append({"decay_days": tau, "route_weight": rw, "bandwidths": bw, "kappa": kappa,
                                "val_athlete_mae": ctx.athlete_mae(ts, ts.mae(ts.pred_t + est))})
    return pd.DataFrame(out)


def best_params(table: pd.DataFrame, where=None) -> MatchParams:
    t = table if where is None else table[where(table)]
    r = t.loc[t["val_athlete_mae"].idxmin()]
    return MatchParams(float(r["decay_days"]), float(r["route_weight"]), tuple(r["bandwidths"]), float(r["kappa"]))


class Boosted:
    """Feature construction for the tree models within one fold (three-fold ridge and profiles)."""

    def __init__(self, sh: Shared, ctx: FoldContext, cfg: Exp004Config, params_a: MatchParams, params_b: MatchParams):
        s = sh.samples
        self.sh, self.ctx, self.cfg, self.pa, self.pb = sh, ctx, cfg, params_a, params_b
        resid3 = s.hr - ctx.fit3.pred
        n_rows = len(sh.workouts)
        self.p_a, self.q_a = workout_profiles(sh.cells_a, resid3, s.w, s.row, n_rows, cfg.grid_a.n_cells)
        self.p_b, self.q_b = workout_profiles(sh.cells_b, resid3, s.w, s.row, n_rows, cfg.grid_b.n_cells)
        self.k = ctx.fit3.k

    def inputs(self, view: View, block: SampleBlock) -> tuple[dict, dict]:
        sh = self.sh
        wf = workout_features(sh.raw_tokens[view.rows], view.mask, self.cfg.boost.token_decay_days)
        ea, sa, off = matching_predict(sh, view, self.p_a, self.q_a, sh.cells_a[block.idx], block.pos, self.cfg.grid_a, self.pa, self.k)
        eb, sb, _ = matching_predict(sh, view, self.p_b, self.q_b, sh.cells_b[block.idx], block.pos, self.cfg.grid_b, self.pb, self.k)
        return wf, {"decayed_offset": off, "A_estimate": ea, "A_support": sa, "B_estimate": eb, "B_support": sb}

    def matrix(self, block: SampleBlock, groups: tuple, sources: dict) -> np.ndarray:
        """`sources` maps each group to (wf, residual) inputs, so groups can come from different histories."""
        ridge = self.ctx.fit3.pred
        X = self.sh.samples.X
        return np.hstack([assemble(block, X, ridge, *sources[g], (g,)) for g in groups])


def augmented_mask(mask: np.ndarray, rng: np.random.Generator, drop: float, truncate: float) -> np.ndarray:
    """Exp 003's history dropout and truncation, drawn once per training workout."""
    u = rng.random(len(mask))
    keep = (rng.random(len(mask)) * mask.sum(axis=1)).astype(int) + 1
    positions = np.arange(mask.shape[1])[None, :]
    cut = (u >= drop) & (u < drop + truncate)
    return mask & (u >= drop)[:, None] & ~(cut[:, None] & (positions >= keep[:, None]))


def capped_windows(windows: pd.DataFrame, cap: np.ndarray) -> pd.DataFrame:
    out = windows.copy()
    out["lo"] = np.maximum(out["lo"].to_numpy(), out["hi"].to_numpy() - cap)
    out["n_prior"] = out["hi"] - out["lo"]
    return out


def run_fold(fold: int, sh: Shared, cfg: Exp004Config, cfg3, elig, cfg1, exp003: pd.DataFrame, d_settings: dict, exp003_dir: Path):
    t0 = time.time()
    s, workouts = sh.samples, sh.workouts
    n_rows = len(workouts)
    ctx = FoldContext(fold, workouts, s, cfg3, elig, cfg1, sh.raw_tokens, sh.mask, sh.start, sh.count)
    ts, targets = ctx.ts, ctx.ts.targets
    eval_rows = targets["row"].to_numpy()
    n_t = len(targets)
    own = View(eval_rows, sh.mask[eval_rows])
    preds: dict[str, np.ndarray] = {}
    costs: list[dict] = []

    def timed(model, stage, started, n=None):
        costs.append({"fold": fold, "model": model, "stage": stage, "seconds": time.time() - started, "samples": n})

    # Exp 001-003 baselines, recomputed; D with Exp 003's tuned settings.
    preds["population_ridge"] = ts.pred_t
    hist = ts.history
    resid4 = np.nan_to_num(ctx.fit4.resid_mean[hist["row"].to_numpy()])
    grid = TemporalGrid(decay_days=(60.0,), slope_lambdas=())
    end_h, start_t = hist["end_ts"].to_numpy(), targets["start_ts"].to_numpy()
    off = target_offsets(resid4, end_h, ts.windows, start_t, ctx.fit4.k, grid)
    preds["static"] = ts.pred_t + off["static"].to_numpy()[ts.t_idx]
    preds["decay60"] = ts.pred_t + off["decay_60d"].to_numpy()[ts.t_idx]
    started = time.time()
    u_all = design(s.X)
    M4, m4 = workout_moments(u_all, s.hr - ctx.fit4.pred, s.w, s.row, n_rows)
    hrows = hist["row"].to_numpy()
    u_t = u_all[ts.in_target]
    del u_all
    pcfg = cfg3.personal

    def d_pred(windows):
        th = personal_coefficients(M4[hrows], m4[hrows], hist, windows, targets, ctx.fit4.k, pcfg, d_settings["route_weight"], d_settings["slope_lambda"])
        return ts.pred_t + (u_t * th[ts.t_idx]).sum(axis=1)

    preds["D"] = d_pred(ts.windows)
    timed("D", "predict", started, len(ts.hr_t))
    preds["D_32"] = d_pred(capped_windows(ts.windows, np.full(n_t, cfg3.max_tokens)))

    # Exp 003's network, loaded, not retrained.
    set_determinism(cfg3.seed + fold, cfg3.train.threads)
    state = torch.load(exp003_dir / f"models_fold{fold}.pt", weights_only=True)
    nn_model = HistoryConditioned(s.X.shape[1], len(TOKEN_FIELDS), cfg3.train, ctx.hr_mean, ctx.hr_std, True)
    nn_model.load_state_dict(state["C"])
    started = time.time()
    preds["NN"], _ = predict_workouts(nn_model, ctx.data, eval_rows)
    timed("NN", "predict", started, len(ts.hr_t))

    def nn_view(view: View) -> np.ndarray:
        return predict_workouts(nn_model, ctx.data, eval_rows, ctx.data.tokens[view.rows], torch.from_numpy(view.mask))[0]

    # Models A and B: tune on the validation fold, apply with the four-fold ridge.
    k3, k4 = ctx.fit3.k, ctx.fit4.k
    resid3, resid4s = s.hr - ctx.fit3.pred, s.hr - ctx.fit4.pred
    tables, params = {}, {}
    for name, grid_m, cells, decays, rws, bws, kappas in (
        ("A", cfg.grid_a, sh.cells_a, cfg.a_decay_days, (1.0,), [(h, 0.0, 0.0) for h in cfg.a_speed_bandwidths], cfg.a_kappas),
        ("B", cfg.grid_b, sh.cells_b, cfg.b_decay_days, cfg.b_route_weights,
         [(a, b, c) for a in cfg.b_speed_bandwidths for b in cfg.b_grade_bandwidths for c in cfg.b_elapsed_bandwidths], cfg.b_kappas),
    ):
        started = time.time()
        p3, q3 = workout_profiles(cells, resid3, s.w, s.row, n_rows, grid_m.n_cells)
        tables[name] = tune_matching(sh, ctx, p3, q3, cells, grid_m, decays, rws, bws, kappas, k3).assign(fold=fold, model=name)
        params[name] = best_params(tables[name])
        timed(name, "tune", started)
        del p3, q3
        started = time.time()
        p4, q4 = workout_profiles(cells, resid4s, s.w, s.row, n_rows, grid_m.n_cells)
        cells_t = cells[ts.in_target]
        est, _, _ = matching_predict(sh, own, p4, q4, cells_t, ts.t_idx, grid_m, params[name], k4)
        preds[name] = ts.pred_t + est
        timed(name, "predict", started, len(ts.hr_t))
        all_view = View(eval_rows, sh.index_all[eval_rows] >= 0)
        est, _, _ = matching_predict(sh, all_view, p4, q4, cells_t, ts.t_idx, grid_m, params[name], k4, sh.index_all, sh.relation_all)
        preds[f"{name}_all"] = ts.pred_t + est
        if name == "B":
            params["B_noroute"] = best_params(tables["B"], lambda t: t["route_weight"].eq(1.0))
            est, _, _ = matching_predict(sh, own, p4, q4, cells_t, ts.t_idx, grid_m, params["B_noroute"], k4)
            preds["B_noroute"] = ts.pred_t + est
        if name == "A":  # the athlete's usual speed range (central 90% of prior time), unweighted priors
            S, _ = aggregate(p4, q4, sh.index[eval_rows], own.mask.astype(float))
            usual = usual_speed_range(S, cfg.a_speed_edges)
            sample_bin = cells_t  # the A grid has a speed axis only
            side = np.where(sample_bin < usual[ts.t_idx, 0], -1, np.where(sample_bin > usual[ts.t_idx, 1], 1, 0))
        matching = (p4, q4, cells_t, grid_m)
        if name == "A":
            match_a = matching
        else:
            match_b = matching

    def ab_view(view: View) -> dict:
        out = {}
        for name, (p4, q4, cells_t, grid_m) in (("A", match_a), ("B", match_b)):
            est, _, _ = matching_predict(sh, view, p4, q4, cells_t, ts.t_idx, grid_m, params[name], k4)
            out[name] = ts.pred_t + est
        return out

    # Gradient-boosted trees on the NN's three training folds, with its history augmentation.
    bcfg = cfg.boost
    boosted = Boosted(sh, ctx, cfg, params["A"], params["B"])
    rng = np.random.default_rng(cfg.seed + fold)
    n_prior = workouts["n_prior_window"].to_numpy()
    train_rows = np.flatnonzero(ctx.train_row & (n_prior >= 1))
    pick = sh.start[train_rows][:, None] + (rng.random((len(train_rows), bcfg.samples_per_workout)) * sh.count[train_rows][:, None]).astype(np.int64)
    pos = np.repeat(np.arange(len(train_rows)), bcfg.samples_per_workout)
    pick = pick.reshape(-1)
    keep = s.w[pick] > 0
    train_block = SampleBlock(pick[keep], pos[keep])
    train_view = View(train_rows, augmented_mask(sh.mask[train_rows], rng, cfg3.train.history_drop_prob, cfg3.train.history_truncate_prob))
    train_src = boosted.inputs(train_view, train_block)
    y_tr = (s.hr[train_block.idx] - ctx.fit3.pred[train_block.idx]).astype(np.float64)
    w_tr = s.w[train_block.idx].astype(np.float64)

    val_rows = ctx.ts_val.targets["row"].to_numpy()
    val_block = SampleBlock(np.flatnonzero(ctx.ts_val.in_target), ctx.ts_val.t_idx)
    val_src = boosted.inputs(View(val_rows, sh.mask[val_rows]), val_block)
    eval_block = SampleBlock(np.flatnonzero(ts.in_target), ts.t_idx)
    ridge3_t = ctx.fit3.pred[ts.in_target]

    def score_val(resid_pred):
        return ctx.athlete_mae(ctx.ts_val, ctx.ts_val.mae(ctx.ts_val.pred_t + resid_pred))

    gbm, gbm_tables = {}, []
    for variant, groups in VARIANTS.items():
        started = time.time()
        Xtr = boosted.matrix(train_block, groups, {g: train_src for g in groups})
        Xval = boosted.matrix(val_block, groups, {g: val_src for g in groups})
        model, n_iter, table = fit_boosting(Xtr, y_tr, w_tr, Xval, score_val, bcfg, cfg.seed + fold)
        timed(variant, "train+tune", started, len(Xtr))
        gbm[variant] = (model, n_iter, groups)
        gbm_tables.append(table.assign(fold=fold, model=variant))
        del Xtr, Xval

    def gbm_view(view: View, variants=tuple(VARIANTS), swap: dict | None = None) -> dict:
        """Predictions for `view`; `swap` maps a group to another View's inputs (group-level donor control)."""
        src = boosted.inputs(view, eval_block)
        swapped = {g: boosted.inputs(v, eval_block) for g, v in (swap or {}).items()}
        out = {}
        for variant in variants:
            model, n_iter, groups = gbm[variant]
            X = boosted.matrix(eval_block, groups, {g: swapped.get(g, src) for g in groups})
            out[variant] = ridge3_t + predict_at(model, X, n_iter)
        return out

    started = time.time()
    preds.update(gbm_view(own))
    timed("GBM (all variants)", "features+predict", started, len(ts.hr_t))

    # Controls: another athlete's history, the same donor for every model.
    donor = wrong_athlete_donors(targets["userId"].to_numpy(), np.random.default_rng(cfg.seed + 100 + fold))
    dview = View(eval_rows[donor], sh.mask[eval_rows[donor]])
    preds["NN_wrong"] = nn_view(dview)
    for name, p in ab_view(dview).items():
        preds[f"{name}_wrong"] = p
    for name, p in gbm_view(dview).items():
        preds[f"{name}_wrong"] = p
    # Group-level donor swaps for the full GBM: which group's personal information matters.
    for g in ("context", "history_hr", "residual"):
        preds[f"GBM_swap_{g}"] = gbm_view(own, ("GBM",), swap={g: dview})["GBM"]

    # Per-target scores, overall and on samples below or above the athlete's usual speed range.
    result = targets[["userId", "id", "link_group"]].copy()
    result["fold"] = fold
    for name, p in preds.items():
        assert len(p) == len(ts.hr_t), name
        result[name] = ts.mae(p)
    for label, sel in (("below_usual", side == -1), ("above_usual", side == 1)):
        den = np.bincount(ts.t_idx[sel], weights=ts.w_t[sel], minlength=n_t)
        result[f"share_{label}"] = den / np.bincount(ts.t_idx, weights=ts.w_t, minlength=n_t)
        for name in OOR_MODELS:
            num = np.bincount(ts.t_idx[sel], weights=(ts.w_t * np.abs(ts.hr_t - preds[name]))[sel], minlength=n_t)
            with np.errstate(invalid="ignore", divide="ignore"):
                result[f"{name}__{label}"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    # History amount: per-target caps drawn within each bin, the same caps for every model.
    # The last bin is every visible prior (10-32: eligible targets have at least 10).
    rng_cap = np.random.default_rng(cfg.seed + 200 + fold)
    bin_rows = []
    for lo, hi in (*cfg.history_bins, (None, cfg3.max_tokens)):
        if lo is None:
            cap, label = np.full(n_t, hi), f"all visible (10-{hi})"
        else:
            cap, label = rng_cap.integers(lo, hi + 1, n_t), (f"{lo}" if lo == hi else f"{lo}-{hi}")
        cview = View(eval_rows, own.mask & (np.arange(own.mask.shape[1])[None, :] < cap[:, None]))
        win = capped_windows(ts.windows, cap)
        o = target_offsets(resid4, end_h, win, start_t, k4, grid)
        cp = {"static": ts.pred_t + o["static"].to_numpy()[ts.t_idx], "decay60": ts.pred_t + o["decay_60d"].to_numpy()[ts.t_idx],
              "D": d_pred(win)}
        if lo is None:  # the models below already see exactly these priors
            cp.update({m: preds[m] for m in ("NN", "A", "B", *VARIANTS)})
        else:
            cp.update({"NN": nn_view(cview), **ab_view(cview), **gbm_view(cview)})
        for name, p in cp.items():
            bin_rows.append(pd.DataFrame({"userId": targets["userId"].to_numpy(), "link_group": targets["link_group"].to_numpy(),
                                          "model": name, "history": label, "mae": ts.mae(p)}))
    bins = pd.concat(bin_rows, ignore_index=True).assign(fold=fold)

    # Reproduction of Exp 003 on these targets.
    ref = result[["userId", "id"]].merge(exp003, on=["userId", "id"], how="left")
    repro = {f"max_abs_diff_{m}": float(np.nanmax(np.abs(result[m].to_numpy() - ref[r].to_numpy())))
             for m, r in (("NN", "C"), ("D", "D"), ("static", "static"), ("decay60", "decay60"), ("population_ridge", "population_ridge"))}

    info = {"fold": fold, "val_fold": ctx.val_fold, "targets": n_t, "athletes": int(targets["userId"].nunique()),
            "gbm_train_rows": int(len(train_block.idx)), "gbm_train_workouts": int(len(train_rows)),
            **{f"{n}_params": str(asdict(params[n])) for n in ("A", "B", "B_noroute")},
            **{f"{v}_leaves": int(gbm[v][0].max_leaf_nodes) for v in VARIANTS}, **{f"{v}_trees": int(gbm[v][1]) for v in VARIANTS},
            **repro, "seconds": round(time.time() - t0, 1)}
    tuning = pd.concat([tables["A"], tables["B"]], ignore_index=True)
    tuning["bandwidths"] = tuning["bandwidths"].astype(str)
    log.info("fold %s: %s", fold, {m: round(float(result[m].mean()), 3) for m in MAIN})
    return dict(result=result, bins=bins, costs=costs, info=info, tuning=tuning, gbm_tuning=pd.concat(gbm_tables, ignore_index=True),
                nn_params=sum(v.numel() for v in nn_model.state_dict().values() if v.dtype.is_floating_point))


# Analysis ------------------------------------------------------------------------

MODEL_LABELS = {
    "population_ridge": "Population ridge (Exp 001)", "static": "Static offset (Exp 001)", "decay60": "Time-decayed offset (Exp 002)",
    "D": "Route/pace-aware personal linear (Exp 003 D)", "D_32": "Exp 003 D, 32 most recent priors",
    "A": "A: speed-band history", "A_all": "A, all window priors", "B": "B: kernel history matching",
    "B_noroute": "B without route weighting", "B_all": "B, all window priors",
    "GBM_ctx": "GBM, context only (no history HR)", "GBM_tok": "GBM, NN-matched token features", "GBM": "GBM, tokens + A/B features",
    "NN": "NN: Exp 003 history-conditioned network",
    "A_wrong": "A, another athlete's history", "B_wrong": "B, another athlete's history",
    "GBM_ctx_wrong": "GBM ctx, another athlete's history", "GBM_tok_wrong": "GBM tok, another athlete's history",
    "GBM_wrong": "GBM, another athlete's history", "NN_wrong": "NN, another athlete's history",
    "GBM_swap_context": "GBM, context features from another athlete",
    "GBM_swap_history_hr": "GBM, token HR features from another athlete",
    "GBM_swap_residual": "GBM, A/B residual features from another athlete",
}
MAIN = ["population_ridge", "static", "decay60", "D", "A", "B", "GBM_ctx", "GBM_tok", "GBM", "NN"]
SENSITIVITY = ["D_32", "A_all", "B_all", "B_noroute"]
CONTROLS = ["A_wrong", "B_wrong", "GBM_ctx_wrong", "GBM_tok_wrong", "GBM_wrong", "NN_wrong",
            "GBM_swap_context", "GBM_swap_history_hr", "GBM_swap_residual"]
OOR_MODELS = ["static", "decay60", "D", "A", "B", "GBM_tok", "GBM", "NN"]


def paired_table(results: pd.DataFrame, pairs: list[tuple[str, str]], cfg: Exp004Config) -> pd.DataFrame:
    rows = []
    for model, base in pairs:
        per = results.groupby(["userId", "link_group"])[[model, base]].mean().reset_index()
        b = cluster_bootstrap(per, [model, base], cfg.bootstrap_reps, cfg.seed, base=base).iloc[0]
        rows.append({"model": model, "baseline": base, "model_mae": b["athlete_mean_mae"], "baseline_mae": per[base].mean(),
                     "difference": b[f"diff_vs_{base}"], "ci_low": b["diff_ci_low"], "ci_high": b["diff_ci_high"],
                     "share_athletes_better": float((per[model] < per[base]).mean())})
    return pd.DataFrame(rows)


def strata_rows(sub: pd.DataFrame, models: list[str], base: str, cfg: Exp004Config, **labels) -> pd.DataFrame | None:
    per = sub.groupby(["userId", "link_group"])[models].mean().reset_index()
    if len(per) < 10:
        return None
    boot = cluster_bootstrap(per, models, cfg.bootstrap_reps, cfg.seed, base=base)
    return boot.assign(targets=len(sub), athletes=len(per), **labels)


def analyse(results: pd.DataFrame, outs: list, cfg: Exp004Config, nn_train_seconds: float) -> dict:
    models = MAIN + SENSITIVITY + CONTROLS
    per = results.groupby(["userId", "link_group"])[models].mean().reset_index()
    overall = cluster_bootstrap(per, models, cfg.bootstrap_reps, cfg.seed, base="NN")
    overall["label"] = overall["model"].map(MODEL_LABELS)
    overall["share_athletes_better_than_NN"] = [(per[m] < per["NN"]).mean() for m in models]

    pairs = [(m, "NN") for m in ("D", "A", "B", "GBM_ctx", "GBM_tok", "GBM")] + [
        ("A", "decay60"), ("B", "A"), ("B", "B_noroute"), ("B", "D"), ("GBM_tok", "GBM_ctx"), ("GBM", "GBM_tok"),
        ("GBM", "B"), ("GBM", "D"), ("GBM_tok", "D"), ("D_32", "D"), ("A_all", "A"), ("B_all", "B"),
        ("NN", "NN_wrong"), ("GBM", "GBM_wrong"), ("GBM_tok", "GBM_tok_wrong"), ("B", "B_wrong"), ("A", "A_wrong"),
        ("GBM_ctx", "GBM_ctx_wrong"), ("GBM", "GBM_swap_context"), ("GBM", "GBM_swap_history_hr"), ("GBM", "GBM_swap_residual"),
        ("GBM_ctx", "population_ridge"),
    ]
    paired = paired_table(results, pairs, cfg)

    # Strata: Exp 003's descriptors (all window priors) plus sample-level speed range.
    r = results.copy()
    r["route"] = np.where(r["new_route"], "new route", "familiar route")
    sp = (0, 9, 11, 13, np.inf)
    r["speed_stratum"] = pd.cut(r["target_speed_kmh"], sp, right=False,
                                labels=[f"{a:g}-{b:g} km/h" if np.isfinite(b) else f">={a:g} km/h" for a, b in zip(sp[:-1], sp[1:])])
    strata_models = ["static", "D", "A", "B", "GBM_tok", "GBM", "NN"]
    rows = []
    for column in ("route", "speed_vs_history", "speed_stratum"):
        for value, sub in r.groupby(column, observed=True):
            out = strata_rows(sub, strata_models, "NN", cfg, by=column, stratum=str(value))
            if out is not None:
                rows.append(out)
    for label in ("below_usual", "above_usual"):
        cols = [f"{m}__{label}" for m in OOR_MODELS]
        sub = r[r[f"share_{label}"] >= 0.05].dropna(subset=cols)  # at least 5% of the workout's time outside the usual range
        sub = sub[["userId", "link_group", *cols]].rename(columns=dict(zip(cols, OOR_MODELS)))
        out = strata_rows(sub, [m for m in OOR_MODELS if m in strata_models], "NN", cfg,
                          by="samples outside usual speed range", stratum=label.replace("_", " ") + " (those samples only)")
        if out is not None:
            rows.append(out)
    strata = pd.concat(rows, ignore_index=True)[["by", "stratum", "targets", "athletes", "model", "athlete_mean_mae",
                                                 "diff_vs_NN", "diff_ci_low", "diff_ci_high"]]

    bins = pd.concat([o["bins"] for o in outs], ignore_index=True)
    wide = bins.pivot_table(index=["userId", "link_group", "fold", "history"], columns="model", values="mae", aggfunc="first")
    wide = wide.reset_index()
    hist_rows = []
    order = list(dict.fromkeys(bins["history"]))
    bin_models = ["static", "decay60", "D", "A", "B", "GBM_ctx", "GBM_tok", "GBM", "NN"]
    for label in order:
        sub = wide[wide["history"].eq(label)]
        out = strata_rows(sub, bin_models, "NN", cfg, history=label)
        hist_rows.append(out)
    history = pd.concat(hist_rows, ignore_index=True)[["history", "model", "athlete_mean_mae", "ci_low", "ci_high", "diff_vs_NN", "diff_ci_low", "diff_ci_high"]]

    info = pd.DataFrame([o["info"] for o in outs])
    tuning = pd.concat([o["tuning"] for o in outs], ignore_index=True)
    tuning_summary = (tuning.groupby(["model", "decay_days", "route_weight", "bandwidths", "kappa"])["val_athlete_mae"].mean()
                      .reset_index().sort_values(["model", "val_athlete_mae"]).groupby("model").head(5))
    gbm_tuning = pd.concat([o["gbm_tuning"] for o in outs], ignore_index=True)

    costs = pd.DataFrame([c for o in outs for c in o["costs"]])
    cost = costs.groupby(["model", "stage"]).agg(seconds=("seconds", "sum"), samples=("samples", "sum")).reset_index()
    nn_params = outs[0]["nn_params"]
    complexity = pd.DataFrame([
        {"model": "D", "fitted_per_fold": "4x4 linear system per target; 2 settings tuned in Exp 003", "global_parameters": 2},
        {"model": "A", "fitted_per_fold": f"{cfg.grid_a.n_cells} speed cells per target; 3 settings tuned", "global_parameters": 3},
        {"model": "B", "fitted_per_fold": f"{cfg.grid_b.n_cells} cells per target; 6 settings tuned", "global_parameters": 6},
        *[{"model": v, "fitted_per_fold": f"trees: {info[f'{v}_trees'].min()}-{info[f'{v}_trees'].max()}, leaves "
           f"{sorted(set(info[f'{v}_leaves']))}; {len(feature_names(VARIANTS[v]))} features",
           "global_parameters": int((info[f"{v}_trees"] * info[f"{v}_leaves"]).mean())} for v in VARIANTS],
        {"model": "NN", "fitted_per_fold": f"{nn_params:,} weights; trained in Exp 003 ({nn_train_seconds / 60:.0f} min over 5 folds, CPU)",
         "global_parameters": nn_params},
    ])

    # Failure cases: targets where the best conventional model and the NN disagree most.
    diff = results["GBM"] - results["NN"]
    failure = pd.DataFrame([
        {"group": label, "targets": len(g), "athletes": g["userId"].nunique(), "mean_GBM_minus_NN": float((g["GBM"] - g["NN"]).mean()),
         "share_new_route": float(g["new_route"].mean()), "share_unusual_speed": float((g["speed_vs_history"] != "usual").mean()),
         "median_prior_workouts": float(g["n_prior"].median()), "median_days_since_last": float(g["days_since_last_prior"].median()),
         "median_target_speed_kmh": float(g["target_speed_kmh"].median()), "mean_NN_mae": float(g["NN"].mean()), "mean_GBM_mae": float(g["GBM"].mean())}
        for label, g in (("all targets", results), ("GBM worse than NN by >5 bpm", results[diff > 5]),
                         ("NN worse than GBM by >5 bpm", results[diff < -5]))
    ])
    large = pd.DataFrame([{"model": m, "targets_mae_over_25": int((results[m] > 25).sum()),
                           "targets_mae_over_15": int((results[m] > 15).sum())} for m in MAIN])
    return {"overall": overall, "paired": paired, "strata": strata, "history": history, "fold_info": info,
            "matching_tuning": tuning_summary, "gbm_tuning": gbm_tuning, "costs": cost, "complexity": complexity,
            "failure_cases": failure, "large_errors": large}


def run(processed: Path, sequence_dir: Path, report_dir: Path, data_dir: Path, exp003_dir: Path, cfg: Exp004Config,
        folds: list[int] | None = None) -> dict:
    started = time.time()
    cfg1, elig = Exp001Config(), EligibilityConfig()
    cfg3 = load_exp003_config(Path(cfg.exp003_config))
    tables, figures = report_dir / "tables", report_dir / "figures"
    for d in (tables, figures, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    workouts = load_training_workouts(processed, EXTRA_COLUMNS)
    table = load_sequences(sequence_dir, workouts)
    samples, checks = build_samples(table, cfg1, FeatureConfig())
    del table
    workouts = pd.concat([workouts, checks], axis=1)
    n_rows = len(workouts)
    start = np.searchsorted(samples.row, np.arange(n_rows))
    count = np.diff(np.r_[start, len(samples.row)])

    # History exactly as Exp 003 built it (the NN's weights depend on these normalizers).
    summaries = workout_summaries(samples.hr, samples.X, samples.w, samples.row, samples.elapsed, n_rows)
    index, n_prior = history_index(workouts, elig.window_days, cfg3.max_tokens)
    workouts["n_prior_window"] = n_prior
    relation = relation_features(workouts, index, cfg3.route_radius_km)
    mask = index >= 0
    safe = np.where(mask, index, 0)
    raw_tokens = np.concatenate([summaries.to_numpy()[safe], relation], axis=-1)
    raw_tokens[~mask] = 0.0
    index_all, _ = history_index(workouts, elig.window_days, int(n_prior.max()))
    relation_all = relation_features(workouts, index_all, cfg3.route_radius_km)
    log.info("history: up to %s priors in the window (tokens capped at %s)", int(n_prior.max()), cfg3.max_tokens)
    sh = Shared(workouts, samples, raw_tokens, mask, index, relation, index_all, relation_all, start, count,
                cfg.grid_a.index(samples.X, samples.elapsed), cfg.grid_b.index(samples.X, samples.elapsed))

    exp003 = pd.read_parquet(exp003_dir / "target_metrics.parquet")
    fold_info3 = pd.read_csv(Path("reports/experiments/exp003/tables/fold_info.csv")).set_index("fold")
    curves3 = pd.read_csv(Path("reports/experiments/exp003/tables/training_curves.csv"))
    nn_train_seconds = float(curves3.loc[curves3["model"].eq("C"), "seconds"].sum())

    outs = []
    for fold in folds if folds else range(SplitConfig().cv_folds):
        d_settings = {"route_weight": float(fold_info3.loc[fold, "D_route_weight"]), "slope_lambda": float(fold_info3.loc[fold, "D_slope_lambda"])}
        outs.append(run_fold(fold, sh, cfg, cfg3, elig, cfg1, exp003, d_settings, exp003_dir))
    if folds:  # debug run: no report
        for o in outs:
            log.info("info %s", o["info"])
            log.info("costs %s", pd.DataFrame(o["costs"]).to_string())
            log.info("means %s", o["result"].drop(columns=["userId", "id", "link_group"]).groupby(o["result"]["userId"]).mean().mean().round(3).to_string())
        return {}

    results = pd.concat([o["result"] for o in outs], ignore_index=True)
    descriptors = exp003[["userId", "id", "n_prior", "new_route", "speed_vs_history", "target_speed_kmh", "days_since_last_prior"]]
    results = results.merge(descriptors, on=["userId", "id"], how="left", validate="one_to_one")
    results.to_parquet(data_dir / "target_metrics.parquet", index=False)
    analysis = analyse(results, outs, cfg, nn_train_seconds)
    for name, frame in analysis.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    figures_out(analysis, figures)

    import sklearn

    manifest = {
        "experiment": "004", "filter_version": FILTER_VERSION, "git_commit": _git_commit(), "config": asdict(cfg),
        "exp003_config": asdict(cfg3), "torch": torch.__version__, "sklearn": sklearn.__version__,
        "python": platform.python_version(), "targets": len(results), "seconds": round(time.time() - started, 1),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(render(analysis, manifest, cfg))
    return manifest


# Figures and report --------------------------------------------------------------

def figures_out(a: dict, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..report import BLUE, INK, MUTED, ORANGE, _save, _style

    aqua = "#1baf7a"
    _style()
    neural = {"NN"}
    ov = a["overall"].set_index("model").loc[MAIN + CONTROLS].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for yi, (m, row) in enumerate(ov.iterrows()):
        color = MUTED if m in CONTROLS else ORANGE if m in neural else BLUE
        ax.errorbar(row["athlete_mean_mae"], yi, xerr=[[row["athlete_mean_mae"] - row["ci_low"]], [row["ci_high"] - row["athlete_mean_mae"]]],
                    fmt="o", color=color, capsize=3, linewidth=2, markersize=6)
        ax.text(row["ci_high"] + 0.1, yi, f"{row['athlete_mean_mae']:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(np.arange(len(ov)), [MODEL_LABELS[m] for m in ov.index], fontsize=8)
    ax.set_xlabel("HR MAE (bpm), athlete mean; bars: 95% interval (link-group bootstrap)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Same targets for every model\nblue conventional, orange neural, grey controls", fontsize=10)
    _save(fig, fig_dir / "mae_by_model.png")

    p = a["paired"]
    show = p[p["baseline"].eq("NN")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3))
    y = np.arange(len(show))
    ax.errorbar(show["difference"], y, xerr=[show["difference"] - show["ci_low"], show["ci_high"] - show["difference"]],
                fmt="o", color=BLUE, capsize=3, linewidth=2)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(y, [MODEL_LABELS[m] for m in show["model"]], fontsize=8)
    ax.set_xlabel("Paired difference from the NN, athlete-mean MAE (bpm); above 0: NN better")
    ax.grid(axis="y", visible=False)
    ax.set_title("Conventional models against the neural network")
    _save(fig, fig_dir / "paired_vs_nn.png")

    h = a["history"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    order = list(dict.fromkeys(h["history"]))
    x = np.arange(len(order))
    for model, color in (("static", MUTED), ("D", aqua), ("B", BLUE), ("GBM", "#7a5af5"), ("NN", ORANGE)):
        m = h[h["model"].eq(model)].set_index("history").loc[order]
        ax.plot(x, m["athlete_mean_mae"], marker="o", color=color, linewidth=2, label=MODEL_LABELS[model])
        ax.fill_between(x, m["ci_low"], m["ci_high"], color=color, alpha=0.12, linewidth=0)
    ax.set_xticks(x, order)
    ax.set_xlabel("Most recent prior workouts visible to every model")
    ax.set_ylabel("HR MAE (bpm)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Error against amount of history")
    _save(fig, fig_dir / "history_bins.png")

    st = a["strata"]
    keep = st[st["model"].isin(["D", "B", "GBM", "NN"])]
    labels = list(dict.fromkeys(keep["stratum"]))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.2
    for i, (model, color) in enumerate((("D", aqua), ("B", BLUE), ("GBM", "#7a5af5"), ("NN", ORANGE))):
        m = keep[keep["model"].eq(model)].set_index("stratum").reindex(labels)
        ax.bar(np.arange(len(labels)) + (i - 1.5) * width, m["athlete_mean_mae"], width * 0.9, color=color, label=MODEL_LABELS[model])
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=7, rotation=25, ha="right")
    ax.set_ylabel("HR MAE (bpm)")
    ax.legend(fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_title("Unfamiliar routes and speeds")
    _save(fig, fig_dir / "strata.png")


def render(a: dict, manifest: dict, cfg: Exp004Config) -> str:
    from ..report import _md

    ov = a["overall"]
    show = ov[ov["model"].isin(MAIN + SENSITIVITY)][["label", "athlete_mean_mae", "ci_low", "ci_high", "diff_vs_NN", "diff_ci_low", "diff_ci_high", "share_athletes_better_than_NN"]]
    controls = ov[ov["model"].isin(CONTROLS)][["label", "athlete_mean_mae", "ci_low", "ci_high"]]
    paired = a["paired"].assign(model=lambda d: d["model"].map(MODEL_LABELS), baseline=lambda d: d["baseline"].map(MODEL_LABELS))
    info = a["fold_info"]
    repro_cols = [c for c in info.columns if c.startswith("max_abs_diff_")]
    return f"""# Experiment 004: is neural representation learning necessary?

Training split only, grouped 5-fold CV (frozen filters {manifest['filter_version']}, base commit
`{manifest['git_commit']}` plus uncommitted Exp 003 and 004 code). **The held-out test set was not loaded.**
The target is heart rate. Better HR prediction is not evidence of VO2 max estimation, and
nothing here estimates VO2 max.

## Question

Given about the same workout-history information as Exp 003's history-conditioned
network, can conventional models match it?

## Results

Athlete-mean MAE in bpm on the same {manifest['targets']:,} targets for every model; 95% intervals from
{cfg.bootstrap_reps} link-group bootstrap resamples; differences are paired against the NN.

{_md(show)}

![MAE by model](figures/mae_by_model.png)

{inference(a)}
## Models and information

| Model | History it reads | Fitted or tuned on |
| --- | --- | --- |
| Static, time-decayed, D | Per-workout residuals of the population ridge; D also per-workout speed, grade, elapsed moments and start location | Ridge on four training folds; D's two settings as tuned in Exp 003 |
| A: speed-band history | Per-sample residuals binned into {cfg.grid_a.n_cells} speed cells of 0.5 km/h, each prior workout counted once, weighted by recency; Gaussian smoothing across speed; shrinkage of each cell toward the athlete's decayed offset | Decay, bandwidth, and shrinkage chosen on the validation fold |
| B: kernel history matching | Per-sample residuals binned into {cfg.grid_b.n_cells} speed x grade x elapsed cells; weighted by recency and same start; smoothed across all three axes (binned Nadaraya-Watson); shrinkage as A | Decay, route weight, three bandwidths, and shrinkage chosen on the validation fold |
| GBM_ctx | Sample inputs plus the NN's history tokens without any HR fields (workload, routes, timing) | Three NN training folds, NN history augmentation; leaves and trees chosen on the validation fold |
| GBM_tok | Sample inputs plus summaries of the NN's history tokens, HR included: the same information as the NN | As GBM_ctx |
| GBM | GBM_tok plus A's and B's estimates and support at this sample, and the decayed offset | As GBM_ctx (A and B settings from the same validation fold) |
| NN | Exp 003's network: sample inputs plus up to 32 history tokens with attention pooling | Exp 003 weights, loaded, not retrained |

Every model sees the same priors: the 32 most recent workouts in the window that ended
before the target started. D, static and decayed use all window priors as in Exp 003; D
restricted to 32 is in the table above. A and B read per-sample residuals of prior
workouts, more detail than the NN's tokens hold; GBM_tok is the information-matched comparison.

Exp 003 reproduction on these targets (largest absolute per-target difference, bpm):

{_md(info[['fold'] + repro_cols])}

## Paired comparisons

{_md(paired[['model', 'baseline', 'model_mae', 'baseline_mae', 'difference', 'ci_low', 'ci_high', 'share_athletes_better']])}

![Paired](figures/paired_vs_nn.png)

## Personalization or context?

{_md(controls)}

"Another athlete's history" gives each target the full history of a random target from a
different athlete, the same donor for every model. The GBM swap rows replace one feature
group at a time with the donor's, leaving the rest of the athlete's own history in place.

## History amount

Each target's history is cut to its most recent n priors, with n drawn uniformly in the
bin, the same n for every model. Eligible targets all have at least 10 priors, so the
short-history bins are truncations of long histories, not athletes who truly have little history.

{_md(a['history'])}

![History](figures/history_bins.png)

## Unfamiliar routes and speeds

Route and workout-speed strata use all window priors (Exp 003's descriptors). "Samples
outside the usual speed range" scores only the target's samples whose speed is below the
5th or above the 95th percentile of the athlete's prior time (32 most recent priors), for
targets with at least 5% of their time there.

{_md(a['strata'])}

![Strata](figures/strata.png)

## Tuning

A and B, five best settings by mean validation MAE over folds:

{_md(a['matching_tuning'])}

Chosen per fold, and tree models:

{_md(info.drop(columns=repro_cols))}

Tree models, best validation MAE per leaf setting (mean over folds):

{_md(a['gbm_tuning'].groupby(['model', 'max_leaf_nodes'])['val_athlete_mae'].min().reset_index())}

**Decision recorded.** A one-fold debug run (fold 0, before any full run) chose settings
at the edges of the first grids: shrinkage kappa 0.25 (smallest) for A and B, B's
smallest speed and largest grade and elapsed bandwidths, and all 500 trees for GBM_tok. An
edge optimum suggests an under-tuned baseline, the same rule that widened Exp 003's D grid,
so before the full run the grids were widened to kappa {list(cfg.a_kappas)}, A speed bandwidths
{list(cfg.a_speed_bandwidths)}, B bandwidths speed {list(cfg.b_speed_bandwidths)}, grade {list(cfg.b_grade_bandwidths)},
elapsed {list(cfg.b_elapsed_bandwidths)}, and up to {cfg.boost.max_iter} trees. Choices still use only the validation
fold. Fold 0's outer-fold results had been seen when this was decided, so this is
disclosed as a researcher degree of freedom. The NN was not retuned at all, which favours
the conventional models.

## Cost and complexity

{_md(a['complexity'])}

Wall-clock seconds summed over folds (CPU, this machine; NN training from Exp 003's logs):

{_md(a['costs'])}

## Failure cases

{_md(a['failure_cases'])}

{_md(a['large_errors'])}

## Limitations

- HR is the target; nothing here measures or validates aerobic fitness.
- Short-history bins truncate long histories; athletes who really have few workouts may differ.
- The NN was not retrained, so its numbers carry Exp 003's single architecture and
  training budget; the conventional models got small, pre-declared tuning grids.
- The tree models were tuned on the same validation fold that chose A's and B's settings.
- The usual-speed range and route descriptors are coarse proxies; weather and effort are unknown.

Runtime: {manifest['seconds'] / 60:.0f} minutes.
"""


def inference(a: dict) -> str:
    """Interpretation, with every number read from the analysis tables."""
    ov = a["overall"].set_index("model")
    pr = a["paired"].set_index(["model", "baseline"])
    hist = a["history"].set_index(["history", "model"])
    st = a["strata"].set_index(["stratum", "model"])
    info = a["fold_info"]

    def vs_nn(m):
        r = ov.loc[m]
        return f"{r.diff_vs_NN:+.2f} [{r.diff_ci_low:+.2f}, {r.diff_ci_high:+.2f}]"

    def pair(m, b, d=2):
        r = pr.loc[(m, b)]
        return f"{r.difference:+.{d}f} [{r.ci_low:+.{d}f}, {r.ci_high:+.{d}f}]"

    def ci(table, key):
        r = table.loc[key]
        return f"{r.diff_vs_NN:+.2f} [{r.diff_ci_low:+.2f}, {r.diff_ci_high:+.2f}]"

    first_bin = hist.index.get_level_values(0)[0]
    kappas = sorted({eval(p)["kappa"] for p in pd.concat([info["A_params"], info["B_params"]])})
    return f"""## What the results say

Differences are model minus NN, athlete-mean bpm with paired 95% intervals; negative favours the model.

**Established on the training-split CV (not on the test set):**

1. *Same information, the NN keeps a small edge.* The trees given summaries of the NN's own
   history tokens (GBM_tok) are {vs_nn('GBM_tok')} bpm worse; {ov.loc['GBM_tok', 'share_athletes_better_than_NN']:.0%} of athletes do better with GBM_tok.
2. *With more detailed history, a conventional model wins by a small margin.* GBM, which adds
   A's and B's sample-level matching estimates, is {vs_nn('GBM')} bpm against the NN and better for
   {ov.loc['GBM', 'share_athletes_better_than_NN']:.0%} of athletes. Those features carry information the tokens do not (per-sample
   residuals of prior workouts), so this is not a like-for-like architecture test: it shows that
   exposing finer history helps more than the model class. GBM minus GBM_tok is {pair('GBM', 'GBM_tok')}.
3. *Matching by condition beats matching by speed alone.* B minus A {pair('B', 'A')}; route
   weighting helps B by {pair('B', 'B_noroute')}. Neither matching model reaches the NN (A {vs_nn('A')}, B {vs_nn('B')}).
4. *Almost all of the gain is personal HR history.* With another athlete's history every model is
   worse than the population ridge ({ov.loc['population_ridge', 'athlete_mean_mae']:.2f}): NN {ov.loc['NN_wrong', 'athlete_mean_mae']:.2f}, GBM {ov.loc['GBM_wrong', 'athlete_mean_mae']:.2f}, B {ov.loc['B_wrong', 'athlete_mean_mae']:.2f}. Trees without any
   history HR (GBM_ctx, {ov.loc['GBM_ctx', 'athlete_mean_mae']:.2f}) improve on the ridge only by {-pr.loc[('GBM_ctx', 'population_ridge')].difference:.2f}.
5. *GBM leans on the matching features.* Replacing only them with another athlete's raises GBM
   to {ov.loc['GBM_swap_residual', 'athlete_mean_mae']:.2f}; replacing the token HR summaries raises it to {ov.loc['GBM_swap_history_hr', 'athlete_mean_mae']:.2f}, the workload context to {ov.loc['GBM_swap_context', 'athlete_mean_mae']:.2f}.
   A swap measures how much the model trusts a group when it is inconsistent with the rest,
   not a clean importance.
6. *History beyond the 32 most recent priors adds nothing:* D_32 minus D {pair('D_32', 'D', 3)}, A_all minus A
   {pair('A_all', 'A', 3)}, B_all minus B {pair('B_all', 'B', 3)}.

**Where the NN is strongest.** With one prior workout, GBM's advantage is gone ({ci(hist, (first_bin, 'GBM'))}),
the NN beats GBM_tok ({ci(hist, (first_bin, 'GBM_tok'))}), A ({ci(hist, (first_bin, 'A'))}) and B ({ci(hist, (first_bin, 'B'))}). At 2-10 priors no
GBM-vs-NN interval excludes zero. The matching models fail most on new routes (B {ci(st, ('new route', 'B'))})
and on samples above the athlete's usual speed (B {ci(st, ('above usual (those samples only)', 'B'))}), where their cells have
no support and they fall back to the athlete's offset; the NN and the trees do not show that drop
(GBM on new routes {ci(st, ('new route', 'GBM'))}, above usual speed {ci(st, ('above usual (those samples only)', 'GBM'))}).

**Hypotheses, not tested here (each is falsifiable):**

- *The NN's same-information edge comes from reading tokens jointly rather than as pre-averaged
  summaries.* Prediction: trees given the newest few tokens unaggregated close most of GBM_tok's
  {ov.loc['GBM_tok', 'diff_vs_NN']:.2f} bpm gap; an NN with mean pooling in place of attention loses most of it.
- *GBM's win is information, not architecture.* Prediction: the NN given the same A/B estimates as
  inputs matches or beats GBM. If it does not, the trees' handling of these features matters.
- *The NN's one-prior advantage is a better population prior learned from many athletes.* Prediction:
  it shrinks when the trees are trained on targets with truly short histories (Exp 005's question).

**Caveats specific to this run.** A's and B's chosen shrinkage was kappa {', '.join(f'{k:g}' for k in kappas)} in every fold, the
smallest value of the widened grid, so they may still be slightly under-tuned (they would be
weaker baselines, not stronger). The NN was not retuned. Training costs for folds 2-4 are inflated
because the run was moved to background priority (efficiency cores) partway through fold 2; the
results are unaffected.

"""


TABLES = ("overall", "paired", "strata", "history", "fold_info", "matching_tuning", "gbm_tuning", "costs", "complexity",
          "failure_cases", "large_errors")


def render_from_tables(report_dir: Path, data_dir: Path, cfg: Exp004Config) -> None:
    a = {n: pd.read_csv(report_dir / "tables" / f"{n}.csv") for n in TABLES}
    manifest = json.loads((data_dir / "manifest.json").read_text())
    figures_out(a, report_dir / "figures")
    (report_dir / "summary.md").write_text(render(a, manifest, cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 004: conventional history models against the NN (training split only)")
    parser.add_argument("--config", type=Path, default=Path("configs/exp004.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp004"))
    parser.add_argument("--folds", type=int, nargs="*", help="debug: run only these folds (no report)")
    parser.add_argument("--render-only", action="store_true", help="rebuild summary.md and figures from saved tables")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config if args.config.exists() else None)
    if args.render_only:
        render_from_tables(args.report_dir, args.data_dir / "experiments" / "exp004", cfg)
        return
    run(args.data_dir / "processed", args.data_dir / "interim" / "hr_sequences", args.report_dir,
        args.data_dir / "experiments" / "exp004", args.data_dir / "experiments" / "exp003", cfg, args.folds)


if __name__ == "__main__":
    main()
