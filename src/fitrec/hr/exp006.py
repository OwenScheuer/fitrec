"""Experiment 006: is the trees' advantage over the network information or architecture?

Training split only; the held-out test set is never read (Exp 001's guarded loader).
Folds, targets, and metric are those of Experiments 004 (frozen v2 targets) and 005
(early-history cohort e5-v1).

Exp 004's best trees (GBM) see five per-sample inputs the network never sees: the
time-decayed offset and Models A's and B's matching estimates and support at this
sample's speed (and grade and elapsed time) cell. For outer fold f:

- NN_res: Exp 003's network with those five inputs appended to each sample's inputs.
- NN_fixed: the same network without them. Both are trained on the trees' training
  workouts with the trees' own fixed history augmentation draw (Exp 004's random
  stream), so the two differ only in the five inputs.
- MLP_feat: a plain MLP on the trees' exact feature matrix and training samples, so it
  differs from GBM only in the learner.
- Trees (GBM_tok, GBM, GBM_fs) are loaded from Exp 005's cache; they reproduce Exp 004
  per target. Exp 003's network (NN) is loaded from its saved weights.

Every new network is trained with three seeds and early-stopped on the validation fold
v = (f + 1) mod 5; normalizers come from the training folds only.

Run with `python -m fitrec.hr.exp006 --config configs/exp006.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ..config import FILTER_VERSION, EligibilityConfig, SplitConfig
from .boosting import GROUPS, VARIANTS, SampleBlock, predict_at
from .exp003 import FoldContext, wrong_athlete_donors
from .exp003 import load_config as load_exp003_config
from .exp004 import Boosted, View, augmented_mask
from .exp004 import load_config as load_exp004_config
from .exp005 import BINS, Evaluator, build_cohort, build_shared, matched_donors, read_exp004_settings
from .exp005 import load_config as load_exp005_config
from .experiment import Exp001Config, _git_commit, cluster_bootstrap, target_set
from .features import FEATURES
from .history import TOKEN_FIELDS
from .matching import aggregate, usual_speed_range, workout_profiles
from .nets import HistoryConditioned, SampleModel, Standardizer, WorkoutData, predict_samples, set_determinism, train_history_model, train_sample_model

log = logging.getLogger("fitrec.exp006")

RESIDUAL = GROUPS["residual"]  # decayed_offset, A_estimate, A_support, B_estimate, B_support


@dataclass(frozen=True)
class Exp006Config:
    seed: int = 6
    bootstrap_reps: int = 2000
    nn_seeds: tuple = (61, 62, 63)
    exp003_config: str = "configs/exp003.json"
    exp004_config: str = "configs/exp004.json"
    exp005_config: str = "configs/exp005.json"


def load_config(path: Path | None) -> Exp006Config:
    cfg = Exp006Config()
    if path is None:
        return cfg
    raw = json.loads(Path(path).read_text())
    top = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.get("experiment", {}).items()}
    unknown = set(top) - {f.name for f in fields(Exp006Config)}
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    return replace(cfg, **top)


# Inputs --------------------------------------------------------------------------

def sample_block(rows: np.ndarray, start: np.ndarray, count: np.ndarray) -> SampleBlock:
    """Every sample of `rows`, in row order; `pos` is each sample's position in `rows`."""
    n = count[rows]
    first = np.repeat(start[rows] - np.r_[0, np.cumsum(n)[:-1]], n)
    return SampleBlock(first + np.arange(n.sum()), np.repeat(np.arange(len(rows)), n))


def residual_inputs(src: dict, block: SampleBlock) -> np.ndarray:
    """GBM's residual group for `block`, from `Boosted.inputs`' second output."""
    return np.column_stack([src["decayed_offset"][block.pos] if name == "decayed_offset" else src[name]
                            for name in RESIDUAL]).astype(np.float32)


class FeaturePrep:
    """Standardize on training rows; missing values become 0 plus an indicator column."""

    def __init__(self, X: np.ndarray, w: np.ndarray):
        self.mean, self.std, missing = np.zeros(X.shape[1]), np.ones(X.shape[1]), []
        for j in range(X.shape[1]):
            ok = np.isfinite(X[:, j])
            if not ok.all():
                missing.append(j)
            mean = np.average(X[ok, j].astype(np.float64), weights=w[ok])
            std = np.sqrt(np.average((X[ok, j] - mean) ** 2, weights=w[ok]))
            self.mean[j], self.std[j] = mean, std if std > 1e-6 else 1.0
        self.missing = np.array(missing, dtype=int)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        z = np.nan_to_num((X - self.mean) / self.std)
        return np.hstack([z, ~np.isfinite(X[:, self.missing])]).astype(np.float32)


def compact(ctx: FoldContext, sh, rows: np.ndarray, mask: np.ndarray, extra: np.ndarray | None) -> WorkoutData:
    """WorkoutData over `rows` only (renumbered 0..len(rows)-1), with optional extra sample inputs."""
    block = sample_block(rows, sh.start, sh.count)
    X = ctx.Xs[block.idx] if extra is None else np.hstack([ctx.Xs[block.idx], extra])
    n = sh.count[rows]
    return WorkoutData(torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(sh.samples.hr[block.idx]),
                       torch.from_numpy(sh.samples.w[block.idx]), np.r_[0, np.cumsum(n)[:-1]], n,
                       ctx.data.tokens[rows], torch.from_numpy(mask))


def predict_rows(model, X: np.ndarray, tokens: torch.Tensor, mask: np.ndarray, count: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Per-sample predictions; X holds every sample of each row, rows in order."""
    model.eval()
    offsets = np.r_[0, np.cumsum(count)]
    out = []
    with torch.no_grad():
        for s in range(0, len(count), chunk):
            e = min(s + chunk, len(count))
            z, _ = model.encode(tokens[s:e], torch.from_numpy(mask[s:e]))
            x = torch.from_numpy(np.ascontiguousarray(X[offsets[s]:offsets[e]]))
            out.append(model.predict(x, z.repeat_interleave(torch.from_numpy(count[s:e]), dim=0)).numpy())
    return np.concatenate(out)


# One fold ------------------------------------------------------------------------

NEW = ("NN_fixed", "NN_res", "MLP_feat")
CONVENTIONAL = ["static", "B", "GBM_tok", "GBM", "GBM_fs"]
MAIN = ["population_ridge", *CONVENTIONAL, "NN", *NEW]
CONTROL_MODELS = ["GBM", "NN", "NN_fixed", "NN_res", "MLP_feat"]


def load_trees(path: Path, cfg5, cfg4) -> dict:
    """Exp 005's cached trees; refuses a cache trained with other settings (no silent retraining)."""
    import joblib

    stored = joblib.load(path)
    key = {"boost": asdict(cfg4.boost), "truncate_prob": cfg5.truncate_prob, "truncate_max": cfg5.truncate_max,
           "few_shot_val_max_prior": cfg5.few_shot_val_max_prior}
    if stored["key"] != key:
        raise RuntimeError(f"{path} was trained with other settings; rerun Exp 005 first")
    return stored["trees"]


class NewModels:
    """Training and prediction of NN_fixed, NN_res and MLP_feat within one fold."""

    def __init__(self, sh, ctx: FoldContext, boosted: Boosted, cfg: Exp006Config, cfg3, cfg4, fold: int, cache: Path, costs: list):
        self.sh, self.ctx, self.boosted, self.cfg, self.cfg3 = sh, ctx, boosted, cfg, cfg3
        self.nets: dict[str, list] = {}
        s = sh.samples
        # The trees' training workouts, samples and fixed history augmentation, drawn in Exp 004's order.
        rng = np.random.default_rng(cfg4.seed + fold)
        train_rows = np.flatnonzero(ctx.train_row & (sh.workouts["n_prior_window"].to_numpy() >= 1))
        spw = cfg4.boost.samples_per_workout
        pick = sh.start[train_rows][:, None] + (rng.random((len(train_rows), spw)) * sh.count[train_rows][:, None]).astype(np.int64)
        pos = np.repeat(np.arange(len(train_rows)), spw)
        pick = pick.reshape(-1)
        keep = s.w[pick] > 0
        tree_block = SampleBlock(pick[keep], pos[keep])
        fixed = augmented_mask(sh.mask[train_rows], rng, cfg3.train.history_drop_prob, cfg3.train.history_truncate_prob)
        train_view = View(train_rows, fixed)
        val = ctx.ts_val
        val_rows = val.targets["row"].to_numpy()
        val_view = View(val_rows, sh.mask[val_rows])
        val_block = SampleBlock(np.flatnonzero(val.in_target), val.t_idx)

        def score(pred_hr):
            return ctx.athlete_mae(val, val.mae(pred_hr))

        # MLP_feat: GBM's matrix, samples, targets and weights.
        started = time.time()
        groups = VARIANTS["GBM"]
        tree_src = boosted.inputs(train_view, tree_block)
        Xtr = boosted.matrix(tree_block, groups, {g: tree_src for g in groups})
        y = (s.hr[tree_block.idx] - ctx.fit3.pred[tree_block.idx]).astype(np.float32)
        w = s.w[tree_block.idx].astype(np.float32)
        self.prep = FeaturePrep(Xtr, w)
        Xtr = self.prep(Xtr)
        del tree_src
        val_src = boosted.inputs(val_view, val_block)
        Xval = self.prep(boosted.matrix(val_block, groups, {g: val_src for g in groups}))
        y_mean = float(np.average(y, weights=w))
        y_std = float(np.sqrt(np.average((y - y_mean) ** 2, weights=w)))
        costs.append({"fold": fold, "model": "MLP_feat", "stage": "features", "seconds": time.time() - started, "samples": len(Xtr)})

        # NN inputs: every sample of the training and validation workouts, the five residual inputs standardized.
        started = time.time()
        all_train = sample_block(train_rows, sh.start, sh.count)
        res_train = residual_inputs(boosted.inputs(train_view, all_train)[1], all_train)
        ok = s.w[all_train.idx] > 0
        self.res_std = Standardizer.fit(res_train[ok], s.w[all_train.idx][ok])
        res_val = residual_inputs(val_src[1], val_block)  # val_block holds every sample of the validation targets
        rows = np.r_[train_rows, val_rows]
        mask = np.concatenate([fixed, val_view.mask])
        extra = np.concatenate([self.res_std(res_train), self.res_std(res_val)])
        data = {"NN_res": compact(ctx, sh, rows, mask, extra), "NN_fixed": compact(ctx, sh, rows, mask, None)}
        del res_train, extra
        costs.append({"fold": fold, "model": "NN_res", "stage": "features", "seconds": time.time() - started, "samples": int(len(all_train.idx))})
        train_c = np.arange(len(train_rows))
        val_c = np.arange(len(train_rows), len(rows))
        tcfg = replace(cfg3.train, history_drop_prob=0.0, history_truncate_prob=0.0)  # the fixed draw above is the augmentation

        path = cache / f"nets_fold{fold}.pt"
        stored = torch.load(path, weights_only=True) if path.exists() else {}
        self.curves = []
        for name in NEW:
            self.nets[name] = []
            for seed in cfg.nn_seeds:
                set_determinism(seed + fold, cfg3.train.threads)
                if name == "MLP_feat":
                    model = SampleModel(Xtr.shape[1], cfg3.train.hidden, cfg3.train.dropout, y_mean, y_std)
                else:
                    n_in = len(FEATURES) + (len(RESIDUAL) if name == "NN_res" else 0)
                    model = HistoryConditioned(n_in, len(TOKEN_FIELDS), tcfg, ctx.hr_mean, ctx.hr_std, True)
                key = f"{name}_{seed}"
                started = time.time()
                if key in stored:
                    model.load_state_dict(stored[key])
                    self.curves += stored[f"{key}_curve"]
                    stage = "loaded from cache"
                else:
                    if name == "MLP_feat":
                        model, curve = train_sample_model(model, Xtr, y, w, np.arange(len(Xtr)),
                                                          lambda m: score(val.pred_t + predict_samples(m, Xval)), cfg3.train, seed + fold)
                    else:
                        d = data[name]
                        model, curve = train_history_model(
                            model, d, train_c,
                            lambda m, d=d: score(predict_rows(m, d.X[d.start[val_c[0]]:].numpy(), d.tokens[val_c], d.mask[val_c].numpy(), d.count[val_c])),
                            tcfg, seed + fold)
                    rows_c = [{"fold": fold, "model": name, "seed": seed, **r} for r in curve.epochs]
                    self.curves += rows_c
                    stored[key], stored[f"{key}_curve"] = model.state_dict(), rows_c
                    stage = "train"
                costs.append({"fold": fold, "model": name, "stage": stage, "seconds": time.time() - started, "samples": None})
                self.nets[name].append(model)
        torch.save(stored, path)

    def predict(self, ts, block: SampleBlock, view: View, residual_view: View | None = None) -> dict:
        """Predictions keyed `name#seed_index`; `residual_view` swaps only the five residual inputs (and GBM's group)."""
        boosted, ctx = self.boosted, self.ctx
        wf, res = boosted.inputs(view, block)
        if residual_view is not None:
            res = boosted.inputs(residual_view, block)[1]
        count = np.bincount(block.pos, minlength=len(view.rows))
        tokens = ctx.data.tokens[view.rows]
        out = {}
        Xs = ctx.Xs[block.idx]
        X_res = np.hstack([Xs, self.res_std(residual_inputs(res, block))])
        for i, m in enumerate(self.nets["NN_res"]):
            out[f"NN_res#{i}"] = predict_rows(m, X_res, tokens, view.mask, count)
        for i, m in enumerate(self.nets["NN_fixed"]):
            out[f"NN_fixed#{i}"] = predict_rows(m, Xs, tokens, view.mask, count)
        groups = VARIANTS["GBM"]
        X = self.prep(boosted.matrix(block, groups, {g: (wf, res) for g in groups}))
        ridge3 = ctx.fit3.pred[block.idx]
        for i, m in enumerate(self.nets["MLP_feat"]):
            out[f"MLP_feat#{i}"] = ridge3 + predict_samples(m, X)
        return out


def run_fold(fold: int, sh, cohort: pd.DataFrame, cfg: Exp006Config, cfg3, cfg4, cfg5, elig, cfg1, ab_params: dict,
             exp004: pd.DataFrame, exp005: pd.DataFrame, exp003_dir: Path, tree_cache: Path, cache: Path) -> dict:
    t0 = time.time()
    s, workouts = sh.samples, sh.workouts
    n_rows = len(workouts)
    costs: list[dict] = []
    ctx = FoldContext(fold, workouts, s, cfg3, elig, cfg1, sh.raw_tokens, sh.mask, sh.start, sh.count)
    fm = SimpleNamespace(sh=sh, ctx=ctx, trees=load_trees(tree_cache / f"trees_fold{fold}.joblib", cfg5, cfg4), nets={},
                         params=dict(ab_params))
    state = torch.load(exp003_dir / f"models_fold{fold}.pt", weights_only=True)
    nn_model = HistoryConditioned(len(FEATURES), len(TOKEN_FIELDS), cfg3.train, ctx.hr_mean, ctx.hr_std, True)
    nn_model.load_state_dict(state["C"])
    fm.nets["NN"] = [nn_model]
    resid4 = s.hr - ctx.fit4.pred
    fm.matching = {"A": (*workout_profiles(sh.cells_a, resid4, s.w, s.row, n_rows, cfg4.grid_a.n_cells), cfg4.grid_a),
                   "B": (*workout_profiles(sh.cells_b, resid4, s.w, s.row, n_rows, cfg4.grid_b.n_cells), cfg4.grid_b)}
    fm.boosted = Boosted(sh, ctx, cfg4, ab_params["A"], ab_params["B"])
    new = NewModels(sh, ctx, fm.boosted, cfg, cfg3, cfg4, fold, cache, costs)

    k_all = cohort["k"].to_numpy()
    sets = {"v2": ctx.ts, "e5": target_set(ctx.eval_row, workouts.assign(eligible=k_all > 0), s, ctx.fit4, elig.window_days)}
    out = {}
    for name, ts in sets.items():
        started = time.time()
        ev = Evaluator(fm, ts)
        rows, targets = ev.rows, ts.targets
        own = ev.own()
        preds = {**ev.predict(own, ["static", "B", "GBM_tok", "GBM", "GBM_fs", "NN"], ts.windows), **new.predict(ts, ev.block, own)}
        preds["population_ridge"] = ts.pred_t
        result = targets[["userId", "id", "link_group"]].copy()
        result["fold"] = fold
        if name == "e5":
            result = result.join(cohort.iloc[rows][["k", "bin"]].set_index(targets.index))
        result = result.assign(**ev.score(preds))

        # Controls: no history; another athlete's history (Exp 004's donors on v2, Exp 005's matched donors on e5);
        # only the five residual inputs (and GBM's residual group) from that athlete.
        users = targets["userId"].to_numpy()
        if name == "v2":
            donor = wrong_athlete_donors(users, np.random.default_rng(cfg4.seed + 100 + fold))
        else:
            donor = matched_donors(users, np.minimum(k_all[rows], cfg5.cohort.genuine_max_prior + 1), np.random.default_rng(cfg5.seed + 100 + fold))
        empty = View(rows, np.zeros_like(own.mask))
        dview = View(rows[donor], sh.mask[rows[donor]])
        for suffix, view, residual_view in (("_null", empty, None), ("_wrong", dview, None), ("_swap_res", own, dview)):
            p = new.predict(ts, ev.block, view, residual_view)
            if residual_view is None:
                p.update(ev.predict(view, ["GBM", "NN"]))
            else:  # NN has no residual inputs: unchanged
                src, swapped = fm.boosted.inputs(own, ev.block), fm.boosted.inputs(dview, ev.block)
                model, n_iter, groups = fm.trees["GBM"]
                X = fm.boosted.matrix(ev.block, groups, {g: swapped if g == "residual" else src for g in groups})
                p["GBM"] = ev.ridge3_t + predict_at(model, X, n_iter)
                p["NN#0"] = preds["NN#0"]
            result = result.assign(**ev.score(p, suffix))

        # Samples below or above the athlete's usual speed range (Exp 004's definition).
        p4a, q4a, _ = fm.matching["A"]
        S, _ = aggregate(p4a, q4a, sh.index[rows], own.mask.astype(float))
        usual = usual_speed_range(S, cfg4.a_speed_edges)
        cell = ev.cells["A"]
        side = np.where(usual[ts.t_idx, 0] < 0, 0, np.where(cell < usual[ts.t_idx, 0], -1, np.where(cell > usual[ts.t_idx, 1], 1, 0)))
        n_t = len(targets)
        for label, sel in (("below_usual", side == -1), ("above_usual", side == 1)):
            den = np.bincount(ts.t_idx[sel], weights=ts.w_t[sel], minlength=n_t)
            for m in ("GBM", "GBM_fs", "NN", *NEW):
                seeded = [preds[k] for k in preds if k.startswith(m + "#")]
                p = preds[m] if m in preds else np.mean(seeded, axis=0)
                num = np.bincount(ts.t_idx[sel], weights=(ts.w_t * np.abs(ts.hr_t - p))[sel], minlength=n_t)
                with np.errstate(invalid="ignore", divide="ignore"):
                    result[f"{m}__{label}"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        costs.append({"fold": fold, "model": "all", "stage": f"predict ({name})", "seconds": time.time() - started, "samples": len(ts.hr_t)})
        out[name] = result

    # Reproduction: Exp 004's trees and NN on v2, Exp 005's trees on e5.
    ref4 = out["v2"][["userId", "id"]].merge(exp004, on=["userId", "id"], how="left")
    ref5 = out["e5"][["userId", "id"]].merge(exp005, on=["userId", "id"], how="left")
    repro = {**{f"max_abs_diff_exp004_{m}": float(np.nanmax(np.abs(out["v2"][m].to_numpy() - ref4[m].to_numpy()))) for m in ("GBM_tok", "GBM", "NN")},
             **{f"max_abs_diff_exp005_{m}": float(np.nanmax(np.abs(out["e5"][m].to_numpy() - ref5[m].to_numpy()))) for m in ("GBM", "GBM_fs", "NN")}}
    info = {"fold": fold, "val_fold": ctx.val_fold, "v2_targets": len(out["v2"]), "e5_targets": len(out["e5"]),
            "mlp_feat_inputs": int(new.prep.mean.shape[0] + len(new.prep.missing)), **repro,
            **{f"{m}_epochs_mean": float(np.mean([sum(1 for c in new.curves if c["model"] == m and c["seed"] == sd) for sd in cfg.nn_seeds]))
               for m in NEW},
            "seconds": round(time.time() - t0, 1)}
    log.info("fold %s v2: %s", fold, {m: round(float(out["v2"][m].mean()), 3) for m in MAIN})
    log.info("fold %s repro: %s", fold, repro)
    n_params = {m: sum(v.numel() for v in nets[0].state_dict().values() if v.dtype.is_floating_point)
                for m, nets in {**new.nets, "NN": [nn_model]}.items()}
    return dict(v2=out["v2"], e5=out["e5"], costs=costs, info=info, curves=new.curves, n_params=n_params)


# Analysis ------------------------------------------------------------------------

MODEL_LABELS = {
    "population_ridge": "Population ridge (no history)", "static": "Static offset (Exp 001)", "B": "B: kernel matching (Exp 004)",
    "GBM_tok": "GBM, NN-matched tokens (Exp 004)", "GBM": "GBM, tokens + matching inputs (Exp 004)", "GBM_fs": "GBM trained for few shots (Exp 005)",
    "NN": "NN (Exp 003, loaded)", "NN_fixed": "NN retrained, trees' augmentation (3 seeds)",
    "NN_res": "NN_fixed + the 5 matching inputs (3 seeds)", "MLP_feat": "MLP on GBM's exact features (3 seeds)",
    "NN_fixed_ens": "NN_fixed, 3-seed ensemble", "NN_res_ens": "NN_res, 3-seed ensemble", "MLP_feat_ens": "MLP_feat, 3-seed ensemble",
}
COMPARISONS = [  # (label, model, base, role)
    ("H1: information helps the network", "NN_res", "NN_fixed", "primary"),
    ("H2: network with the information against the trees", "NN_res", "GBM", "primary"),
    ("Learner with identical inputs and samples", "MLP_feat", "GBM", "secondary"),
    ("Training regime (trees' fixed augmentation) against Exp 003", "NN_fixed", "NN", "secondary"),
    ("Exp 004's gap, reproduced", "NN", "GBM", "reference"),
    ("NN_res seed ensemble against the trees", "NN_res_ens", "GBM", "secondary"),
    ("MLP_feat seed ensemble against the trees", "MLP_feat_ens", "GBM", "secondary"),
]


def per_athlete(sub: pd.DataFrame, models: list) -> pd.DataFrame:
    return sub.groupby(["userId", "link_group"])[models].mean().reset_index()


def paired(sub: pd.DataFrame, model: str, base: str, cfg: Exp006Config) -> dict:
    t = cluster_bootstrap(per_athlete(sub, [model, base]), [model, base], cfg.bootstrap_reps, cfg.seed, base=base).set_index("model")
    return {"model_mae": t.loc[model, "athlete_mean_mae"], "base_mae": t.loc[base, "athlete_mean_mae"],
            "difference": t.loc[model, f"diff_vs_{base}"], "ci_low": t.loc[model, "diff_ci_low"], "ci_high": t.loc[model, "diff_ci_high"],
            "share_athletes_better": float((lambda p: (p[model] < p[base]).mean())(per_athlete(sub, [model, base])))}


def verdict(h: pd.DataFrame) -> dict:
    h1 = h.set_index("comparison").loc["H1: information helps the network"]
    h2 = h.set_index("comparison").loc["H2: network with the information against the trees"]
    h1_ok = bool(h1["ci_high"] < 0)
    if h2["ci_high"] < 0:
        gap = "beats the trees"
    elif h2["ci_low"] > 0:
        gap = "still behind the trees"
    else:
        gap = "indistinguishable from the trees"
    return {"H1_supported": h1_ok, "H2_gap": gap, "H2_supported": h1_ok and gap != "still behind the trees"}


def analyse(v2: pd.DataFrame, e5: pd.DataFrame, outs: list, cfg: Exp006Config) -> dict:
    a = {}
    models = [m for m in MAIN + ["NN_fixed_ens", "NN_res_ens", "MLP_feat_ens"] if m in v2]
    boot = cluster_bootstrap(per_athlete(v2, models), models, cfg.bootstrap_reps, cfg.seed, base="GBM")
    boot["label"] = boot["model"].map(MODEL_LABELS)
    boot["targets"], boot["athletes"] = len(v2), v2["userId"].nunique()
    a["main"] = boot
    a["hypotheses"] = pd.DataFrame([{"comparison": c, "model": m, "base": b, "role": r, **paired(v2, m, b, cfg)} for c, m, b, r in COMPARISONS])

    seeds = []
    for m in NEW:
        for i in range(len(cfg.nn_seeds)):
            col = f"{m}_s{i}"
            seeds.append({"model": m, "seed": cfg.nn_seeds[i], **paired(v2, col, "GBM", cfg)})
    a["seeds"] = pd.DataFrame(seeds)
    a["folds"] = pd.DataFrame([{"fold": f, **{f"{m}_minus_{b}": float(per_athlete(sub, [m, b])[m].mean() - per_athlete(sub, [m, b])[b].mean())
                                               for _, m, b, _ in COMPARISONS[:5]}}
                               for f, sub in v2.groupby("fold")])

    rows = []
    for label, cols in (("own history", ""), ("no history", "_null"), ("another athlete's history", "_wrong"),
                        ("own history, matching inputs from another athlete", "_swap_res")):
        for cohort_name, frame in (("v2", v2), ("e5 1-3", e5[e5["k"].between(1, 3)])):
            ms = [m + cols for m in CONTROL_MODELS]
            per = per_athlete(frame, ms + ["population_ridge"])
            for m, base in zip(ms, CONTROL_MODELS):
                rows.append({"cohort": cohort_name, "history": label, "model": base, "athlete_mean_mae": float(per[m].mean()),
                             "minus_population_ridge": float(per[m].mean() - per["population_ridge"].mean())})
    a["controls"] = pd.DataFrame(rows)

    # Early-history cohort: each bin against its strongest conventional model and against GBM.
    e_models = [m for m in MAIN if m in e5]
    rows = []
    for label, sub in [(b[0], e5[e5["bin"].eq(b[0])]) for b in BINS] + [("1-3", e5[e5["k"].between(1, 3)]), ("all", e5)]:
        per = per_athlete(sub, e_models)
        best = min(CONVENTIONAL, key=lambda m: per[m].mean())
        for m in e_models:
            vs_best = paired(sub, m, best, cfg) if m != best else {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0}
            rows.append({"bin": label, "model": m, "targets": len(sub), "athletes": len(per), "athlete_mean_mae": float(per[m].mean()),
                         "best_conventional": best, "diff_vs_best_conv": vs_best["difference"],
                         "ci_low": vs_best["ci_low"], "ci_high": vs_best["ci_high"]})
    a["early"] = pd.DataFrame(rows)

    rows = []
    for cohort_name, frame in (("v2", v2), ("e5 1-3", e5[e5["k"].between(1, 3)])):
        for label in ("below_usual", "above_usual"):
            sub = frame[frame[f"GBM__{label}"].notna()]
            only = sub[["userId", "link_group"]].assign(**{m: sub[f"{m}__{label}"] for m in ("GBM", "NN", *NEW)})
            for m in ("NN", *NEW):
                r = paired(only, m, "GBM", cfg)
                rows.append({"cohort": cohort_name, "stratum": label, "model": m, "targets": len(sub), **r})
    a["strata"] = pd.DataFrame(rows)

    a["fold_info"] = pd.DataFrame([o["info"] for o in outs])
    costs = pd.DataFrame([c for o in outs for c in o["costs"]])
    a["costs"] = costs.groupby(["model", "stage"], as_index=False)["seconds"].sum()
    a["complexity"] = pd.DataFrame([{"model": m, "parameters": n} for m, n in outs[0]["n_params"].items()])
    a["training_curves"] = pd.DataFrame([c for o in outs for c in o["curves"]])
    a["verdict"] = pd.DataFrame([verdict(a["hypotheses"])])
    return a


# Run -----------------------------------------------------------------------------

def run(processed: Path, sequence_dir: Path, report_dir: Path, data_dir: Path, exp_dir: Path, cfg: Exp006Config,
        folds: list[int] | None = None) -> dict:
    started = time.time()
    cfg1, elig = Exp001Config(), EligibilityConfig()
    cfg3 = load_exp003_config(Path(cfg.exp003_config))
    cfg4 = load_exp004_config(Path(cfg.exp004_config))
    cfg5 = load_exp005_config(Path(cfg.exp005_config))
    tables, figures, cache = report_dir / "tables", report_dir / "figures", data_dir / "cache"
    for d in (tables, figures, cache):
        d.mkdir(parents=True, exist_ok=True)

    sh = build_shared(processed, sequence_dir, cfg4, cfg3, elig, cfg1)
    cohort = build_cohort(sh, cfg5, elig)
    exp004 = pd.read_parquet(exp_dir / "exp004" / "target_metrics.parquet", columns=["userId", "id", "GBM_tok", "GBM", "NN"])
    exp005 = pd.read_parquet(exp_dir / "exp005" / "target_metrics.parquet", columns=["userId", "id", "GBM", "GBM_fs", "NN"])
    fold_info4 = pd.read_csv(Path("reports/experiments/exp004/tables/fold_info.csv"))
    outs = []
    for fold in folds if folds else range(SplitConfig().cv_folds):
        outs.append(run_fold(fold, sh, cohort, cfg, cfg3, cfg4, cfg5, elig, cfg1, read_exp004_settings(fold_info4, fold),
                             exp004, exp005, exp_dir / "exp003", exp_dir / "exp005" / "cache", cache))
    if folds:  # debug run: no report
        for o in outs:
            log.info("info %s", o["info"])
            log.info("costs\n%s", pd.DataFrame(o["costs"]).to_string())
        return {}

    v2 = pd.concat([o["v2"] for o in outs], ignore_index=True)
    e5 = pd.concat([o["e5"] for o in outs], ignore_index=True)
    v2.to_parquet(data_dir / "target_metrics_v2.parquet", index=False)
    e5.to_parquet(data_dir / "target_metrics_e5.parquet", index=False)
    analysis = analyse(v2, e5, outs, cfg)
    for name, frame in analysis.items():
        frame.to_csv(tables / f"{name}.csv", index=False)

    import sklearn

    manifest = {
        "experiment": "006", "filter_version": FILTER_VERSION, "cohort_version": cfg5.cohort.version, "git_commit": _git_commit(),
        "config": asdict(cfg), "torch": torch.__version__, "sklearn": sklearn.__version__, "python": platform.python_version(),
        "v2_targets": len(v2), "e5_targets": len(e5), "seconds": round(time.time() - started, 1),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    render_all(analysis, manifest, report_dir)
    return manifest


# Figures and report --------------------------------------------------------------

def figures_out(a: dict, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..report import BLUE, INK, MUTED, ORANGE, _save, _style

    _style()
    colors = {"GBM_tok": MUTED, "GBM": "#7a5af5", "GBM_fs": "#1baf7a", "NN": ORANGE, "NN_fixed": "#c2410c",
              "NN_res": "#e11d74", "MLP_feat": BLUE, "static": "#9a9a9a"}

    h = a["hypotheses"]
    h = h[~h["model"].str.endswith("_ens")]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    y = np.arange(len(h))[::-1]
    ax.errorbar(h["difference"], y, xerr=[h["difference"] - h["ci_low"], h["ci_high"] - h["difference"]], fmt="o",
                color=INK, capsize=3, linewidth=1.5)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(y, [f"{m} − {b}" for m, b in zip(h["model"], h["base"])])
    ax.set_xlabel("Paired difference in athlete-mean HR MAE (bpm); below 0: first model better")
    ax.set_title("Frozen v2 targets: does the network need the trees' matching inputs?")
    _save(fig, fig_dir / "comparisons.png")

    e = a["early"]
    order = [b[0] for b in BINS]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for model in ("static", "GBM", "GBM_fs", "NN", "NN_fixed", "NN_res", "MLP_feat"):
        m = e[e["model"].eq(model)].set_index("bin").reindex(order)
        ax.plot(x, m["athlete_mean_mae"], marker="o", color=colors[model], linewidth=2, label=MODEL_LABELS[model])
    ax.set_xticks(x, order)
    ax.set_xlabel("Prior recorded comparable runs (Exp 005 cohort; >10: sampled long histories)")
    ax.set_ylabel("HR MAE (bpm), athlete mean")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.set_title("Early-history cohort: accuracy by amount of history")
    _save(fig, fig_dir / "early_history.png")


GAP_SENTENCE = {"beats the trees": "**beats the trees**", "still behind the trees": "is **still behind the trees**",
                "indistinguishable from the trees": "is **indistinguishable from the trees**"}


def _ci(r, d="difference", lo="ci_low", hi="ci_high") -> str:
    return f"{r[d]:+.3f} [{r[lo]:+.3f}, {r[hi]:+.3f}]"


def _table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in frame.itertuples(index=False):  # itertuples keeps each column's own type
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def render(a: dict, manifest: dict) -> str:
    h = a["hypotheses"].set_index("comparison")
    v = a["verdict"].iloc[0]
    main = a["main"]
    fi = a["fold_info"]
    h1, h2 = h.loc["H1: information helps the network"], h.loc["H2: network with the information against the trees"]
    mlp = h.loc["Learner with identical inputs and samples"]
    reg = h.loc["Training regime (trees' fixed augmentation) against Exp 003"]
    ref = h.loc["Exp 004's gap, reproduced"]
    early = a["early"]
    e13 = early[early["bin"].eq("1-3")].set_index("model")
    best13 = e13["best_conventional"].iloc[0]
    repro_cols = [c for c in fi.columns if c.startswith("max_abs_diff")]
    repro_max = float(fi[repro_cols].abs().max().max())
    out = [f"""# Experiment 006: is the trees' advantage information or architecture?

Training-split cross-validation only; the held-out test set was not read. Frozen filters
{manifest['filter_version']}, base commit `{manifest['git_commit']}` plus the uncommitted Exp 006 code.
The target is heart rate. Better HR prediction is not evidence of VO2 max estimation, and
nothing here measures fitness.

## Question

Exp 004's best trees (GBM) beat Exp 003's network by about 0.1 bpm, and Exp 005's few-shot
networks never caught them. The trees see five per-sample inputs the network does not: the
time-decayed personal offset and the speed-matched estimates (with support) of Models A and
B. Is the gap that information, or the learner?

- **NN_fixed**: Exp 003's network retrained on the trees' training workouts with the trees'
  own fixed history augmentation (3 seeds).
- **NN_res**: NN_fixed plus the five inputs, standardized on the training folds (3 seeds).
- **MLP_feat**: a plain MLP on the trees' exact feature matrix, samples and weights (3 seeds).
- Trees and NN are loaded, not retrained. Largest per-target difference from the Exp 004
  and Exp 005 results they come from: {repro_max:.1e} bpm.

Pre-registered in `configs/exp006.json` before any result: H1 holds if NN_res − NN_fixed
lies below 0; H2 (the gap is information) holds if H1 holds and NN_res − GBM includes or
lies below 0.

## Result

**H1 {'supported' if v['H1_supported'] else 'not supported'}; H2 {'supported' if v['H2_supported'] else 'not supported'}.**
With the matching inputs, the network {GAP_SENTENCE[v['H2_gap']]}.
Frozen v2 targets: {int(main['targets'].iloc[0]):,} runs, {int(main['athletes'].iloc[0])} athletes. Differences are paired, athlete-mean bpm
with 95% link-group bootstrap intervals; below 0 favours the first model.

| Comparison | Difference [95% CI] | Athletes better |
| --- | --- | --- |
"""]
    for c, r in h.iterrows():
        out.append(f"| {c} ({r['model']} − {r['base']}) | {_ci(r)} | {r['share_athletes_better']:.0%} |\n")
    out.append("\n![Comparisons](figures/comparisons.png)\n\n| Model | Athlete-mean MAE [95% CI] | minus GBM [95% CI] |\n| --- | --- | --- |\n")
    for _, r in main.iterrows():
        out.append(f"| {r['label'] if isinstance(r['label'], str) else r['model']} | {r['athlete_mean_mae']:.3f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | "
                   f"{_ci(r, 'diff_vs_GBM', 'diff_ci_low', 'diff_ci_high')} |\n")

    out.append(f"""
## What this shows (training-split CV)

- **The information.** Adding the five inputs changes the network by {_ci(h1)} bpm
  (NN_res − NN_fixed).
- **Against the trees.** NN_res − GBM is {_ci(h2)} bpm. Exp 004's gap, reproduced here, is
  {_ci(ref)} (NN − GBM).
- **The learner, with identical inputs and samples.** MLP_feat − GBM is {_ci(mlp)} bpm.
- **The training regime alone.** NN_fixed − NN (Exp 003) is {_ci(reg)} bpm.
""")
    seeds = a["seeds"]
    out.append("\n### Seeds (each against GBM)\n\n| Model | Seed | Difference [95% CI] |\n| --- | --- | --- |\n")
    for _, r in seeds.iterrows():
        out.append(f"| {r['model']} | {r['seed']} | {_ci(r)} |\n")
    out.append("\n### Per fold (athlete-mean differences)\n\n" + _table(a["folds"]) + "\n")

    out.append(f"""
## Early-history cohort (Exp 005, e5-v1)

Athlete-mean MAE (bpm) by number of prior recorded comparable runs. Strongest conventional
model on 1-3 prior runs: {best13}.

| Bin | """ + " | ".join(["static", "GBM", "GBM_fs", "NN", "NN_fixed", "NN_res", "MLP_feat"]) + " |\n|" + " --- |" * 8 + "\n")
    for b in [x[0] for x in BINS] + ["1-3"]:
        sub = early[early["bin"].eq(b)].set_index("model")
        out.append(f"| {b} | " + " | ".join(f"{sub.loc[m, 'athlete_mean_mae']:.2f}" for m in ("static", "GBM", "GBM_fs", "NN", "NN_fixed", "NN_res", "MLP_feat")) + " |\n")
    out.append(f"\nOn 1-3 prior runs: NN_res − {best13} {_ci(e13.loc['NN_res'], 'diff_vs_best_conv')}, "
               f"MLP_feat − {best13} {_ci(e13.loc['MLP_feat'], 'diff_vs_best_conv')}, "
               f"NN_fixed − {best13} {_ci(e13.loc['NN_fixed'], 'diff_vs_best_conv')}.\n\n![Early history](figures/early_history.png)\n")

    ctl = a["controls"]
    out.append("\n## Controls (athlete-mean MAE; population ridge for reference)\n\n| Cohort | History | " +
               " | ".join(CONTROL_MODELS) + " |\n|" + " --- |" * (2 + len(CONTROL_MODELS)) + "\n")
    for (cohort, hist), sub in ctl.groupby(["cohort", "history"], sort=False):
        sub = sub.set_index("model")
        out.append(f"| {cohort} | {hist} | " + " | ".join(f"{sub.loc[m, 'athlete_mean_mae']:.2f}" for m in CONTROL_MODELS) + " |\n")
    st = a["strata"]
    out.append("\n## Outside the athlete's usual speed range (minus GBM, on those samples)\n\n| Cohort | Stratum | Model | Difference [95% CI] |\n| --- | --- | --- | --- |\n")
    for _, r in st.iterrows():
        out.append(f"| {r['cohort']} | {r['stratum']} | {r['model']} | {_ci(r)} |\n")

    costs = a["costs"]
    out.append("\n## Cost and size\n\nSeconds summed over folds. Networks a run loads from its cache show 0 s; in the reported run "
               "fold 0's networks came from a fold-0 debug run of the same code, so their training time is not in this table.\n\n" +
               _table(costs) + "\n\n" + _table(a["complexity"]) + "\n\n" +
               "Mean training epochs per seed: " + ", ".join(f"{m} {fi[f'{m}_epochs_mean'].mean():.1f}" for m in NEW) + ".\n")
    out.append(f"""
## Limitations

- One architecture per question, no architecture search; three seeds per new network.
- NN_fixed and NN_res use one fixed history augmentation draw (the trees'), not Exp 003's
  fresh draw every epoch, so they are compared with each other first and with Exp 003's
  network only as a secondary check.
- The five inputs come from Exp 004's matching models, tuned on validation folds; they are
  causal (earlier workouts only) but they are themselves fitted models.
- No test-set evaluation. Nothing here measures fitness or VO2 max.

Run: `python -m fitrec.hr.exp006 --config configs/exp006.json` ({manifest['seconds'] / 60:.0f} min). Rebuild this report
from saved tables with `--render-only`.
""")
    return "".join(out)


TABLES = ("main", "hypotheses", "seeds", "folds", "controls", "early", "strata", "fold_info", "costs", "complexity",
          "training_curves", "verdict")


def render_all(a: dict, manifest: dict, report_dir: Path) -> None:
    figures_out(a, report_dir / "figures")
    (report_dir / "summary.md").write_text(render(a, manifest))


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 006: information or architecture (training split only)")
    parser.add_argument("--config", type=Path, default=Path("configs/exp006.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp006"))
    parser.add_argument("--folds", type=int, nargs="*", help="debug: run only these folds (no report)")
    parser.add_argument("--render-only", action="store_true", help="rebuild summary.md and figures from saved tables")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config if args.config.exists() else None)
    data_dir = args.data_dir / "experiments" / "exp006"
    if args.render_only:
        a = {n: pd.read_csv(args.report_dir / "tables" / f"{n}.csv") for n in TABLES}
        render_all(a, json.loads((data_dir / "manifest.json").read_text()), args.report_dir)
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    run(args.data_dir / "processed", args.data_dir / "interim" / "hr_sequences", args.report_dir, data_dir,
        args.data_dir / "experiments", cfg, args.folds)


if __name__ == "__main__":
    main()
