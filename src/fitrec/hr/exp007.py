"""Experiment 007: choose the one model that goes to the held-out test set.

Training split only; the held-out test set is never read (Exp 001's guarded loader).
Folds, targets and metric are those of Experiments 004-006.

Candidates, fixed in `configs/exp007.json` before any result:

- GBM: Exp 004's trees on Exp 004's features, over a leaves x min_samples_leaf grid.
- MLP_feat: Exp 006's MLP on GBM's exact features, over a hidden-width x training-length grid.
- NN_res: Exp 006's history network with the five matching inputs, over the same grid.

Every network is trained with three seeds and is a candidate both as a single seed and
as a three-seed ensemble. Within split f the iteration or epoch count is early-stopped on
the validation fold v = (f + 1) mod 5. The choice uses only the validation scores
(`select`); outer-fold results are reported for every candidate and play no part in it.

Run with `python -m fitrec.hr.exp007 --config configs/exp007.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import FILTER_VERSION, EligibilityConfig, SplitConfig
from .boosting import VARIANTS, SampleBlock, fit_boosting, predict_at
from .exp003 import FoldContext
from .exp003 import load_config as load_exp003_config
from .exp004 import Boosted, View, augmented_mask
from .exp004 import load_config as load_exp004_config
from .exp005 import BINS, build_cohort, build_shared, read_exp004_settings
from .exp005 import load_config as load_exp005_config
from .exp006 import RESIDUAL, FeaturePrep, compact, load_trees, per_athlete, predict_rows, residual_inputs, sample_block
from .experiment import Exp001Config, _git_commit, cluster_bootstrap, target_set
from .features import FEATURES
from .history import TOKEN_FIELDS
from .matching import aggregate, usual_speed_range, workout_profiles
from .nets import HistoryConditioned, SampleModel, Standardizer, predict_samples, set_determinism, train_history_model, train_sample_model

log = logging.getLogger("fitrec.exp007")

FAMILIES = ("GBM", "MLP_feat", "NN_res")  # simplest first (selection rule, step 2)
REFERENCE = "GBM_exp004"  # Exp 004's GBM, loaded from Exp 005's cache


@dataclass(frozen=True)
class Exp007Config:
    seed: int = 7
    bootstrap_reps: int = 2000
    nn_seeds: tuple = (61, 62, 63)
    margin_bpm: float = 0.02
    gbm_leaves: tuple = (15, 31, 63)
    gbm_min_samples_leaf: tuple = (400, 100)
    hidden: tuple = (64, 256)
    mlp_lengths: tuple = (("short", (3, 30)), ("long", (6, 60)))  # (patience, epoch cap)
    nn_res_lengths: tuple = (("short", (4, 40)), ("long", (8, 80)))
    exp003_config: str = "configs/exp003.json"
    exp004_config: str = "configs/exp004.json"
    exp005_config: str = "configs/exp005.json"


def _frozen(v):
    if isinstance(v, dict):
        return tuple((k, _frozen(x)) for k, x in v.items())
    if isinstance(v, list):
        return tuple(_frozen(x) for x in v)
    return v


def load_config(path: Path | None) -> Exp007Config:
    cfg = Exp007Config()
    if path is None:
        return cfg
    raw = json.loads(Path(path).read_text())
    top = {k: _frozen(v) for k, v in raw.get("experiment", {}).items()}
    unknown = set(top) - {f.name for f in fields(Exp007Config)}
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    return replace(cfg, **top)


# Candidates and the selection rule ----------------------------------------------

@dataclass(frozen=True)
class Candidate:
    family: str
    size: int        # GBM: max leaves; networks: hidden width
    setting: str     # GBM: "m<min_samples_leaf>"; networks: training length
    ensemble: bool = False

    @property
    def name(self) -> str:
        return f"{self.family}_{'l' if self.family == 'GBM' else 'h'}{self.size}_{self.setting}{'_ens' if self.ensemble else ''}"

    @property
    def recipe(self) -> str:
        """The trained recipe (single seed and ensemble share it)."""
        return replace(self, ensemble=False).name


def candidates(cfg: Exp007Config) -> list[Candidate]:
    out = [Candidate("GBM", leaves, f"m{m}") for leaves in cfg.gbm_leaves for m in cfg.gbm_min_samples_leaf]
    for family, lengths in (("MLP_feat", cfg.mlp_lengths), ("NN_res", cfg.nn_res_lengths)):
        for ens in (False, True):
            out += [Candidate(family, h, length, ens) for h in cfg.hidden for length, _ in lengths]
    return out


def complexity(c: Candidate, cfg: Exp007Config) -> tuple:
    """Simplicity order of the pre-registered tie-break; smaller is simpler."""
    if c.family == "GBM":
        last = -int(c.setting[1:])  # more regularized (larger min_samples_leaf) first
    else:
        last = [name for name, _ in (cfg.mlp_lengths if c.family == "MLP_feat" else cfg.nn_res_lengths)].index(c.setting)
    return (c.ensemble, FAMILIES.index(c.family), c.size, last)


def select(scores: dict[str, float], cands: list[Candidate], cfg: Exp007Config) -> dict:
    """Lowest score, then the simplest candidate within `margin_bpm` of it."""
    best = min(scores[c.name] for c in cands)
    eligible = [c for c in cands if scores[c.name] <= best + cfg.margin_bpm]
    chosen = min(eligible, key=lambda c: complexity(c, cfg))
    lowest = min(cands, key=lambda c: (scores[c.name], complexity(c, cfg)))
    return {"chosen": chosen.name, "lowest": lowest.name, "best_score": best, "chosen_score": scores[chosen.name],
            "eligible": [c.name for c in eligible]}


def athlete_score(frame: pd.DataFrame, col: str) -> float:
    return float(frame.groupby("userId")[col].mean().mean())


# One fold ------------------------------------------------------------------------

class Grid:
    """Every candidate recipe trained within one split, and their per-sample predictions."""

    def __init__(self, sh, ctx: FoldContext, boosted: Boosted, cfg: Exp007Config, cfg3, cfg4, fold: int,
                 cache: Path, exp006_cache: Path, costs: list):
        self.sh, self.ctx, self.boosted, self.cfg, self.cfg3 = sh, ctx, boosted, cfg, cfg3
        self.trees, self.nets, self.stops = {}, {}, []
        s = sh.samples
        # The trees' training workouts, samples and fixed history augmentation, drawn in Exp 004's order (as Exp 006).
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
        val = self.val = ctx.ts_val
        val_rows = val.targets["row"].to_numpy()
        val_view = View(val_rows, sh.mask[val_rows])
        self.val_block = val_block = SampleBlock(np.flatnonzero(val.in_target), val.t_idx)

        def score(pred_hr):
            return ctx.athlete_mae(val, val.mae(pred_hr))

        started = time.time()
        groups = self.groups = VARIANTS["GBM"]
        tree_src = boosted.inputs(train_view, tree_block)
        Xtr = boosted.matrix(tree_block, groups, {g: tree_src for g in groups})
        y = (s.hr[tree_block.idx] - ctx.fit3.pred[tree_block.idx]).astype(np.float32)
        w = s.w[tree_block.idx].astype(np.float32)
        del tree_src
        self.val_src = val_src = boosted.inputs(val_view, val_block)
        Xval_raw = boosted.matrix(val_block, groups, {g: val_src for g in groups})
        ridge_val = ctx.fit3.pred[val_block.idx]
        costs.append({"fold": fold, "model": "GBM", "stage": "features", "seconds": time.time() - started, "samples": len(Xtr)})

        # GBM grid: one fit per (leaves, min_samples_leaf), trees early-stopped on the validation fold (Exp 004's routine).
        import joblib

        path = cache / f"trees_fold{fold}.joblib"
        key = {"boost": asdict(cfg4.boost), "leaves": list(cfg.gbm_leaves), "min_samples_leaf": list(cfg.gbm_min_samples_leaf)}
        stored = joblib.load(path) if path.exists() else {}
        if stored.get("key") != key:
            stored = {"key": key, "trees": {}}
        for leaves in cfg.gbm_leaves:
            for m in cfg.gbm_min_samples_leaf:
                name = Candidate("GBM", leaves, f"m{m}").recipe
                started = time.time()
                if name not in stored["trees"]:
                    bcfg = replace(cfg4.boost, max_leaf_nodes=(leaves,), min_samples_leaf=m)
                    model, n_iter, _ = fit_boosting(Xtr, y.astype(np.float64), w.astype(np.float64), Xval_raw,
                                                    lambda r: score(ridge_val + r), bcfg, cfg4.seed + fold)
                    stored["trees"][name] = (model, n_iter)
                    joblib.dump(stored, path)
                    stage = "train+tune"
                else:
                    stage = "loaded from cache"
                self.trees[name] = stored["trees"][name]
                self.stops.append({"fold": fold, "recipe": name, "seed": None, "stop": self.trees[name][1],
                                   "cap": cfg4.boost.max_iter})
                costs.append({"fold": fold, "model": name, "stage": stage, "seconds": time.time() - started, "samples": None})

        # MLP_feat inputs (Exp 006).
        self.prep = FeaturePrep(Xtr, w)
        Xtr = self.prep(Xtr)
        self.Xval = Xval = self.prep(Xval_raw)
        y_mean = float(np.average(y, weights=w))
        y_std = float(np.sqrt(np.average((y - y_mean) ** 2, weights=w)))

        # NN_res inputs (Exp 006).
        started = time.time()
        all_train = sample_block(train_rows, sh.start, sh.count)
        res_train = residual_inputs(boosted.inputs(train_view, all_train)[1], all_train)
        ok = s.w[all_train.idx] > 0
        self.res_std = Standardizer.fit(res_train[ok], s.w[all_train.idx][ok])
        res_val = residual_inputs(val_src[1], val_block)
        rows = np.r_[train_rows, val_rows]
        mask = np.concatenate([fixed, val_view.mask])
        data = compact(ctx, sh, rows, mask, np.concatenate([self.res_std(res_train), self.res_std(res_val)]))
        del res_train
        costs.append({"fold": fold, "model": "NN_res", "stage": "features", "seconds": time.time() - started, "samples": int(len(all_train.idx))})
        train_c = np.arange(len(train_rows))
        val_c = np.arange(len(train_rows), len(rows))
        base_hist = replace(cfg3.train, history_drop_prob=0.0, history_truncate_prob=0.0)  # the fixed draw is the augmentation

        path = cache / f"nets_fold{fold}.pt"
        stored = torch.load(path, weights_only=True) if path.exists() else {}
        old = torch.load(exp006_cache / f"nets_fold{fold}.pt", weights_only=True) if (exp006_cache / f"nets_fold{fold}.pt").exists() else {}
        self.curves = []
        default = {"MLP_feat": (cfg3.train.hidden, (cfg3.train.patience, cfg3.train.max_epochs)),
                   "NN_res": (cfg3.train.hidden, (cfg3.train.workout_patience, cfg3.train.workout_epochs))}
        for family, lengths in (("MLP_feat", cfg.mlp_lengths), ("NN_res", cfg.nn_res_lengths)):
            for hidden in cfg.hidden:
                for length, (patience, cap) in lengths:
                    name = Candidate(family, hidden, length).recipe
                    self.nets[name] = []
                    for seed in cfg.nn_seeds:
                        set_determinism(seed + fold, cfg3.train.threads)
                        if family == "MLP_feat":
                            tcfg = replace(cfg3.train, hidden=hidden, patience=patience, max_epochs=cap)
                            model = SampleModel(Xtr.shape[1], hidden, tcfg.dropout, y_mean, y_std)
                        else:
                            tcfg = replace(base_hist, hidden=hidden, workout_patience=patience, workout_epochs=cap)
                            model = HistoryConditioned(len(FEATURES) + len(RESIDUAL), len(TOKEN_FIELDS), tcfg, ctx.hr_mean, ctx.hr_std, True)
                        key, old_key = f"{name}_{seed}", f"{family}_{seed}"
                        started = time.time()
                        if key in stored:
                            model.load_state_dict(stored[key])
                            curve = stored[f"{key}_curve"]
                            stage = "loaded from cache"
                        elif (hidden, (patience, cap)) == default[family] and old_key in old:
                            model.load_state_dict(old[old_key])  # Exp 006's identical recipe and seed
                            curve = [{**r, "model": name} for r in old[f"{old_key}_curve"]]
                            stored[key], stored[f"{key}_curve"] = old[old_key], curve
                            stage = "loaded from Exp 006"
                        else:
                            if family == "MLP_feat":
                                model, c = train_sample_model(model, Xtr, y, w, np.arange(len(Xtr)),
                                                              lambda m: score(ridge_val + predict_samples(m, Xval)), tcfg, seed + fold)
                            else:
                                model, c = train_history_model(
                                    model, data, train_c,
                                    lambda m: score(predict_rows(m, data.X[data.start[val_c[0]]:].numpy(), data.tokens[val_c], data.mask[val_c].numpy(), data.count[val_c])),
                                    tcfg, seed + fold)
                            curve = [{"fold": fold, "model": name, "seed": seed, **r} for r in c.epochs]
                            stored[key], stored[f"{key}_curve"] = model.state_dict(), curve
                            torch.save(stored, path)
                            stage = "train"
                        self.curves += curve
                        vals = [r["val_mae"] for r in curve]
                        self.stops.append({"fold": fold, "recipe": name, "seed": seed, "stop": int(np.argmin(vals)) + 1,
                                           "trained": len(vals), "cap": cap})
                        costs.append({"fold": fold, "model": name, "stage": stage, "seconds": time.time() - started, "samples": None})
                        self.nets[name].append(model)
        torch.save(stored, path)

    def predict(self, rows: np.ndarray, block: SampleBlock, mask: np.ndarray, src=None) -> dict:
        """Per-sample HR predictions keyed by recipe (GBM) or `recipe#seed_index` (networks)."""
        ctx, boosted = self.ctx, self.boosted
        wf, res = src if src is not None else boosted.inputs(View(rows, mask), block)
        ridge = ctx.fit3.pred[block.idx]
        X_raw = boosted.matrix(block, self.groups, {g: (wf, res) for g in self.groups})
        X = self.prep(X_raw)
        X_res = np.hstack([ctx.Xs[block.idx], self.res_std(residual_inputs(res, block))])
        count = np.bincount(block.pos, minlength=len(rows))
        tokens = ctx.data.tokens[rows]
        out = {}
        for name, (model, n_iter) in self.trees.items():
            out[name] = ridge + predict_at(model, X_raw, n_iter)
        for name, models in self.nets.items():
            for i, m in enumerate(models):
                out[f"{name}#{i}"] = ridge + predict_samples(m, X) if name.startswith("MLP_feat") else predict_rows(m, X_res, tokens, mask, count)
        return out


def per_target(ts, preds: dict, cands: list[Candidate]) -> dict:
    """Per-target MAE per candidate; a single-seed candidate is the mean over seeds, an ensemble the mean prediction."""
    out = {}
    for c in cands:
        if c.family == "GBM":
            out[c.name] = ts.mae(preds[c.recipe])
            continue
        seeded = [preds[k] for k in preds if k.startswith(c.recipe + "#")]
        if c.ensemble:
            out[c.name] = ts.mae(np.mean(seeded, axis=0))
        else:
            maes = [ts.mae(p) for p in seeded]
            out.update({f"{c.name}_s{i}": m for i, m in enumerate(maes)})
            out[c.name] = np.mean(maes, axis=0)
    return out


def run_fold(fold: int, sh, cohort: pd.DataFrame, cfg: Exp007Config, cfg3, cfg4, cfg5, elig, ab_params: dict,
             exp006: pd.DataFrame, tree_cache: Path, exp006_cache: Path, cache: Path) -> dict:
    t0 = time.time()
    s, workouts = sh.samples, sh.workouts
    costs: list[dict] = []
    ctx = FoldContext(fold, workouts, s, cfg3, elig, Exp001Config(), sh.raw_tokens, sh.mask, sh.start, sh.count)
    boosted = Boosted(sh, ctx, cfg4, ab_params["A"], ab_params["B"])
    grid = Grid(sh, ctx, boosted, cfg, cfg3, cfg4, fold, cache, exp006_cache, costs)
    ref_model, ref_iter, ref_groups = load_trees(tree_cache / f"trees_fold{fold}.joblib", cfg5, cfg4)["GBM"]
    cands = candidates(cfg)

    def frame(ts, preds):
        targets = ts.targets
        out = targets[["userId", "id", "link_group"]].copy()
        out["fold"] = fold
        return out.assign(**per_target(ts, preds, cands))

    # Validation targets of this split: the selection data.
    started = time.time()
    val = grid.val
    val_rows = val.targets["row"].to_numpy()
    preds = grid.predict(val_rows, grid.val_block, grid.sh.mask[val_rows], grid.val_src)
    out = {"val": frame(val, preds)}
    costs.append({"fold": fold, "model": "all", "stage": "predict (validation)", "seconds": time.time() - started, "samples": len(val.hr_t)})

    # Outer fold: frozen v2 targets and Exp 005's early-history cohort.
    k_all = cohort["k"].to_numpy()
    sets = {"v2": ctx.ts, "e5": target_set(ctx.eval_row, workouts.assign(eligible=k_all > 0), s, ctx.fit4, elig.window_days)}
    for name, ts in sets.items():
        started = time.time()
        rows = ts.targets["row"].to_numpy()
        block = SampleBlock(np.flatnonzero(ts.in_target), ts.t_idx)
        src = boosted.inputs(View(rows, sh.mask[rows]), block)
        preds = grid.predict(rows, block, sh.mask[rows], src)
        preds[REFERENCE] = ctx.fit3.pred[block.idx] + predict_at(ref_model, boosted.matrix(block, ref_groups, {g: src for g in ref_groups}), ref_iter)
        result = frame(ts, preds)
        result[REFERENCE] = ts.mae(preds[REFERENCE])
        if name == "e5":
            result = result.join(cohort.iloc[rows][["k", "bin"]].set_index(ts.targets.index))
        else:
            # Samples below or above the athlete's usual speed range (Exp 004's definition).
            p4a, q4a = workout_profiles(sh.cells_a, s.hr - ctx.fit4.pred, s.w, s.row, len(workouts), cfg4.grid_a.n_cells)
            S, _ = aggregate(p4a, q4a, sh.index[rows], sh.mask[rows].astype(float))
            usual = usual_speed_range(S, cfg4.a_speed_edges)
            cell = sh.cells_a[ts.in_target]
            lo, hi = usual[ts.t_idx, 0], usual[ts.t_idx, 1]
            side = np.where(lo < 0, 0, np.where(cell < lo, -1, np.where(cell > hi, 1, 0)))
            n_t = len(ts.targets)
            strata = {}
            for label, sel in (("below_usual", side == -1), ("above_usual", side == 1)):
                den = np.bincount(ts.t_idx[sel], weights=ts.w_t[sel], minlength=n_t)
                for c in [*cands, REFERENCE]:
                    cname = c if isinstance(c, str) else c.name
                    if not isinstance(c, str) and c.family != "GBM":
                        seeded = [preds[k] for k in preds if k.startswith(c.recipe + "#")]
                        p = np.mean(seeded, axis=0) if c.ensemble else None
                        errs = [np.abs(ts.hr_t - q) for q in ([p] if c.ensemble else seeded)]
                        err = np.mean(errs, axis=0)
                    else:
                        err = np.abs(ts.hr_t - preds[cname if isinstance(c, str) else c.recipe])
                    num = np.bincount(ts.t_idx[sel], weights=(ts.w_t * err)[sel], minlength=n_t)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        strata[f"{cname}__{label}"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
            result = result.assign(**strata)
        out[name] = result
        costs.append({"fold": fold, "model": "all", "stage": f"predict ({name})", "seconds": time.time() - started, "samples": len(ts.hr_t)})

    # Reproduction: hidden 64 / short is Exp 006's recipe; the reference is Exp 004's GBM.
    ref = out["v2"][["userId", "id"]].merge(exp006, on=["userId", "id"], how="left")
    pairs = {"GBM": REFERENCE, **{f"MLP_feat_s{i}": f"{Candidate('MLP_feat', 64, 'short').name}_s{i}" for i in range(len(cfg.nn_seeds))},
             **{f"NN_res_s{i}": f"{Candidate('NN_res', 64, 'short').name}_s{i}" for i in range(len(cfg.nn_seeds))}}
    repro = {f"max_abs_diff_exp006_{a}": float(np.nanmax(np.abs(out["v2"][b].to_numpy() - ref[a].to_numpy())))
             for a, b in pairs.items() if b in out["v2"] and a in ref}
    same = Candidate("GBM", 31, "m100").name  # Exp 004's grid point; identical to the reference where Exp 004 chose 31 leaves
    if same in out["v2"] and ref_model.max_leaf_nodes == 31 and cfg4.boost.min_samples_leaf == 100:
        repro["max_abs_diff_reference_" + same] = float(np.nanmax(np.abs(out["v2"][same].to_numpy() - out["v2"][REFERENCE].to_numpy())))
    info = {"fold": fold, "val_fold": ctx.val_fold, "val_targets": len(out["val"]), "v2_targets": len(out["v2"]),
            "e5_targets": len(out["e5"]), **repro, "seconds": round(time.time() - t0, 1)}
    log.info("fold %s done in %.0f s; reproduction %s", fold, info["seconds"], repro)
    n_params = {name: sum(v.numel() for v in models[0].state_dict().values() if v.dtype.is_floating_point)
                for name, models in grid.nets.items()}
    return dict(out=out, costs=costs, info=info, curves=grid.curves, stops=grid.stops, n_params=n_params)


# Analysis ------------------------------------------------------------------------

def paired(sub: pd.DataFrame, model: str, base: str, cfg: Exp007Config) -> dict:
    t = cluster_bootstrap(per_athlete(sub, [model, base]), [model, base], cfg.bootstrap_reps, cfg.seed, base=base).set_index("model")
    return {"model_mae": t.loc[model, "athlete_mean_mae"], "base_mae": t.loc[base, "athlete_mean_mae"],
            "difference": t.loc[model, f"diff_vs_{base}"], "ci_low": t.loc[model, "diff_ci_low"], "ci_high": t.loc[model, "diff_ci_high"]}


def analyse(val: pd.DataFrame, v2: pd.DataFrame, e5: pd.DataFrame, outs: list, cfg: Exp007Config) -> dict:
    a = {}
    cands = candidates(cfg)
    names = [c.name for c in cands]

    # The pre-registered choice: pooled validation scores.
    scores = {n: athlete_score(val, n) for n in names}
    choice = select(scores, cands, cfg)
    chosen = choice["chosen"]
    rows = []
    for c in cands:
        r = {"candidate": c.name, "family": c.family, "size": c.size, "setting": c.setting, "ensemble": c.ensemble,
             "val_score": scores[c.name], "minus_best": scores[c.name] - choice["best_score"],
             "eligible": c.name in choice["eligible"], "chosen": c.name == chosen,
             "simplicity_rank": sorted(cands, key=lambda x: complexity(x, cfg)).index(c) + 1,
             "outer_v2": athlete_score(v2, c.name)}
        r.update({f"val_split{f}": athlete_score(sub, c.name) for f, sub in val.groupby("fold")})
        rows.append(r)
    a["selection"] = pd.DataFrame(rows).sort_values("val_score").reset_index(drop=True)
    a["choice"] = pd.DataFrame([{**{k: v for k, v in choice.items() if k != "eligible"}, "n_eligible": len(choice["eligible"]),
                                 "margin_bpm": cfg.margin_bpm}])

    # Secondary: the rule applied inside each split on its own validation fold, scored on its outer fold.
    parts, rows = [], []
    for f, sub in val.groupby("fold"):
        c = select({n: athlete_score(sub, n) for n in names}, cands, cfg)
        outer = v2[v2["fold"].eq(f)]
        rows.append({"split": f, "chosen": c["chosen"], "lowest": c["lowest"], "chosen_val": c["chosen_score"],
                     "chosen_outer": athlete_score(outer, c["chosen"]), "reference_outer": athlete_score(outer, REFERENCE)})
        parts.append(outer[["userId", "link_group", REFERENCE]].assign(procedure=outer[c["chosen"]].to_numpy()))
    a["per_split"] = pd.DataFrame(rows)
    proc = pd.concat(parts, ignore_index=True)

    # Outer-fold accuracy of every candidate (not used for the choice).
    models = names + [REFERENCE]
    boot = cluster_bootstrap(per_athlete(v2, models), models, cfg.bootstrap_reps, cfg.seed, base=REFERENCE)
    boot["targets"], boot["athletes"] = len(v2), v2["userId"].nunique()
    a["outer"] = boot

    exp006 = {"MLP_feat (Exp 006)": Candidate("MLP_feat", 64, "short").name, "NN_res (Exp 006)": Candidate("NN_res", 64, "short").name}
    comp = [("Chosen model against Exp 004's GBM", chosen, REFERENCE, v2),
            ("Selection procedure (per-split choice) against Exp 004's GBM", "procedure", REFERENCE, proc)]
    comp += [(f"Chosen model against {label}", chosen, col, v2) for label, col in exp006.items() if col != chosen]
    a["comparisons"] = pd.DataFrame([{"comparison": lab, "model": m, "base": b, **paired(fr, m, b, cfg)} for lab, m, b, fr in comp])

    rows = []
    for label, sub in [(b[0], e5[e5["bin"].eq(b[0])]) for b in BINS] + [("1-3", e5[e5["k"].between(1, 3)]), ("all", e5)]:
        r = paired(sub, chosen, REFERENCE, cfg)
        rows.append({"bin": label, "targets": len(sub), "athletes": sub["userId"].nunique(), **r})
    a["early"] = pd.DataFrame(rows)

    rows = []
    for label in ("below_usual", "above_usual"):
        sub = v2[v2[f"{REFERENCE}__{label}"].notna()]
        only = sub[["userId", "link_group"]].assign(**{m: sub[f"{m}__{label}"] for m in (chosen, REFERENCE)})
        rows.append({"stratum": label, "targets": len(sub), **paired(only, chosen, REFERENCE, cfg)})
    a["strata"] = pd.DataFrame(rows)

    stops = pd.DataFrame([r for o in outs for r in o["stops"]])
    a["stops"] = stops
    a["folds"] = pd.DataFrame([{"fold": f, "chosen_minus_reference": athlete_score(sub, chosen) - athlete_score(sub, REFERENCE)}
                               for f, sub in v2.groupby("fold")])
    a["fold_info"] = pd.DataFrame([o["info"] for o in outs])
    costs = pd.DataFrame([c for o in outs for c in o["costs"]])
    a["costs"] = costs.groupby(["model", "stage"], as_index=False)["seconds"].sum()
    a["complexity"] = pd.DataFrame([{"recipe": m, "parameters": n} for m, n in outs[0]["n_params"].items()])
    a["training_curves"] = pd.DataFrame([c for o in outs for c in o["curves"]])
    return a


# Run -----------------------------------------------------------------------------

def run(processed: Path, sequence_dir: Path, report_dir: Path, data_dir: Path, exp_dir: Path, cfg: Exp007Config,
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
    seeds = range(len(cfg.nn_seeds))
    exp006 = pd.read_parquet(exp_dir / "exp006" / "target_metrics_v2.parquet",
                             columns=["userId", "id", "GBM", *[f"{m}_s{i}" for m in ("MLP_feat", "NN_res") for i in seeds]])
    fold_info4 = pd.read_csv(Path("reports/experiments/exp004/tables/fold_info.csv"))
    outs = []
    for fold in folds if folds else range(SplitConfig().cv_folds):
        outs.append(run_fold(fold, sh, cohort, cfg, cfg3, cfg4, cfg5, elig, read_exp004_settings(fold_info4, fold),
                             exp006, exp_dir / "exp005" / "cache", exp_dir / "exp006" / "cache", cache))
    if folds:  # debug run: costs and stopping points only, no scores and no report
        for o in outs:
            log.info("info %s", {k: v for k, v in o["info"].items()})
            log.info("costs\n%s", pd.DataFrame(o["costs"]).to_string())
            log.info("stops\n%s", pd.DataFrame(o["stops"]).to_string())
        return {}

    frames = {k: pd.concat([o["out"][k] for o in outs], ignore_index=True) for k in ("val", "v2", "e5")}
    for k, f in frames.items():
        f.to_parquet(data_dir / f"target_metrics_{k}.parquet", index=False)
    analysis = analyse(frames["val"], frames["v2"], frames["e5"], outs, cfg)
    for name, frame in analysis.items():
        frame.to_csv(tables / f"{name}.csv", index=False)

    import sklearn

    manifest = {
        "experiment": "007", "filter_version": FILTER_VERSION, "cohort_version": cfg5.cohort.version, "git_commit": _git_commit(),
        "config": asdict(cfg), "torch": torch.__version__, "sklearn": sklearn.__version__, "python": platform.python_version(),
        "v2_targets": len(frames["v2"]), "e5_targets": len(frames["e5"]), "seconds": round(time.time() - started, 1),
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
    colors = {"GBM": MUTED, "MLP_feat": BLUE, "NN_res": ORANGE}
    sel = a["selection"].sort_values("val_score", ascending=False).reset_index(drop=True)
    best = sel["val_score"].min()
    margin = float(a["choice"]["margin_bpm"].iloc[0])
    fig, ax = plt.subplots(figsize=(8.5, 0.24 * len(sel) + 1.2))
    y = np.arange(len(sel))
    ax.axvspan(best, best + margin, color=MUTED, alpha=0.25, linewidth=0)
    for fam in ("GBM", "MLP_feat", "NN_res"):
        m = sel["family"].eq(fam)
        ax.scatter(sel.loc[m, "val_score"], y[m], s=36, color=colors[fam], label=fam, zorder=3,
                   marker="D" if fam == "GBM" else "o")
    ch = sel.index[sel["chosen"].astype(bool)][0]
    ax.scatter(sel.loc[ch, "val_score"], ch, s=140, facecolors="none", edgecolors=INK, linewidths=1.5, zorder=4)
    ax.set_yticks(y, sel["candidate"], fontsize=7)
    ax.set_xlabel("Validation athlete-mean HR MAE (bpm), pooled over the five splits; shaded: within the margin")
    ax.set_title("Exp 007 selection: every candidate's validation score (ringed: chosen)")
    ax.legend(fontsize=7, loc="upper right")
    _save(fig, fig_dir / "selection.png")


def _ci(r, d="difference", lo="ci_low", hi="ci_high") -> str:
    return f"{r[d]:+.3f} [{r[lo]:+.3f}, {r[hi]:+.3f}]"


def _table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in frame.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def render(a: dict, manifest: dict) -> str:
    ch = a["choice"].iloc[0]
    sel = a["selection"]
    chosen = ch["chosen"]
    comp = a["comparisons"].set_index("comparison")
    main = comp.loc["Chosen model against Exp 004's GBM"]
    proc = comp.loc["Selection procedure (per-split choice) against Exp 004's GBM"]
    stops = a["stops"]
    recipe = chosen.removesuffix("_ens")
    st = stops[stops["recipe"].eq(recipe)]
    at_cap = int((st["stop"] >= st["cap"]).sum())
    fi = a["fold_info"]
    exp006_cols = [c for c in fi.columns if c.startswith("max_abs_diff_exp006")]
    exp006_max = float(fi[exp006_cols].abs().max().max()) if exp006_cols else float("nan")
    same_col = "max_abs_diff_reference_GBM_l31_m100"
    trees4 = pd.read_csv(Path("reports/experiments/exp004/tables/fold_info.csv")).set_index("fold")["GBM_trees"]
    grid31 = stops[stops["recipe"].eq("GBM_l31_m100")].set_index("fold")["stop"]
    moved = "; ".join(f"split {f}: {int(grid31[f])} trees against Exp 004's {int(trees4[f])}"
                      for f in fi.loc[fi.get(same_col, pd.Series(dtype=float)).fillna(0) > 0.01, "fold"])
    # How close the choice sat to the margin, and what a slightly smaller margin would have chosen.
    chosen_gap = ch["chosen_score"] - ch["best_score"]
    tighter = sel[sel["minus_best"] < chosen_gap - 1e-9]
    simpler = tighter.sort_values("simplicity_rank").iloc[0]["candidate"] if len(tighter) else ch["lowest"]
    out = [f"""# Experiment 007: choosing the model for the test set

Training-split cross-validation only; the held-out test set was not read. Frozen filters
{manifest['filter_version']}, commit `{manifest['git_commit']}`. The target is heart rate; nothing
here measures fitness or VO2 max.

## Question and rule

Which single model goes to the held-out test set? {len(sel)} candidates were fixed in
`configs/exp007.json` before any result: GBM over a leaves x min_samples_leaf grid, and
Exp 006's MLP_feat and NN_res over a hidden-width x training-length grid, each network as a
single seed (mean of three seeds) and as a three-seed ensemble.

Pre-registered rule: lowest athlete-mean HR MAE on the frozen v2 **validation** targets,
pooled over the five splits; among candidates within {ch['margin_bpm']:.2f} bpm of the lowest,
the simplest (single before ensemble; GBM, MLP_feat, NN_res; smaller capacity; more
regularized or shorter training). Outer-fold scores played no part in the choice.

## Choice

**Chosen: `{chosen}`** (validation score {ch['chosen_score']:.3f} bpm; lowest was `{ch['lowest']}` at
{ch['best_score']:.3f}; {int(ch['n_eligible'])} candidates within the margin).

The chosen candidate is {chosen_gap:.4f} bpm from the lowest, against a margin of {ch['margin_bpm']:.2f}.
With a margin just below that distance the rule would have chosen `{simpler}` instead;
outer-fold scores of the two: {sel.set_index('candidate').loc[chosen, 'outer_v2']:.3f} and {sel.set_index('candidate').loc[simpler, 'outer_v2']:.3f} bpm.

![Selection](figures/selection.png)

| Candidate | Validation | minus best | Within margin | Outer v2 (reported only) |
| --- | --- | --- | --- | --- |
"""]
    for _, r in sel.iterrows():
        mark = " **(chosen)**" if r["chosen"] else ""
        out.append(f"| {r['candidate']}{mark} | {r['val_score']:.3f} | {r['minus_best']:+.3f} | {'yes' if r['eligible'] else ''} | {r['outer_v2']:.3f} |\n")

    out.append(f"""
## How good is it (training-split CV; the test set decides)

Paired differences in athlete-mean bpm on the outer folds, 95% link-group bootstrap; below 0
favours the first model. Frozen v2 targets: {int(a['outer']['targets'].iloc[0]):,} runs, {int(a['outer']['athletes'].iloc[0])} athletes.

| Comparison | Difference [95% CI] |
| --- | --- |
""")
    for c, r in comp.iterrows():
        out.append(f"| {c} ({r['model']} − {r['base']}) | {_ci(r)} |\n")
    out.append(f"""
The chosen model's outer-fold score is slightly optimistic: every athlete's outer targets
were validation targets in another split, and the choice pooled those. The per-split
procedure (choose on that split's validation fold only, score on its outer fold) has no such
overlap; it scored {proc['model_mae']:.3f} bpm against {proc['base_mae']:.3f} for Exp 004's GBM.

### Per split

""" + _table(a["per_split"]) + "\n\n### Per fold (outer, chosen − Exp 004's GBM)\n\n" + _table(a["folds"]) + "\n")

    out.append("\n## Early-history cohort (Exp 005, e5-v1), chosen − Exp 004's GBM\n\n| Prior runs | Targets | Athletes | Chosen | GBM | Difference [95% CI] |\n| --- | --- | --- | --- | --- | --- |\n")
    for _, r in a["early"].iterrows():
        out.append(f"| {r['bin']} | {r['targets']} | {r['athletes']} | {r['model_mae']:.2f} | {r['base_mae']:.2f} | {_ci(r)} |\n")
    out.append("\n## Outside the athlete's usual speed range, chosen − Exp 004's GBM\n\n| Stratum | Targets | Difference [95% CI] |\n| --- | --- | --- |\n")
    for _, r in a["strata"].iterrows():
        out.append(f"| {r['stratum']} | {r['targets']} | {_ci(r)} |\n")

    summary = st.groupby("fold")["stop"].median()
    unit = "trees" if chosen.startswith("GBM") else "epochs"
    out.append(f"""
## Stopping points of the chosen recipe (for Exp 008)

Early-stopped {unit} per split: {', '.join(f'split {f}: {int(v)}' for f, v in summary.items())} (median {int(st['stop'].median())},
cap {int(st['cap'].iloc[0])}; {at_cap} of {len(st)} fits stopped at the cap). Exp 008 must fix how the final model
is trained on all five folds before it opens the test set.

## Reproduction, cost and size

Hidden 64 with short training is Exp 006's recipe and seeds, and the reference trees are
Exp 004's GBM; largest per-target difference of either from Exp 006: {exp006_max:.1e} bpm.

The grid's 31-leaf, min_samples_leaf 100 trees are Exp 004's setting but are not bit-identical
to Exp 004's trees: the grid trains on the residual target rounded to float32 (as MLP_feat
does), Exp 004 on float64. Largest per-target difference from the reference, per split:
{', '.join('n/a (Exp 004 chose 127 leaves)' if pd.isna(v) else f'{v:.1e}' for v in fi[same_col]) if same_col in fi else 'n/a'} bpm. Where it is large, the rounding
moved the early-stopping point on a nearly flat validation curve ({moved}). The reference
in every comparison is Exp 004's own saved trees.

Seconds summed over folds. Recipes loaded from a cache show their load time, not training time;
in the reported run fold 0's models came from a fold-0 debug run of the same code (56 min),
which logged costs and stopping points only, no scores.

""" + _table(a["costs"]) + "\n\n" + _table(a["complexity"]) + "\n")
    out.append(f"""
## Limitations

- The grids are small (capacity and training length only); learning rate, depth and
  feature sets were not searched.
- Early stopping and the choice use the same validation targets, for every candidate alike.
- The outer-fold scores of the chosen model carry a small selection optimism (see above).
- No test-set evaluation; Exp 008 opens it once. Nothing here measures fitness or VO2 max.

Run: `python -m fitrec.hr.exp007 --config configs/exp007.json` ({manifest['seconds'] / 60:.0f} min). Rebuild this report
from saved tables with `--render-only`.
""")
    return "".join(out)


TABLES = ("selection", "choice", "per_split", "outer", "comparisons", "early", "strata", "stops", "folds", "fold_info",
          "costs", "complexity", "training_curves")


def render_all(a: dict, manifest: dict, report_dir: Path) -> None:
    figures_out(a, report_dir / "figures")
    (report_dir / "summary.md").write_text(render(a, manifest))


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 007: final model selection (training split only)")
    parser.add_argument("--config", type=Path, default=Path("configs/exp007.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp007"))
    parser.add_argument("--folds", type=int, nargs="*", help="debug: run only these folds (costs only, no scores, no report)")
    parser.add_argument("--render-only", action="store_true", help="rebuild summary.md and figures from saved tables")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config if args.config.exists() else None)
    data_dir = args.data_dir / "experiments" / "exp007"
    if args.render_only:
        a = {n: pd.read_csv(args.report_dir / "tables" / f"{n}.csv") for n in TABLES}
        render_all(a, json.loads((data_dir / "manifest.json").read_text()), args.report_dir)
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    run(args.data_dir / "processed", args.data_dir / "interim" / "hr_sequences", args.report_dir, data_dir,
        args.data_dir / "experiments", cfg, args.folds)


if __name__ == "__main__":
    main()
