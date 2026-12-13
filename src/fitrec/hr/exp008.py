"""Experiment 008: the one-time evaluation of Exp 007's model on the held-out test set.

Pre-registered in `configs/exp008.json`. This is the only module that reads the held-out
test split, and only when called with `--open-test-set`, after checking that the
pre-registration and this code are committed unchanged and that no earlier test run
exists. `--dry-run` runs the same code on the training split, with CV fold 0 standing in
for the test athletes, so the code can be checked without opening the test set.

The test athletes form evaluation fold `test_fold` (5). Everything else follows Exp
004-007 with one more training fold: validation (early stopping) is fold (5 + 1) mod 5 =
1, the networks and trees train on folds 0, 2, 3 and 4, and the population ridge of the
population and static baselines is fitted on all five training folds.

Run with `python -m fitrec.hr.exp008 --dry-run`, then
`python -m fitrec.hr.exp008 --open-test-set`.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import platform
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ..config import FILTER_VERSION, PRIMARY_TIER, EligibilityConfig
from .boosting import VARIANTS, SampleBlock, fit_boosting, predict_at
from .exp003 import FoldContext
from .exp003 import load_config as load_exp003_config
from .exp004 import Boosted, View, augmented_mask
from .exp004 import load_config as load_exp004_config
from .exp005 import BINS, EXTRA_COLUMNS, Evaluator, build_cohort, build_shared
from .exp005 import load_config as load_exp005_config
from .exp006 import per_athlete
from .exp007 import Candidate, Exp007Config, Grid
from .experiment import WORKOUT_COLUMNS, Exp001Config, _git_commit, cluster_bootstrap, target_set
from .matching import MatchParams, aggregate, usual_speed_range, workout_profiles

log = logging.getLogger("fitrec.exp008")

CHOSEN = Candidate("MLP_feat", 64, "short", True)
MODELS = ["population_ridge", "static", "GBM", CHOSEN.name]
PREREGISTERED = ("configs/exp008.json", "src/fitrec/hr/exp008.py")


@dataclass(frozen=True)
class Exp008Config:
    seed: int = 8
    bootstrap_reps: int = 2000
    nn_seeds: tuple = (61, 62, 63)
    hidden: int = 64
    patience: int = 3
    max_epochs: int = 30
    test_fold: int = 5
    cv_estimate: tuple = (-0.168, -0.210, -0.130)
    exp003_config: str = "configs/exp003.json"
    exp004_config: str = "configs/exp004.json"
    exp005_config: str = "configs/exp005.json"


def load_config(path: Path | None) -> Exp008Config:
    cfg = Exp008Config()
    if path is None:
        return cfg
    raw = json.loads(Path(path).read_text())
    top = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.get("experiment", {}).items()}
    unknown = set(top) - {f.name for f in fields(Exp008Config)}
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    return replace(cfg, **top)


def modal_params(fold_info: pd.DataFrame) -> dict:
    """Per parameter, the most common of Exp 004's five tuned matching settings (ties: the first fold's)."""
    out = {}
    for name in ("A", "B"):
        rows = [ast.literal_eval(v) for v in fold_info.sort_values("fold")[f"{name}_params"]]

        def mode(values):
            counts = Counter(values)
            return max(values, key=lambda v: (counts[v], -values.index(v)))

        bw = tuple(mode([r["bandwidths"][i] for r in rows]) for i in range(len(rows[0]["bandwidths"])))
        out[name] = MatchParams(mode([r["decay_days"] for r in rows]), mode([r["route_weight"] for r in rows]), bw,
                                mode([r["kappa"] for r in rows]))
    return out


def verdict(ci_low: float, ci_high: float) -> str:
    if ci_high < 0:
        return "replicated"
    if ci_low > 0:
        return "reversed"
    return "tie"


# Data ----------------------------------------------------------------------------

def preregistration_committed() -> bool:
    """True when the pre-registration and this code are tracked and identical to HEAD."""
    for path in PREREGISTERED:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0
        if not (tracked and clean):
            return False
    return True


def load_with_test(processed: Path, test_fold: int) -> pd.DataFrame:
    """Training and held-out test workouts; test athletes become evaluation fold `test_fold`.

    The only reader of the test split in this repository."""
    accounts = pd.read_parquet(processed / "athlete_splits.parquet")
    columns = WORKOUT_COLUMNS + [c for c in EXTRA_COLUMNS if c not in WORKOUT_COLUMNS]
    frame = pd.read_parquet(processed / "workouts.parquet", columns=columns)
    test_users = set(accounts.loc[accounts["split"].eq("test"), "userId"])
    is_test = frame["split"].eq("test").to_numpy()
    if set(frame.loc[is_test, "userId"]) - test_users or (frame.loc[~is_test, "cv_fold"] < 0).any():
        raise RuntimeError("split labels are inconsistent")
    frame = frame[frame[f"comparable_{PRIMARY_TIER}"]].copy()
    frame.loc[frame["split"].eq("test"), "cv_fold"] = test_fold
    frame["start_ts"] = frame["start_ts_utc"].astype(np.float64)
    frame["end_ts"] = frame["start_ts"] + frame["span_s"]
    return frame.sort_values(["userId", "end_ts", "id"], ignore_index=True)


# Training and prediction ---------------------------------------------------------

def train_gbm(sh, ctx, boosted: Boosted, cfg3, cfg4, fold: int):
    """Exp 004's GBM recipe exactly (Exp 005's `train_trees`): leaves and tree count chosen on validation."""
    s = sh.samples
    rng = np.random.default_rng(cfg4.seed + fold)
    train_rows = np.flatnonzero(ctx.train_row & (sh.workouts["n_prior_window"].to_numpy() >= 1))
    spw = cfg4.boost.samples_per_workout
    pick = sh.start[train_rows][:, None] + (rng.random((len(train_rows), spw)) * sh.count[train_rows][:, None]).astype(np.int64)
    pos = np.repeat(np.arange(len(train_rows)), spw)
    pick = pick.reshape(-1)
    keep = s.w[pick] > 0
    block = SampleBlock(pick[keep], pos[keep])
    view = View(train_rows, augmented_mask(sh.mask[train_rows], rng, cfg3.train.history_drop_prob, cfg3.train.history_truncate_prob))
    groups = VARIANTS["GBM"]
    src = boosted.inputs(view, block)
    Xtr = boosted.matrix(block, groups, {g: src for g in groups})
    y = (s.hr[block.idx] - ctx.fit3.pred[block.idx]).astype(np.float64)
    w = s.w[block.idx].astype(np.float64)
    t = ctx.ts_val
    vrows = t.targets["row"].to_numpy()
    vblock = SampleBlock(np.flatnonzero(t.in_target), t.t_idx)
    vsrc = boosted.inputs(View(vrows, sh.mask[vrows]), vblock)
    Xval = boosted.matrix(vblock, groups, {g: vsrc for g in groups})
    model, n_iter, table = fit_boosting(Xtr, y, w, Xval, lambda r: ctx.athlete_mae(t, t.mae(t.pred_t + r)), cfg4.boost, cfg4.seed + fold)
    return model, n_iter, groups, table


def evaluate(fold: int, sh, cohort: pd.DataFrame, cfg: Exp008Config, cfg3, cfg4, elig, params: dict, cache: Path) -> dict:
    t0 = time.time()
    s, workouts = sh.samples, sh.workouts
    costs = []
    ctx = FoldContext(fold, workouts, s, cfg3, elig, Exp001Config(), sh.raw_tokens, sh.mask, sh.start, sh.count)
    log.info("evaluation fold %s: %s eval workouts, validation fold %s, training folds %s", fold, int(ctx.eval_row.sum()),
             ctx.val_fold, sorted(set(workouts.loc[ctx.train_row, "cv_fold"])))
    boosted = Boosted(sh, ctx, cfg4, params["A"], params["B"])

    started = time.time()
    gbm, n_iter, groups, tree_table = train_gbm(sh, ctx, boosted, cfg3, cfg4, fold)
    costs.append({"model": "GBM", "stage": "train+tune", "seconds": time.time() - started})
    started = time.time()
    grid_cfg = Exp007Config(nn_seeds=cfg.nn_seeds, gbm_leaves=(), hidden=(cfg.hidden,),
                            mlp_lengths=(("short", (cfg.patience, cfg.max_epochs)),), nn_res_lengths=())
    grid = Grid(sh, ctx, boosted, grid_cfg, cfg3, cfg4, fold, cache, cache / "none", [])
    costs.append({"model": CHOSEN.name, "stage": "train", "seconds": time.time() - started})

    fm = SimpleNamespace(sh=sh, ctx=ctx)
    k_all = cohort["k"].to_numpy()
    sets = {"v2": ctx.ts, "e5": target_set(ctx.eval_row, workouts.assign(eligible=k_all > 0), s, ctx.fit4, elig.window_days)}
    out = {}
    for name, ts in sets.items():
        rows = ts.targets["row"].to_numpy()
        block = SampleBlock(np.flatnonzero(ts.in_target), ts.t_idx)
        src = boosted.inputs(View(rows, sh.mask[rows]), block)
        nets = grid.predict(rows, block, sh.mask[rows], src)
        seeded = [nets[k] for k in sorted(nets) if k.startswith(CHOSEN.recipe + "#")]
        preds = {
            "population_ridge": ts.pred_t,
            "static": Evaluator(fm, ts).offsets(ts.windows, ["static"])["static"],
            "GBM": ctx.fit3.pred[block.idx] + predict_at(gbm, boosted.matrix(block, groups, {g: src for g in groups}), n_iter),
            CHOSEN.name: np.mean(seeded, axis=0),
        }
        result = ts.targets[["userId", "id", "link_group"]].copy()
        result = result.assign(**{m: ts.mae(p) for m, p in preds.items()},
                               **{f"{CHOSEN.recipe}_s{i}": ts.mae(p) for i, p in enumerate(seeded)})
        if name == "e5":
            result = result.join(cohort.iloc[rows][["k", "bin"]].set_index(ts.targets.index))
        else:
            p4a, q4a = workout_profiles(sh.cells_a, s.hr - ctx.fit4.pred, s.w, s.row, len(workouts), cfg4.grid_a.n_cells)
            S, _ = aggregate(p4a, q4a, sh.index[rows], sh.mask[rows].astype(float))
            usual = usual_speed_range(S, cfg4.a_speed_edges)
            cell = sh.cells_a[ts.in_target]
            lo, hi = usual[ts.t_idx, 0], usual[ts.t_idx, 1]
            side = np.where(lo < 0, 0, np.where(cell < lo, -1, np.where(cell > hi, 1, 0)))
            for label, sel in (("below_usual", side == -1), ("above_usual", side == 1)):
                den = np.bincount(ts.t_idx[sel], weights=ts.w_t[sel], minlength=len(rows))
                for m in ("GBM", CHOSEN.name):
                    num = np.bincount(ts.t_idx[sel], weights=(ts.w_t * np.abs(ts.hr_t - preds[m]))[sel], minlength=len(rows))
                    with np.errstate(invalid="ignore", divide="ignore"):
                        result[f"{m}__{label}"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        out[name] = result
    stops = [{"model": CHOSEN.recipe, "seed": r["seed"], "stop": r["stop"], "cap": r["cap"]} for r in grid.stops]
    stops.append({"model": "GBM", "seed": None, "stop": n_iter, "cap": cfg4.boost.max_iter, "leaves": gbm.max_leaf_nodes})
    info = {"eval_fold": fold, "val_fold": ctx.val_fold, "v2_targets": len(out["v2"]), "v2_athletes": out["v2"]["userId"].nunique(),
            "e5_targets": len(out["e5"]), "A_params": str(params["A"]), "B_params": str(params["B"]),
            "seconds": round(time.time() - t0, 1)}
    return dict(out=out, costs=costs, stops=stops, info=info, tree_table=tree_table)


# Analysis ------------------------------------------------------------------------

def paired(sub: pd.DataFrame, model: str, base: str, cfg: Exp008Config) -> dict:
    t = cluster_bootstrap(per_athlete(sub, [model, base]), [model, base], cfg.bootstrap_reps, cfg.seed, base=base).set_index("model")
    per = per_athlete(sub, [model, base])
    return {"targets": len(sub), "athletes": len(per), "model_mae": t.loc[model, "athlete_mean_mae"], "base_mae": t.loc[base, "athlete_mean_mae"],
            "difference": t.loc[model, f"diff_vs_{base}"], "ci_low": t.loc[model, "diff_ci_low"], "ci_high": t.loc[model, "diff_ci_high"],
            "share_athletes_better": float((per[model] < per[base]).mean())}


def analyse(v2: pd.DataFrame, e5: pd.DataFrame, res: dict, cfg: Exp008Config, processed: Path) -> dict:
    a = {}
    chosen = CHOSEN.name
    main = cluster_bootstrap(per_athlete(v2, MODELS), MODELS, cfg.bootstrap_reps, cfg.seed, base="GBM")
    main["targets"], main["athletes"] = len(v2), v2["userId"].nunique()
    a["main"] = main
    primary = paired(v2, chosen, "GBM", cfg)
    a["primary"] = pd.DataFrame([{**primary, "verdict": verdict(primary["ci_low"], primary["ci_high"]),
                                  "cv_difference": cfg.cv_estimate[0], "cv_ci_low": cfg.cv_estimate[1], "cv_ci_high": cfg.cv_estimate[2]}])
    a["secondary"] = pd.DataFrame([{"comparison": f"{m} - {b}", **paired(v2, m, b, cfg)}
                                   for m, b in ((chosen, "static"), (chosen, "population_ridge"), ("GBM", "static"), ("static", "population_ridge"))])
    a["seeds"] = pd.DataFrame([{"seed": sd, **paired(v2, f"{CHOSEN.recipe}_s{i}", "GBM", cfg)} for i, sd in enumerate(cfg.nn_seeds)])
    rows = []
    for label, sub in [(b[0], e5[e5["bin"].eq(b[0])]) for b in BINS] + [("1-3", e5[e5["k"].between(1, 3)]), ("all", e5)]:
        if sub["userId"].nunique() >= 2:
            rows.append({"bin": label, **paired(sub, chosen, "GBM", cfg)})
    a["early"] = pd.DataFrame(rows)
    rows = []
    for label in ("below_usual", "above_usual"):
        sub = v2[v2[f"GBM__{label}"].notna()]
        only = sub[["userId", "link_group"]].assign(**{m: sub[f"{m}__{label}"] for m in (chosen, "GBM")})
        rows.append({"stratum": label, **paired(only, chosen, "GBM", cfg)})
    a["strata"] = pd.DataFrame(rows)
    pairs = pd.read_parquet(processed / "recording_pairs.parquet", columns=["user_a", "id_a", "user_b", "id_b", "crosses_test"])
    crossing = pairs[pairs["crosses_test"]]
    exposed = set(zip(crossing["user_a"], crossing["id_a"])) | set(zip(crossing["user_b"], crossing["id_b"]))
    keep = ~pd.Series(list(zip(v2["userId"], v2["id"]))).isin(exposed).to_numpy()
    a["sensitivity"] = pd.DataFrame([{"targets_removed": int((~keep).sum()), **paired(v2[keep], chosen, "GBM", cfg)}])
    a["stops"] = pd.DataFrame(res["stops"])
    a["info"] = pd.DataFrame([res["info"]])
    a["costs"] = pd.DataFrame(res["costs"])
    return a


# Report --------------------------------------------------------------------------

def _ci(r, d="difference", lo="ci_low", hi="ci_high") -> str:
    return f"{r[d]:+.3f} [{r[lo]:+.3f}, {r[hi]:+.3f}]"


VERDICT_TEXT = {
    "replicated": "**The cross-validated result replicated**: the chosen model beats the trees on athletes it has never seen, with the interval below 0.",
    "tie": "**The result did not replicate as a win**: on the test athletes the chosen model and the trees are tied (the interval includes 0).",
    "reversed": "**The result reversed**: on the test athletes the trees beat the chosen model (the interval lies above 0).",
}
LABELS = {"population_ridge": "Population ridge (no history)", "static": "Static personal offset (Exp 001)",
          "GBM": "GBM (Exp 004's recipe)", CHOSEN.name: "Chosen: MLP_feat, 3-seed ensemble (Exp 007)"}


def figures_out(a: dict, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..report import INK, _save, _style

    _style()
    p = a["primary"].iloc[0]
    fig, ax = plt.subplots(figsize=(8.5, 2.2))
    for y, (d, lo, hi, label) in enumerate([(p["cv_difference"], p["cv_ci_low"], p["cv_ci_high"], "Cross-validation (Exp 007)"),
                                            (p["difference"], p["ci_low"], p["ci_high"], "Held-out test set (Exp 008)")][::-1]):
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=INK, capsize=4, linewidth=1.5)
        ax.text(d, y + 0.28, label, ha="center", va="bottom", fontsize=8)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks([])
    ax.set_ylim(-0.5, 1.8)
    ax.set_xlabel("Chosen model − GBM, athlete-mean HR MAE (bpm); below 0: chosen model better")
    ax.set_title("Exp 008: the chosen model against the trees")
    _save(fig, fig_dir / "primary.png")


def render(a: dict, manifest: dict) -> str:
    p = a["primary"].iloc[0]
    main = a["main"]
    info = a["info"].iloc[0]
    out = [f"""# Experiment 008: the held-out test set

The one-time evaluation of the model chosen in Exp 007, pre-registered in
`configs/exp008.json` (commit `{manifest['git_commit']}`) before the test split was loaded. Frozen
filters {manifest['filter_version']}. The target is heart rate; nothing here measures fitness or VO2 max.

## Result

{VERDICT_TEXT[p['verdict']]}

Test athletes, frozen v2 targets: {int(p['targets']):,} runs from {int(p['athletes'])} athletes. Chosen − GBM:
**{_ci(p)} bpm** (paired athlete-mean, 95% link-group bootstrap; {p['share_athletes_better']:.0%} of athletes better
with the chosen model). Cross-validation estimate, for comparison: {_ci(p, 'cv_difference', 'cv_ci_low', 'cv_ci_high')}.

![Primary comparison](figures/primary.png)

| Model | Athlete-mean MAE [95% CI] | minus GBM [95% CI] |
| --- | --- | --- |
"""]
    for _, r in main.iterrows():
        out.append(f"| {LABELS[r['model']]} | {r['athlete_mean_mae']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {_ci(r, 'diff_vs_GBM', 'diff_ci_low', 'diff_ci_high')} |\n")
    out.append("\n## Secondary (descriptive)\n\n| Comparison | Targets | Athletes | Difference [95% CI] |\n| --- | --- | --- | --- |\n")
    for _, r in a["secondary"].iterrows():
        out.append(f"| {r['comparison']} | {r['targets']} | {r['athletes']} | {_ci(r)} |\n")
    out.append("\n### Each seed of the chosen model, against GBM\n\n| Seed | Difference [95% CI] |\n| --- | --- |\n")
    for _, r in a["seeds"].iterrows():
        out.append(f"| {int(r['seed'])} | {_ci(r)} |\n")
    out.append("\n### Test athletes' early-history targets (e5-v1 rule), chosen − GBM\n\n| Prior runs | Targets | Athletes | Chosen | GBM | Difference [95% CI] |\n| --- | --- | --- | --- | --- | --- |\n")
    for _, r in a["early"].iterrows():
        out.append(f"| {r['bin']} | {r['targets']} | {r['athletes']} | {r['model_mae']:.2f} | {r['base_mae']:.2f} | {_ci(r)} |\n")
    out.append("\n### Outside the athlete's usual speed range, chosen − GBM\n\n| Stratum | Targets | Difference [95% CI] |\n| --- | --- | --- |\n")
    for _, r in a["strata"].iterrows():
        out.append(f"| {r['stratum']} | {r['targets']} | {_ci(r)} |\n")
    sens = a["sensitivity"].iloc[0]
    out.append(f"\nWithout the {int(sens['targets_removed'])} test targets co-recorded with a training-split workout: {_ci(sens)}.\n")
    st = a["stops"]
    nets = st[st["model"].ne("GBM")]
    tree = st[st["model"].eq("GBM")].iloc[0]
    out.append(f"""
## Training

Networks and trees trained on training folds 0, 2, 3 and 4, early-stopped on fold
{int(info['val_fold'])}; population ridge on all five. Matching settings (the most common of Exp 004's): A
{info['A_params']}; B {info['B_params']}. Chosen model's epochs: {', '.join(str(int(v)) for v in nets['stop'])}
(cap {int(nets['cap'].iloc[0])}). GBM: {int(tree['leaves'])} leaves, {int(tree['stop'])} trees.

## Limitations

- {int(p['athletes'])} test athletes, so intervals are wider than in cross-validation.
- One evaluation. Nothing was changed after the test set was opened, and nothing can be
  tuned on it from now on: any further model would need new held-out data.
- Same dataset, era and app as the training data; this says nothing about other devices
  or populations. Nothing here measures fitness or VO2 max.

Run: `python -m fitrec.hr.exp008 --open-test-set` ({manifest['seconds'] / 60:.0f} min). Rebuild this report from saved
tables with `--render-only`.
""")
    return "".join(out)


TABLES = ("main", "primary", "secondary", "seeds", "early", "strata", "sensitivity", "stops", "info", "costs")


def render_all(a: dict, manifest: dict, report_dir: Path) -> None:
    figures_out(a, report_dir / "figures")
    (report_dir / "summary.md").write_text(render(a, manifest))


# Run -----------------------------------------------------------------------------

def run(data: Path, report_dir: Path, cfg: Exp008Config, dry_run: bool) -> dict:
    started = time.time()
    cfg1, elig = Exp001Config(), EligibilityConfig()
    cfg3 = load_exp003_config(Path(cfg.exp003_config))
    cfg4 = load_exp004_config(Path(cfg.exp004_config))
    cfg5 = load_exp005_config(Path(cfg.exp005_config))
    processed = data / "processed"
    out_dir = data / "experiments" / ("exp008_dryrun" if dry_run else "exp008")
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    params = modal_params(pd.read_csv(Path("reports/experiments/exp004/tables/fold_info.csv")))
    if dry_run:
        workouts, fold = None, 0  # training split only; CV fold 0 stands in for the test athletes
    else:
        log.warning("OPENING THE HELD-OUT TEST SET (Exp 008, one time)")
        workouts, fold = load_with_test(processed, cfg.test_fold), cfg.test_fold
    sh = build_shared(processed, data / "interim" / "hr_sequences", cfg4, cfg3, elig, cfg1, workouts)
    cohort = build_cohort(sh, cfg5, elig)
    res = evaluate(fold, sh, cohort, cfg, cfg3, cfg4, elig, params, cache)
    v2, e5 = res["out"]["v2"], res["out"]["e5"]
    v2.to_parquet(out_dir / "target_metrics_v2.parquet", index=False)
    e5.to_parquet(out_dir / "target_metrics_e5.parquet", index=False)
    a = analyse(v2, e5, res, cfg, processed)
    manifest = {"experiment": "008", "dry_run": dry_run, "filter_version": FILTER_VERSION, "git_commit": _git_commit(),
                "config": asdict(cfg), "torch": torch.__version__, "python": platform.python_version(),
                "v2_targets": len(v2), "e5_targets": len(e5), "seconds": round(time.time() - started, 1)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    if dry_run:
        log.info("dry run (training data, fold 0 as stand-in test set)\n%s\n%s\n%s", a["primary"].T.to_string(),
                 a["main"][["model", "athlete_mean_mae"]].to_string(), a["stops"].to_string())
        return manifest
    tables, figures = report_dir / "tables", report_dir / "figures"
    for d in (tables, figures):
        d.mkdir(parents=True, exist_ok=True)
    for name, frame in a.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    render_all(a, manifest, report_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 008: one-time held-out test-set evaluation")
    parser.add_argument("--config", type=Path, default=Path("configs/exp008.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp008"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="training data only: CV fold 0 stands in for the test set")
    mode.add_argument("--open-test-set", action="store_true", help="the one-time test-set evaluation")
    mode.add_argument("--render-only", action="store_true", help="rebuild summary.md and figures from saved tables")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.render_only:
        a = {n: pd.read_csv(args.report_dir / "tables" / f"{n}.csv") for n in TABLES}
        render_all(a, json.loads((args.data_dir / "experiments" / "exp008" / "manifest.json").read_text()), args.report_dir)
        return
    if args.open_test_set:
        if not preregistration_committed():
            raise SystemExit("commit configs/exp008.json and src/fitrec/hr/exp008.py unchanged before opening the test set")
        if (args.data_dir / "experiments" / "exp008" / "manifest.json").exists():
            raise SystemExit("the test set has already been evaluated once (data/experiments/exp008/manifest.json)")
    run(args.data_dir, args.report_dir, cfg, args.dry_run)


if __name__ == "__main__":
    main()
