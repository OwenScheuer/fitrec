"""Experiment 010: approach A baselines for VO2 peak from demographics and submaximal HR-speed.

Pre-registered in `docs/phase2/exp010_preregistration.md` and `configs/exp010.json`; refuses to
run unless those files and this code are committed unchanged. Uses Málaga development folds
0-4 from Exp 009 only. The Málaga internal test set and TCD stay sealed: sealed tests are
dropped before any breath is kept, the gas columns are never parsed, and TCD is never opened.

Run with `python -m fitrec.vo2.exp010`.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import SEALED, load_config as load_phase2_config, sha256, verify_raw
from .features import FEATURES, acsm_estimate, load_dev_breaths, window_features

log = logging.getLogger("fitrec.exp010")

PREREGISTERED = ("configs/exp010.json", "docs/phase2/exp010_preregistration.md", "src/fitrec/vo2/data.py",
                 "src/fitrec/vo2/features.py", "src/fitrec/vo2/exp010.py", "tests/test_vo2_exp010.py")
MODELS = ["mean", "mass_only", "acsm", "acsm_cal", "ridge_D", "ridge_S", "ridge_DS", "gbm_DS"]
# Assumption check on the ACSM running equation (descriptive): only breaths at >= 8 km/h.
CHECK_MODELS = ["acsm_8kmh", "acsm_cal_8kmh"]
SECONDARY = [("ridge_DS", "acsm_cal"), ("gbm_DS", "ridge_DS"), ("ridge_S", "ridge_D"), ("acsm", "mean")]
UNITS = {"vo2peak_rel": "mL/kg/min", "vo2peak_abs": "L/min"}


@dataclass(frozen=True)
class Exp010Config:
    seed: int
    bootstrap_reps: int
    folds: tuple
    targets: tuple
    primary_target: str
    primary_comparison: tuple
    demographics: tuple
    submaximal: tuple
    hr_start_breaths: int
    acsm_reference: str
    acsm_grade: float
    acsm_min_speed_kmh: float
    acsm_check_speed_kmh: float
    acsm_plausible: tuple
    ridge_alphas: tuple
    inner_folds: int
    inner_scoring: str
    gbm: dict
    selection_margin_rel: float
    selection_order: tuple
    sensitivity_cutoffs: tuple
    sensitivity_min_running_seconds: float


def load_config(path: Path) -> Exp010Config:
    raw = json.loads(Path(path).read_text())["experiment"]
    names = {f.name for f in fields(Exp010Config)}
    if set(raw) != names:
        raise ValueError(f"settings differ from Exp010Config: {sorted(set(raw) ^ names)}")
    return Exp010Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def preregistration_committed() -> bool:
    for path in PREREGISTERED:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0
        if not (tracked and clean):
            return False
    return True


# ---------------------------------------------------------------- data


def dev_cohort(tests: pd.DataFrame, splits: pd.DataFrame, folds: tuple) -> pd.DataFrame:
    """Eligible tests of participants in the development folds; sealed participants removed."""
    keep = splits[splits["split"].isin([str(f) for f in folds])]
    assert not keep["split"].eq(SEALED).any()
    dev = tests[tests["exclusion"].isna()].merge(keep[["ID", "split"]], on="ID", how="inner")
    return dev.assign(fold=dev["split"].astype(int)).drop(columns="split").reset_index(drop=True)


def feature_table(dev: pd.DataFrame, breaths: dict, cfg: Exp010Config, p2) -> pd.DataFrame:
    """One row per development test: D, S at the main and sensitivity cutoffs, and ACSM estimates."""
    shares = {"": p2.cutoff_share, **{f"@{round(s * 100)}": s for s in cfg.sensitivity_cutoffs}}
    rows = []
    for t in dev.itertuples(index=False):
        g = breaths[t.ID_test]
        row = {"ID_test": t.ID_test}
        for suffix, share in shares.items():
            f = window_features(g, t.age, share, p2.hr_smooth_breaths, p2.running_speed_kmh, cfg.hr_start_breaths,
                                p2.ramp_step_kmh)
            row.update({f"{k}{suffix}": v for k, v in f.items()})
            row[f"acsm_rel{suffix}"] = acsm_estimate(g, t.age, share, p2.hr_smooth_breaths, cfg.acsm_min_speed_kmh,
                                                     cfg.acsm_grade, cfg.acsm_plausible)
        row["acsm_rel_8kmh"] = acsm_estimate(g, t.age, p2.cutoff_share, p2.hr_smooth_breaths, cfg.acsm_check_speed_kmh,
                                             cfg.acsm_grade, cfg.acsm_plausible)
        rows.append(row)
    feats = pd.DataFrame(rows)
    dev = dev.rename(columns={"cutoff_time": "cutoff_time_exp009", "running_seconds": "running_seconds_exp009"})
    out = dev.merge(feats, on="ID_test", validate="one_to_one")
    out["sex_female"] = out["sex"].eq("F").astype(float)
    return out


def with_cutoff(frame: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """The frame with S and ACSM columns taken from one sensitivity cutoff."""
    cols = FEATURES + ["acsm_rel", "running_seconds", "cutoff_time"]
    return frame.drop(columns=cols).rename(columns={f"{c}{suffix}": c for c in cols})


# ---------------------------------------------------------------- models


def _acsm(frame: pd.DataFrame, target: str, column: str = "acsm_rel") -> np.ndarray:
    est = frame[column].to_numpy(dtype=float)
    return est if target == "vo2peak_rel" else est * frame["weight"].to_numpy() / 1000.0


def _imputed(model):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), model)


def fit_predict(name: str, tr: pd.DataFrame, te: pd.DataFrame, target: str, cfg: Exp010Config):
    """Out-of-fold predictions for one model; also the fitted estimator (None if nothing is fitted)."""
    y = tr[target].to_numpy()
    D, S = list(cfg.demographics), list(cfg.submaximal)
    if name == "mean":
        return np.full(len(te), y.mean()), None
    if name == "mass_only":
        m = LinearRegression().fit(tr[["weight"]], y)
        return m.predict(te[["weight"]]), m
    if name in ("acsm", "acsm_8kmh"):
        est = _acsm(te, target, "acsm_rel" if name == "acsm" else "acsm_rel_8kmh")
        return np.where(np.isfinite(est), est, y.mean()), None  # failed estimate: training mean
    if name in ("acsm_cal", "acsm_cal_8kmh"):
        col = "acsm_rel" if name == "acsm_cal" else "acsm_rel_8kmh"
        m = _imputed(LinearRegression()).fit(_acsm(tr, target, col)[:, None], y)
        return m.predict(_acsm(te, target, col)[:, None]), m
    cols = {"ridge_D": D, "ridge_S": S, "ridge_DS": D + S, "gbm_DS": D + S}[name]
    if name == "gbm_DS":
        m = _imputed(HistGradientBoostingRegressor(**cfg.gbm, early_stopping=False, random_state=cfg.seed))
        return m.fit(tr[cols], y).predict(te[cols]), m
    inner = list(GroupKFold(n_splits=cfg.inner_folds).split(tr[cols], y, groups=tr["ID"]))
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge())
    m = GridSearchCV(pipe, {"ridge__alpha": list(cfg.ridge_alphas)}, cv=inner, scoring=cfg.inner_scoring).fit(tr[cols], y)
    return m.predict(te[cols]), m


def cross_validate(frame: pd.DataFrame, cfg: Exp010Config, models: list[str], targets) -> tuple[pd.DataFrame, list]:
    """Each test predicted once by models trained on the other folds. Returns long predictions
    and ridge coefficients per outer fold."""
    preds, coefs = [], []
    for fold in sorted(frame["fold"].unique()):
        tr, te = frame[frame["fold"] != fold], frame[frame["fold"] == fold]
        assert not set(tr["ID"]) & set(te["ID"]), "participant in both training and evaluation folds"
        for target in targets:
            for name in models:
                p, m = fit_predict(name, tr, te, target, cfg)
                preds.append(pd.DataFrame({"ID": te["ID"].to_numpy(), "ID_test": te["ID_test"].to_numpy(), "fold": fold,
                                           "target": target, "model": name, "pred": p, "label": te[target].to_numpy()}))
                if name.startswith("ridge_"):
                    best = m.best_estimator_
                    names = best[:-1].get_feature_names_out()
                    coefs.append({"fold": fold, "target": target, "model": name, "alpha": m.best_params_["ridge__alpha"],
                                  **dict(zip(names, best[-1].coef_))})
    return pd.concat(preds, ignore_index=True), coefs


# ---------------------------------------------------------------- metrics


def participant_sums(pr: pd.DataFrame) -> pd.DataFrame:
    """Per participant and model: each participant has total weight 1 split over their tests."""
    d = pr.assign(e=pr["pred"] - pr["label"])
    d["w"] = 1.0 / d.groupby(["target", "model", "ID"])["ID"].transform("size")
    d = d.assign(ae=d["w"] * d["e"].abs(), se=d["w"] * d["e"] ** 2, sy=d["w"] * d["label"], syy=d["w"] * d["label"] ** 2,
                 sp=d["w"] * d["pred"], spp=d["w"] * d["pred"] ** 2, spy=d["w"] * d["pred"] * d["label"], sb=d["w"] * d["e"])
    return d.groupby(["target", "model", "ID"])[["ae", "se", "sy", "syy", "sp", "spp", "spy", "sb"]].sum()


def _stats(C: np.ndarray, s: pd.DataFrame) -> dict:
    """Metrics for each row of participant counts C (resamples x participants)."""
    n = C.sum(axis=1)
    m = {k: C @ s[k].to_numpy() / n for k in s.columns}
    var_y, var_p = m["syy"] - m["sy"] ** 2, m["spp"] - m["sp"] ** 2
    cov = m["spy"] - m["sp"] * m["sy"]
    return {"mae": m["ae"], "rmse": np.sqrt(m["se"]), "r2": 1 - m["se"] / var_y, "cal_slope": cov / var_p, "bias": m["sb"]}


def bootstrap_counts(n: int, reps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(reps)]).astype(float)


def summarize(pr: pd.DataFrame, cfg: Exp010Config, pairs: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model metrics with participant-bootstrap intervals, and paired MAE differences."""
    sums = participant_sums(pr)
    ids = sorted(pr["ID"].unique())
    C = bootstrap_counts(len(ids), cfg.bootstrap_reps, cfg.seed)
    one = np.ones((1, len(ids)))
    rows, boot = [], {}
    for (target, model), s in sums.groupby(level=["target", "model"]):
        s = s.droplevel(["target", "model"]).reindex(ids)
        point, b = _stats(one, s), _stats(C, s)
        boot[target, model] = b["mae"]
        row = {"target": target, "model": model, "participants": len(ids), "tests": int((pr["target"].eq(target) & pr["model"].eq(model)).sum())}
        for k in point:
            row[k] = float(point[k][0])
            row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(b[k], [2.5, 97.5])
        rows.append(row)
    diffs = []
    for target in pr["target"].unique():
        for a, c in pairs:
            if (target, a) not in boot or (target, c) not in boot:
                continue
            point = float(sums.loc[(target, a), "ae"].mean() - sums.loc[(target, c), "ae"].mean())
            d = boot[target, a] - boot[target, c]
            lo, hi = np.percentile(d, [2.5, 97.5])
            diffs.append({"target": target, "model": a, "versus": c, "mae_diff": point, "lo": lo, "hi": hi,
                          "verdict": "supported" if hi < 0 else "reversed" if lo > 0 else "not supported"})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def fold_mae(pr: pd.DataFrame) -> pd.DataFrame:
    per = pr.assign(ae=(pr["pred"] - pr["label"]).abs()).groupby(["target", "model", "fold", "ID"])["ae"].mean()
    f = per.groupby(level=["target", "model", "fold"]).mean().unstack("fold")
    f.columns = [f"fold_{c}" for c in f.columns]
    return f.assign(sd=f.std(axis=1)).reset_index()


def bland_altman(pr: pd.DataFrame, first: set) -> pd.DataFrame:
    d = pr[pr["ID_test"].isin(first)].assign(e=lambda x: x["pred"] - x["label"])
    g = d.groupby(["target", "model"])["e"]
    out = pd.DataFrame({"n": g.size(), "bias": g.mean(), "sd": g.std()})
    return out.assign(loa_lo=out["bias"] - 1.96 * out["sd"], loa_hi=out["bias"] + 1.96 * out["sd"]).reset_index()


def subgroups(pr: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Participant-level MAE and mean signed error (prediction - label) by subgroup."""
    first = frame.sort_values("test_number").drop_duplicates("ID").set_index("ID")
    groups = pd.DataFrame({
        "sex": first["sex"],
        "age_band": pd.cut(first["age"], [0, 30, 45, 200], right=False, labels=["18-29", "30-44", "45+"]).astype(str),
        "protocol": first["protocol"],
    })
    per = pr.assign(e=pr["pred"] - pr["label"]).groupby(["target", "model", "ID"]).agg(
        ae=("e", lambda e: e.abs().mean()), se=("e", "mean"), label=("label", "mean")).reset_index()
    per["label_tertile"] = per.groupby(["target", "model"])["label"].transform(
        lambda s: pd.qcut(s, 3, labels=["low", "middle", "high"]).astype(str))
    per = per.merge(groups, left_on="ID", right_index=True)
    out = []
    for by in ["sex", "age_band", "protocol", "label_tertile"]:
        g = per.groupby(["target", "model", by]).agg(participants=("ID", "size"), mae=("ae", "mean"), mean_error=("se", "mean"))
        out.append(g.reset_index().rename(columns={by: "group"}).assign(by=by))
    return pd.concat(out, ignore_index=True)[["target", "model", "by", "group", "participants", "mae", "mean_error"]]


def select_model(metrics: pd.DataFrame, cfg: Exp010Config) -> tuple[str, pd.DataFrame]:
    m = metrics[metrics["target"].eq(cfg.primary_target)].set_index("model").loc[list(cfg.selection_order), ["mae"]]
    best = m["mae"].min()
    m["within_margin"] = m["mae"] <= best + cfg.selection_margin_rel
    return str(m.index[m["within_margin"]][0]), m.reset_index()


# ---------------------------------------------------------------- run


def run(cfg_path: Path, p2_path: Path, exp009_dir: Path, raw_dir: Path, out_dir: Path, report_dir: Path) -> dict:
    cfg = load_config(cfg_path)
    p2, expected = load_phase2_config(p2_path)
    verify_raw(raw_dir, {k: v for k, v in expected.items() if k.startswith("malaga/")})  # TCD is not opened
    t0 = time.time()
    tests = pd.read_parquet(exp009_dir / "malaga_tests.parquet")
    splits = pd.read_parquet(exp009_dir / "malaga_splits.parquet")
    dev = dev_cohort(tests, splits, cfg.folds)
    breaths = load_dev_breaths(raw_dir, set(dev["ID_test"]), p2.hr_range)
    assert set(breaths) == set(dev["ID_test"])
    frame = feature_table(dev, breaths, cfg, p2)
    # The causal cutoff and window must reproduce Exp 009's frozen ones exactly.
    np.testing.assert_array_equal(frame["cutoff_time"], frame["cutoff_time_exp009"])
    np.testing.assert_allclose(frame["running_seconds"], frame["running_seconds_exp009"])
    for s in cfg.sensitivity_cutoffs:  # a lower threshold is always reached no later
        assert (frame[f"cutoff_time@{round(s * 100)}"] <= frame["cutoff_time"]).all()

    labels = pd.read_parquet(exp009_dir / "malaga_dev_labels.parquet")
    assert set(labels["ID_test"]) == set(frame["ID_test"]), "labels must cover exactly the development tests"
    frame = frame.merge(labels.drop(columns="ID"), on="ID_test", validate="one_to_one")
    frame["maximal"] = frame["rer_criterion"] & frame["hr_criterion"]
    log.info("%d tests, %d participants; features computed", len(frame), frame["ID"].nunique())

    models = MODELS + CHECK_MODELS
    pr, coefs = cross_validate(frame, cfg, models, cfg.targets)
    pairs = [tuple(cfg.primary_comparison)] + SECONDARY + [("acsm_8kmh", "acsm"), ("acsm_cal_8kmh", "acsm_cal")]
    metrics, diffs = summarize(pr, cfg, pairs)
    first = set(frame.sort_values("test_number").drop_duplicates("ID")["ID_test"])
    chosen, selection = select_model(metrics, cfg)

    consistency = pr[pr["target"].eq("vo2peak_abs")].merge(frame[["ID_test", "weight", "vo2peak_rel"]], on="ID_test")
    consistency = consistency.assign(pred=consistency["pred"] * 1000 / consistency["weight"], label=consistency["vo2peak_rel"],
                                     target="abs_as_rel")
    cons_metrics, _ = summarize(consistency[pr.columns], cfg, [])

    sens = sensitivity(frame, cfg)
    missing = frame[FEATURES + ["acsm_rel", "acsm_rel_8kmh"]].isna().mean().rename("missing_share").rename_axis("feature").reset_index()
    coef = pd.DataFrame(coefs)

    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_dir / "features.parquet", index=False)
    pr.to_parquet(out_dir / "predictions.parquet", index=False)
    tables = report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out = {"metrics": metrics, "differences": diffs, "fold_mae": fold_mae(pr), "bland_altman": bland_altman(pr, first),
           "subgroups": subgroups(pr, frame), "selection": selection, "abs_as_rel": cons_metrics, "sensitivity": sens,
           "missingness": missing, "ridge_coefficients": coef, "features": describe_features(frame)}
    for name, df in out.items():
        df.to_csv(tables / f"{name}.csv", index=False, float_format="%.4f")
    figure(pr, report_dir / "figures")

    manifest = {
        "experiment": "010", "git_commit": _git_commit(), "config": asdict(cfg), "phase2_config": asdict(p2),
        "raw_sha256": {k: v for k, v in expected.items() if k.startswith("malaga/")},
        "inputs_sha256": {p.name: sha256(p) for p in sorted(exp009_dir.glob("malaga_*.parquet"))},
        "outputs_sha256": {p.name: sha256(p) for p in sorted(out_dir.glob("*.parquet"))},
        "tests": len(frame), "participants": int(frame["ID"].nunique()), "chosen_model": chosen,
        "python": platform.python_version(), "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(render(out, frame, chosen, cfg, manifest))
    return manifest


def sensitivity(frame: pd.DataFrame, cfg: Exp010Config) -> pd.DataFrame:
    """Pre-registered descriptive re-runs: earlier cutoffs on a common subset, maximal tests,
    first test per participant, and each protocol."""
    low = round(min(cfg.sensitivity_cutoffs) * 100)
    common = frame[frame[f"running_seconds@{low}"] >= cfg.sensitivity_min_running_seconds]
    scenarios = {"cutoff 85% (common subset)": common}
    for s in sorted(cfg.sensitivity_cutoffs, reverse=True):
        scenarios[f"cutoff {round(s * 100)}% (common subset)"] = with_cutoff(common, f"@{round(s * 100)}")
    scenarios["maximal tests only"] = frame[frame["maximal"]]
    scenarios["first test per participant"] = frame.sort_values("test_number").drop_duplicates("ID")
    for proto in ["ramp", "step"]:
        scenarios[f"{proto} protocol"] = frame[frame["protocol"].eq(proto)]
    rows = []
    for name, df in scenarios.items():
        pr, _ = cross_validate(df.reset_index(drop=True), cfg, MODELS, cfg.targets)
        metrics, diffs = summarize(pr, cfg, [tuple(cfg.primary_comparison)])
        for target in cfg.targets:
            m = metrics[metrics["target"].eq(target)].set_index("model")["mae"]
            d = diffs[diffs["target"].eq(target)].iloc[0]
            rows.append({"scenario": name, "target": target, "tests": len(df), "participants": df["ID"].nunique(),
                         **{f"mae_{k}": m[k] for k in MODELS}, "ds_minus_d": d["mae_diff"], "lo": d["lo"], "hi": d["hi"],
                         "verdict": d["verdict"]})
        log.info("sensitivity: %s done", name)
    return pd.DataFrame(rows)


def describe_features(frame: pd.DataFrame) -> pd.DataFrame:
    cols = list(FEATURES) + ["acsm_rel", "acsm_rel_8kmh", "running_seconds", "age", "weight", "height", "sex_female",
                             "vo2peak_rel", "vo2peak_abs"]
    d = frame[cols].describe(percentiles=[0.1, 0.5, 0.9]).T
    return d.reset_index(names="variable")


def figure(pr: pd.DataFrame, fig_dir: Path) -> None:
    """Mean prediction against mean measured VO2 peak by decile of the measured value (aggregate only)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    d = pr[pr["target"].eq("vo2peak_rel")]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for model, style in [("mean", ":"), ("acsm_cal", "--"), ("ridge_D", "-"), ("ridge_DS", "-")]:
        m = d[d["model"].eq(model)].copy()
        m["decile"] = pd.qcut(m["label"], 10, labels=False)
        g = m.groupby("decile")[["label", "pred"]].mean()
        ax.plot(g["label"], g["pred"], style, marker="o", ms=3, label=model)
    lim = [d["label"].quantile(0.02), d["label"].quantile(0.98)]
    ax.plot(lim, lim, color="grey", lw=0.8)
    ax.set_xlabel("Measured VO2 peak, decile mean (mL/kg/min)")
    ax.set_ylabel("Predicted, decile mean (mL/kg/min)")
    ax.set_title("Exp 010: calibration by decile (development folds)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration_deciles.png", dpi=150)
    plt.close(fig)


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _table(df: pd.DataFrame, digits: int = 2) -> str:
    def fmt(v):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n| " + " | ".join("---" for _ in df.columns) + " |\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def _metric_table(metrics: pd.DataFrame, target: str, models: list[str]) -> pd.DataFrame:
    m = metrics[metrics["target"].eq(target)].set_index("model").loc[models]
    ci = lambda k, d=2: [f"{v:.{d}f} ({lo:.{d}f} to {hi:.{d}f})" for v, lo, hi in zip(m[k], m[f"{k}_lo"], m[f"{k}_hi"])]
    return pd.DataFrame({"model": models, "MAE (95% CI)": ci("mae"), "RMSE": ci("rmse"), "R²": ci("r2"),
                         "calibration slope": ci("cal_slope"), "mean error": [f"{v:.2f}" for v in m["bias"]]})


def render(out: dict, frame: pd.DataFrame, chosen: str, cfg: Exp010Config, manifest: dict) -> str:
    diffs = out["differences"]
    prim = diffs[(diffs["target"].eq(cfg.primary_target)) & diffs["model"].eq(cfg.primary_comparison[0])
                 & diffs["versus"].eq(cfg.primary_comparison[1])].iloc[0]
    dtab = diffs.assign(**{"MAE difference (95% CI)": [f"{a:+.3f} ({lo:+.3f} to {hi:+.3f})" for a, lo, hi in
                                                       zip(diffs["mae_diff"], diffs["lo"], diffs["hi"])]})
    dtab = dtab[["target", "model", "versus", "MAE difference (95% CI)", "verdict"]]
    ba = out["bland_altman"]
    sens = out["sensitivity"]
    sens_t = sens.assign(**{"ridge_DS - ridge_D (95% CI)": [f"{a:+.2f} ({lo:+.2f} to {hi:+.2f})" for a, lo, hi in
                                                          zip(sens["ds_minus_d"], sens["lo"], sens["hi"])]})
    sens_t = sens_t[["scenario", "target", "tests", "participants", "mae_mean", "mae_acsm_cal", "mae_ridge_D", "mae_ridge_DS",
                     "mae_gbm_DS", "ridge_DS - ridge_D (95% CI)"]]
    sub = out["subgroups"]
    sub_t = sub[sub["target"].eq(cfg.primary_target) & sub["model"].isin(["ridge_D", "ridge_DS"])].pivot_table(
        index=["by", "group"], columns="model", values=["participants", "mae", "mean_error"]).reset_index()
    sub_t.columns = [" ".join(c).strip() if isinstance(c, tuple) else c for c in sub_t.columns]
    sub_t = sub_t[["by", "group", "participants ridge_D", "mae ridge_D", "mae ridge_DS", "mean_error ridge_D", "mean_error ridge_DS"]]
    sub_t = sub_t.rename(columns={"participants ridge_D": "participants"}).astype({"participants": int})
    coef = out["ridge_coefficients"]
    coef_t = coef[coef["target"].eq(cfg.primary_target)].drop(columns=["fold", "target"]).groupby("model").mean().reset_index()
    rel, ab = "vo2peak_rel", "vo2peak_abs"
    return f"""# Experiment 010: approach A baselines for VO2 peak

Pre-registered in `docs/phase2/exp010_preregistration.md` and `configs/exp010.json`; run at
commit `{manifest['git_commit']}`. Málaga development folds 0-4 only: {manifest['tests']} tests from
{manifest['participants']} participants. The Málaga internal test set and TCD were not opened.

The label is **measured VO2 peak** (gas analysis, highest 10-breath mean), not VO2 max: only
{frame['maximal'].mean():.0%} of these tests meet both maximality criteria.

## Primary result (pre-registered, relative VO2 peak)

`ridge_DS` − `ridge_D`, participant-mean MAE: **{prim['mae_diff']:+.3f} mL/kg/min** (95% participant
bootstrap interval {prim['lo']:+.3f} to {prim['hi']:+.3f}). Verdict: **{prim['verdict']}**.

## Relative VO2 peak (mL/kg/min, primary)

{_table(_metric_table(out['metrics'], rel, MODELS + CHECK_MODELS))}

## Absolute VO2 peak (L/min, secondary)

{_table(_metric_table(out['metrics'], ab, MODELS + CHECK_MODELS))}

Absolute predictions divided by body mass, scored against relative VO2 peak (consistency check):

{_table(_metric_table(out['abs_as_rel'], 'abs_as_rel', ['mass_only', 'acsm_cal', 'ridge_D', 'ridge_DS', 'gbm_DS']))}

## Paired differences (participant-mean MAE; negative = first model better)

The first row is the primary test. All others are secondary and descriptive; the last two
check the ACSM running-equation assumption (breaths at >= 8 km/h only).

{_table(dtab)}

## Model carried to the sealed evaluation (Exp 013)

Simplest of {', '.join(cfg.selection_order)} within {cfg.selection_margin_rel} mL/kg/min of the lowest
development MAE: **{chosen}**.

{_table(out['selection'])}

## Spread across folds (participant-mean MAE)

{_table(out['fold_mae'])}

## Bland-Altman (first test per participant; prediction − measured)

{_table(ba)}

## Subgroups (relative, descriptive)

{_table(sub_t)}

## Sensitivity analyses (pre-registered, descriptive; participant-mean MAE)

{_table(sens_t)}

## Ridge coefficients (standardised inputs, relative target, mean of 5 outer folds)

{_table(coef_t, 3)}

## Inputs

Missing share per feature (main cutoff):

{_table(out['missingness'], 3)}

{_table(out['features'])}

Participant-level features and predictions: `data/phase2/exp010/` (git-ignored); hashes in its
`manifest.json`. Figure: `figures/calibration_deciles.png`.

Run: `python -m fitrec.vo2.exp010` ({manifest['seconds']:.0f} s).
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/exp010.json"))
    ap.add_argument("--phase2-config", type=Path, default=Path("configs/exp009.json"))
    ap.add_argument("--exp009-dir", type=Path, default=Path("data/phase2/exp009"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/phase2"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/phase2/exp010"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp010"))
    ap.add_argument("--allow-uncommitted", action="store_true", help="debug only: skip the pre-registration check")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not args.allow_uncommitted and not preregistration_committed():
        raise SystemExit("commit the Exp 010 pre-registration, code and tests unchanged before running")
    manifest = run(args.config, args.phase2_config, args.exp009_dir, args.raw_dir, args.out_dir, args.report_dir)
    log.info("done in %.0f s; carried forward: %s", manifest["seconds"], manifest["chosen_model"])


if __name__ == "__main__":
    main()
