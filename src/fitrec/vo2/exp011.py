"""Experiment 011: a FitRec-learned prior on the HR-speed curve for estimates from little running.

Pre-registered in `docs/phase2/exp011_preregistration.md` and `configs/exp011.json`; refuses to
run unless those files and this code are committed unchanged. Málaga development folds 0-4
only (sealed tests dropped as the breath file is parsed, gas columns never parsed, TCD never
opened) and FitRec training-split runs only (Phase 1's loader stops on any test athlete).

Run with `python -m fitrec.vo2.exp011`.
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
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import exp010
from .curve import (Prior, budget_s_features, fitrec_prior, flat_defined, malaga_bins, update, v85, window_end)
from .data import load_config as load_phase2_config, sha256, verify_raw
from .features import FEATURES, causal_cutoff, load_dev_breaths

log = logging.getLogger("fitrec.exp011")

PREREGISTERED = ("configs/exp011.json", "docs/phase2/exp011_preregistration.md", "src/fitrec/vo2/data.py",
                 "src/fitrec/vo2/features.py", "src/fitrec/vo2/curve.py", "src/fitrec/vo2/exp010.py",
                 "src/fitrec/vo2/exp011.py", "tests/test_vo2_exp011.py", "src/fitrec/hr/features.py",
                 "src/fitrec/hr/experiment.py")
ARMS = ["pooled", "flat", "fitrec", "lab"]
CURVE = ["a_hat", "b_hat", "v85_hat"]


@dataclass(frozen=True)
class Exp011Config:
    seed: int
    bootstrap_reps: int
    folds: tuple
    targets: tuple
    primary_target: str
    primary_budget_s: int
    budgets_s: tuple
    primary_comparison: tuple
    demographics: tuple
    curve_features: tuple
    running_speed_kmh: float
    bin_seconds: float
    min_hr_per_bin: int
    min_bins_flat: int
    flat_min_speed_span_kmh: float
    v85_share: float
    v85_plausible_kmh: tuple
    clip_quantiles: tuple
    tau_grid_s: tuple
    prior_fitrec_split: str
    prior_speed_kmh: tuple
    prior_max_abs_grade: float
    prior_grade_tau_s: float
    prior_skip_seconds: float
    prior_bin_seconds: float
    prior_min_samples_per_bin: int
    prior_min_bins: int
    prior_min_speed_sd_kmh: float
    prior_candidate_runs: int
    prior_runs_per_athlete: int
    ridge_alphas: tuple
    inner_folds: int
    inner_scoring: str
    posterior_draws: int
    interval_levels: tuple
    coverage_tolerance: float


def load_config(path: Path) -> Exp011Config:
    raw = json.loads(Path(path).read_text())["experiment"]
    names = {f.name for f in fields(Exp011Config)}
    if set(raw) != names:
        raise ValueError(f"settings differ from Exp011Config: {sorted(set(raw) ^ names)}")
    return Exp011Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def preregistration_committed() -> bool:
    for path in PREREGISTERED:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0
        if not (tracked and clean):
            return False
    return True


def budget_name(b) -> str:
    return "full" if b == "full" else f"{int(b)}s"


# ---------------------------------------------------------------- Málaga windows


def malaga_windows(frame: pd.DataFrame, breaths: dict, cfg: Exp011Config, p2, tau: float) -> tuple[pd.DataFrame, dict]:
    """Per test and budget: window end, capping, budget S features and the binned curve data.

    Returns a table (one row per test x budget) and the bins keyed by (ID_test, budget)."""
    rows, bins = [], {}
    for t in frame.itertuples(index=False):
        g = breaths[t.ID_test]
        cut = causal_cutoff(g, t.age, p2.cutoff_share, p2.hr_smooth_breaths)
        for b in cfg.budgets_s:
            end, capped = window_end(g, cut, b, cfg.running_speed_kmh)
            bn = malaga_bins(g, end, tau, cfg.running_speed_kmh, cfg.bin_seconds, cfg.min_hr_per_bin)
            bins[t.ID_test, budget_name(b)] = (bn["v"].to_numpy(), bn["hr"].to_numpy())
            s = ({f: getattr(t, f) for f in FEATURES} if b == "full" else
                 budget_s_features(g, end, p2.running_speed_kmh, 10, p2.ramp_step_kmh))
            rows.append({"ID_test": t.ID_test, "budget": budget_name(b), "end_row": end, "capped": capped,
                         "window_s": float(g["time"].iloc[end - 1] - g["time"].iloc[0]) if end else 0.0,
                         "bins": len(bn), "v_min": bn["v"].min() if len(bn) else np.nan,
                         "v_max": bn["v"].max() if len(bn) else np.nan,
                         "flat_defined": flat_defined(bn, cfg.min_bins_flat, cfg.flat_min_speed_span_kmh),
                         **{f"s_{k}": v for k, v in s.items()}})
    return pd.DataFrame(rows), bins


# ---------------------------------------------------------------- per-fold quantities


def lab_quantities(train: pd.DataFrame, windows: pd.DataFrame, bins: dict) -> tuple[float, np.ndarray]:
    """sigma and the lab-centred prior mean from training-fold participants' full-window OLS
    curves (no label used). Each participant has weight 1 split over their tests."""
    full = windows[windows["budget"].eq("full") & windows["flat_defined"]].set_index("ID_test")
    ids = train.loc[train["ID_test"].isin(full.index), ["ID", "ID_test"]]
    w = 1.0 / ids.groupby("ID")["ID"].transform("size").to_numpy()
    betas, s2 = [], []
    for tid in ids["ID_test"]:
        v, hr = bins[tid, "full"]
        X = np.column_stack([np.ones(len(v)), v])
        beta, *_ = np.linalg.lstsq(X, hr, rcond=None)
        betas.append(beta)
        s2.append(float(np.sum((hr - X @ beta) ** 2) / (len(v) - 2)) if len(v) > 2 else np.nan)
    betas, s2 = np.array(betas), np.array(s2)
    ok = np.isfinite(s2)
    sigma = float(np.sqrt(np.sum(w[ok] * s2[ok]) / np.sum(w[ok])))
    return sigma, (w @ betas) / w.sum()


def posteriors(frame: pd.DataFrame, windows: pd.DataFrame, bins: dict, budget: str, arm: str, sigma: float,
               prior: Prior | None, defined: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean (n, 2) and covariance (n, 2, 2) of (a, b) for every test in `frame`."""
    n = len(frame)
    m, V = np.full((n, 2), np.nan), np.full((n, 2, 2), np.nan)
    for i, tid in enumerate(frame["ID_test"]):
        if arm == "pooled":
            m[i], V[i] = prior.mu, prior.cov
            continue
        if arm == "flat" and not defined[tid]:
            continue
        v, hr = bins[tid, budget]
        if len(v) == 0:
            m[i], V[i] = prior.mu, prior.cov  # no data: the posterior is the prior
            continue
        m[i], V[i] = update(v, hr, sigma, None if arm == "flat" else prior)
    return m, V


def curve_features(m: np.ndarray, age: np.ndarray, cfg: Exp011Config) -> pd.DataFrame:
    return pd.DataFrame({"a_hat": m[..., 0], "b_hat": m[..., 1],
                         "v85_hat": v85(m[..., 0], m[..., 1], age, cfg.v85_share, cfg.v85_plausible_kmh)})


def clip_bounds(train_feats: pd.DataFrame, cfg: Exp011Config) -> dict:
    lo, hi = cfg.clip_quantiles
    return {c: (train_feats[c].quantile(lo), train_feats[c].quantile(hi)) for c in ["a_hat", "b_hat"]}


def apply_clip(feats: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    out = feats.copy()
    for c, (lo, hi) in bounds.items():
        out[c] = out[c].clip(lo, hi)
    return out


def fit_ridge(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, cfg: Exp011Config):
    """Exp 010's ridge (median impute + indicator, standardise, inner grouped CV on MSE), and
    the out-of-fold residual variance within the training folds."""
    inner = list(GroupKFold(n_splits=cfg.inner_folds).split(X, y, groups=groups))
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge())
    m = GridSearchCV(pipe, {"ridge__alpha": list(cfg.ridge_alphas)}, cv=inner, scoring=cfg.inner_scoring).fit(X, y)
    oof = cross_val_predict(clone(m.best_estimator_), X, y, cv=inner)
    return m, float(np.mean((y - oof) ** 2))


# ---------------------------------------------------------------- cross-validation


def run_fold(fold: int, frame: pd.DataFrame, windows: pd.DataFrame, bins: dict, fprior: Prior, cfg: Exp011Config,
             rng: np.random.Generator) -> tuple[list, list, dict]:
    tr, te = frame[frame["fold"] != fold].reset_index(drop=True), frame[frame["fold"] == fold].reset_index(drop=True)
    assert not set(tr["ID"]) & set(te["ID"])
    sigma, mu_lab = lab_quantities(tr, windows, bins)
    priors = {"fitrec": fprior, "lab": Prior(mu_lab, fprior.cov), "pooled": fprior, "flat": None}
    D = list(cfg.demographics)
    preds, stability = [], []
    for target in cfg.targets:
        y = tr[target].to_numpy()
        m, _ = fit_ridge(tr[D], y, tr["ID"].to_numpy(), cfg)
        for b in cfg.budgets_s:
            preds.append(_rows(te, fold, target, f"ridge_D@{budget_name(b)}", m.predict(te[D])))
    for b in cfg.budgets_s:
        bn = budget_name(b)
        win = windows[windows["budget"].eq(bn)].set_index("ID_test")
        defined = win["flat_defined"]
        S = [f"s_{k}" for k in FEATURES]
        Xs_tr, Xs_te = tr[D].join(win.loc[tr["ID_test"], S].reset_index(drop=True)), te[D].join(win.loc[te["ID_test"], S].reset_index(drop=True))
        for target in cfg.targets:
            m, _ = fit_ridge(Xs_tr, tr[target].to_numpy(), tr["ID"].to_numpy(), cfg)
            preds.append(_rows(te, fold, target, f"ridge_DS_budget@{bn}", m.predict(Xs_te)))
        for arm in ARMS:
            m_tr, _ = posteriors(tr, windows, bins, bn, arm, sigma, priors[arm], defined)
            m_te, V_te = posteriors(te, windows, bins, bn, arm, sigma, priors[arm], defined)
            f_tr, f_te = curve_features(m_tr, tr["age"].to_numpy(), cfg), curve_features(m_te, te["age"].to_numpy(), cfg)
            bounds = clip_bounds(f_tr, cfg)
            X_tr, X_te = tr[D].join(apply_clip(f_tr, bounds)), te[D].join(apply_clip(f_te, bounds))
            stability.append(_stability(te, win, m_te, f_te, bounds, arm, bn, fold, cfg))
            draws = _draws(m_te, V_te, cfg.posterior_draws, rng)  # (n, draws, 2), shared by both targets
            for target in cfg.targets:
                model, resid_var = fit_ridge(X_tr, tr[target].to_numpy(), tr["ID"].to_numpy(), cfg)
                r = _rows(te, fold, target, f"curve_{arm}@{bn}", model.predict(X_te))
                r = r.assign(**_intervals(model, draws, te, bounds, resid_var, cfg, rng))
                preds.append(r)
        log.info("fold %d budget %s done", fold, bn)
    return preds, stability, {"fold": fold, "sigma": sigma, "mu_lab_a": mu_lab[0], "mu_lab_b": mu_lab[1]}


def _rows(te, fold, target, model, pred) -> pd.DataFrame:
    return pd.DataFrame({"ID": te["ID"].to_numpy(), "ID_test": te["ID_test"].to_numpy(), "fold": fold, "target": target,
                         "model": model, "pred": pred, "label": te[target].to_numpy()})


def _draws(m: np.ndarray, V: np.ndarray, k: int, rng) -> np.ndarray:
    z = rng.standard_normal((len(m), k, 2))
    out = np.full((len(m), k, 2), np.nan)
    for i in range(len(m)):
        if np.isfinite(m[i]).all():
            L = np.linalg.cholesky(V[i] + 1e-12 * np.eye(2))
            out[i] = m[i] + z[i] @ L.T
    return out


def _intervals(model, draws, te, bounds, resid_var, cfg, rng) -> dict:
    """Prediction intervals from posterior draws through the fitted mapping, plus residual noise."""
    n, k, _ = draws.shape
    age = np.repeat(te["age"].to_numpy(), k)
    feats = apply_clip(curve_features(draws.reshape(-1, 2), age, cfg), bounds)
    X = pd.concat([te[list(cfg.demographics)].loc[te.index.repeat(k)].reset_index(drop=True), feats], axis=1)
    sims = model.predict(X).reshape(n, k) + rng.normal(0.0, np.sqrt(resid_var), (n, k))
    out = {}
    for level in cfg.interval_levels:
        q = (1 - level) / 2
        out[f"lo{round(level * 100)}"], out[f"hi{round(level * 100)}"] = np.quantile(sims, [q, 1 - q], axis=1)
    return out


def _stability(te, win, m, f, bounds, arm, bn, fold, cfg) -> pd.DataFrame:
    w = win.loc[te["ID_test"]]
    a, b = m[:, 0], m[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (cfg.v85_share * (208.0 - 0.7 * te["age"].to_numpy()) - a) / b
    lo, hi = cfg.v85_plausible_kmh
    return pd.DataFrame({
        "ID": te["ID"].to_numpy(), "ID_test": te["ID_test"].to_numpy(), "fold": fold, "arm": arm, "budget": bn,
        "estimated": np.isfinite(a), "b_nonpositive": np.isfinite(b) & (b <= 0),
        "above_observed": np.isfinite(raw) & (b > 0) & (raw > w["v_max"].to_numpy()),
        "below_observed": np.isfinite(raw) & (b > 0) & (raw < w["v_min"].to_numpy()),
        "implausible": np.isfinite(raw) & (b > 0) & ((raw < lo) | (raw > hi)),
        "a_clipped": (a < bounds["a_hat"][0]) | (a > bounds["a_hat"][1]),
        "b_clipped": (b < bounds["b_hat"][0]) | (b > bounds["b_hat"][1]),
        "v85_hat": f["v85_hat"].to_numpy(),
    })


# ---------------------------------------------------------------- summaries


def coverage(pr: pd.DataFrame, cfg: Exp011Config) -> pd.DataFrame:
    d = pr.dropna(subset=["lo80"]).copy()
    d["w"] = 1.0 / d.groupby(["target", "model", "ID"])["ID"].transform("size")
    rows = []
    for (target, model), g in d.groupby(["target", "model"]):
        row = {"target": target, "model": model}
        for level in cfg.interval_levels:
            k = round(level * 100)
            inside = (g["label"] >= g[f"lo{k}"]) & (g["label"] <= g[f"hi{k}"])
            row[f"coverage{k}"] = float(np.sum(g["w"] * inside) / g["w"].sum())
            row[f"width{k}_median"] = float((g[f"hi{k}"] - g[f"lo{k}"]).median())
            row[f"within_tolerance{k}"] = abs(row[f"coverage{k}"] - level) <= cfg.coverage_tolerance
        rows.append(row)
    return pd.DataFrame(rows)


def stability_table(st: pd.DataFrame) -> pd.DataFrame:
    g = st.groupby(["arm", "budget"])
    out = g.agg(tests=("ID_test", "size"), not_estimated=("estimated", lambda s: 1 - s.mean()),
                b_nonpositive=("b_nonpositive", "mean"), above_observed=("above_observed", "mean"),
                below_observed=("below_observed", "mean"), implausible=("implausible", "mean"),
                a_clipped=("a_clipped", "mean"), b_clipped=("b_clipped", "mean"),
                v85_missing=("v85_hat", lambda s: s.isna().mean()), v85_median=("v85_hat", "median"))
    return out.reset_index()


def comparisons(cfg: Exp011Config) -> list[tuple]:
    p = budget_name(cfg.primary_budget_s)
    pairs = [(f"{cfg.primary_comparison[0]}@{p}", f"{cfg.primary_comparison[1]}@{p}"),
             (f"curve_fitrec@{p}", f"ridge_D@{p}"), (f"curve_lab@{p}", f"curve_fitrec@{p}"),
             (f"curve_flat@{p}", f"ridge_D@{p}"), (f"curve_pooled@{p}", f"ridge_D@{p}")]
    for b in cfg.budgets_s:
        bn = budget_name(b)
        if bn != p:
            pairs.append((f"curve_fitrec@{bn}", f"curve_flat@{bn}"))
        pairs += [(f"curve_fitrec@{bn}", f"ridge_DS_budget@{bn}"), (f"curve_lab@{bn}", f"curve_flat@{bn}")]
    return pairs


# ---------------------------------------------------------------- run


def run(cfg_path: Path, exp010_cfg_path: Path, p2_path: Path, exp009_dir: Path, raw_dir: Path, processed: Path,
        sequence_dir: Path, out_dir: Path, report_dir: Path, labels_path: Path | None = None) -> dict:
    cfg = load_config(cfg_path)
    cfg10 = exp010.load_config(exp010_cfg_path)
    p2, expected = load_phase2_config(p2_path)
    verify_raw(raw_dir, {k: v for k, v in expected.items() if k.startswith("malaga/")})  # TCD is not opened
    t0 = time.time()

    # 1. FitRec prior and lag, before any Málaga data is read.
    fprior, tau, prior_report = fitrec_prior(processed, sequence_dir, cfg)
    log.info("FitRec prior: tau %.0f s, mu %s, %d runs", tau, np.round(fprior.mu, 2), prior_report["runs"])

    # 2. Málaga development tests, Exp 010's features, windows and bins.
    tests = pd.read_parquet(exp009_dir / "malaga_tests.parquet")
    splits = pd.read_parquet(exp009_dir / "malaga_splits.parquet")
    dev = exp010.dev_cohort(tests, splits, cfg.folds)
    breaths = load_dev_breaths(raw_dir, set(dev["ID_test"]), p2.hr_range)
    frame = exp010.feature_table(dev, breaths, cfg10, p2)
    np.testing.assert_array_equal(frame["cutoff_time"], frame["cutoff_time_exp009"])
    windows, bins = malaga_windows(frame, breaths, cfg, p2, tau)
    labels = pd.read_parquet(labels_path or exp009_dir / "malaga_dev_labels.parquet")
    assert set(labels["ID_test"]) == set(frame["ID_test"])
    frame = frame.merge(labels.drop(columns="ID"), on="ID_test", validate="one_to_one")

    # 3. Cross-validation.
    rng = np.random.default_rng(cfg.seed)
    preds, stab, lab = [], [], []
    for fold in sorted(frame["fold"].unique()):
        p, s, q = run_fold(fold, frame, windows, bins, fprior, cfg, rng)
        preds += p
        stab += s
        lab.append(q)
    pr = pd.concat(preds, ignore_index=True)
    st = pd.concat(stab, ignore_index=True)
    metrics, diffs = exp010.summarize(pr[["ID", "ID_test", "fold", "target", "model", "pred", "label"]], cfg, comparisons(cfg))
    metrics[["model_name", "budget"]] = metrics["model"].str.split("@", expand=True)
    cov = coverage(pr, cfg)
    stability = stability_table(st)
    lab = pd.DataFrame(lab)
    win_summary = windows.groupby("budget").agg(capped=("capped", "mean"), median_window_s=("window_s", "median"),
                                                median_bins=("bins", "median"), flat_defined=("flat_defined", "mean")).reset_index()
    full = windows[windows["budget"].eq("full") & windows["flat_defined"]]
    shift = domain_shift(fprior, lab, full, bins)

    out_dir.mkdir(parents=True, exist_ok=True)
    pr.to_parquet(out_dir / "predictions.parquet", index=False)
    windows.to_parquet(out_dir / "windows.parquet", index=False)
    st.to_parquet(out_dir / "stability.parquet", index=False)
    tables = report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out = {"metrics": metrics, "differences": diffs, "coverage": cov, "stability": stability, "windows": win_summary,
           "lab_fold_quantities": lab, "domain_shift": shift,
           "fitrec_tau": pd.DataFrame({"tau_s": list(prior_report["residual_variance_by_tau"]),
                                       "residual_variance": list(prior_report["residual_variance_by_tau"].values())})}
    for name, df in out.items():
        df.to_csv(tables / f"{name}.csv", index=False, float_format="%.4f")
    (tables / "fitrec_prior.json").write_text(json.dumps(prior_report, indent=2))
    figure(metrics, cfg, report_dir / "figures")

    manifest = {
        "experiment": "011", "git_commit": exp010._git_commit(), "config": asdict(cfg), "tau_s": tau,
        "fitrec_prior": prior_report, "raw_sha256": {k: v for k, v in expected.items() if k.startswith("malaga/")},
        "inputs_sha256": {p.name: sha256(p) for p in sorted(exp009_dir.glob("malaga_*.parquet"))},
        "outputs_sha256": {p.name: sha256(p) for p in sorted(out_dir.glob("*.parquet"))},
        "tests": len(frame), "participants": int(frame["ID"].nunique()),
        "python": platform.python_version(), "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(render(out, prior_report, frame, cfg, manifest))
    return manifest


def domain_shift(fprior: Prior, lab: pd.DataFrame, full: pd.DataFrame, bins: dict) -> pd.DataFrame:
    """FitRec prior against the distribution of Málaga full-window OLS curves (no labels)."""
    betas = []
    for tid in full["ID_test"]:
        v, hr = bins[tid, "full"]
        betas.append(np.linalg.lstsq(np.column_stack([np.ones(len(v)), v]), hr, rcond=None)[0])
    betas = np.array(betas)
    return pd.DataFrame({
        "quantity": ["a (bpm)", "b (bpm per km/h)"],
        "fitrec_mean": fprior.mu, "fitrec_sd": np.sqrt(np.diag(fprior.cov)),
        "malaga_full_window_mean": betas.mean(axis=0), "malaga_full_window_sd": betas.std(axis=0),
        "lab_prior_mean_over_folds": [lab["mu_lab_a"].mean(), lab["mu_lab_b"].mean()],
    })


def figure(metrics: pd.DataFrame, cfg: Exp011Config, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    m = metrics[metrics["target"].eq(cfg.primary_target)]
    order = [budget_name(b) for b in cfg.budgets_s]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, style in [("ridge_D", ":"), ("curve_pooled", ":"), ("curve_flat", "-"), ("curve_fitrec", "-"),
                        ("curve_lab", "--"), ("ridge_DS_budget", "--")]:
        g = m[m["model_name"].eq(name)].set_index("budget").loc[order]
        x = np.arange(len(order))
        ax.errorbar(x, g["mae"], yerr=[g["mae"] - g["mae_lo"], g["mae_hi"] - g["mae"]], fmt=style, marker="o", ms=4,
                    capsize=3, label=name)
    ax.set_xticks(range(len(order)), order)
    ax.set_xlabel("Running budget before the 85% cutoff")
    ax.set_ylabel("Participant-mean MAE (mL/kg/min)")
    ax.set_title("Exp 011: VO2 peak error by running budget (development folds)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "learning_curve.png", dpi=150)
    plt.close(fig)


def render(out: dict, prior_report: dict, frame: pd.DataFrame, cfg: Exp011Config, manifest: dict) -> str:
    t = exp010._table
    diffs = out["differences"]
    prim = diffs.iloc[0]
    d = diffs.assign(**{"MAE difference (95% CI)": [f"{a:+.3f} ({lo:+.3f} to {hi:+.3f})" for a, lo, hi in
                                                    zip(diffs["mae_diff"], diffs["lo"], diffs["hi"])]})
    d = d[["target", "model", "versus", "MAE difference (95% CI)", "verdict"]]
    m = out["metrics"]
    order = [budget_name(b) for b in cfg.budgets_s]
    names = ["ridge_D", "curve_pooled", "curve_flat", "curve_fitrec", "curve_lab", "ridge_DS_budget"]

    def curve_table(target):
        x = m[m["target"].eq(target)]
        rows = []
        for n in names:
            r = {"model": n}
            for b in order:
                k = x[(x["model_name"] == n) & (x["budget"] == b)].iloc[0]
                r[b] = f"{k['mae']:.2f} ({k['mae_lo']:.2f}-{k['mae_hi']:.2f})"
            rows.append(r)
        return pd.DataFrame(rows)

    def r2_table(target):
        x = m[m["target"].eq(target)]
        return pd.DataFrame([{"model": n, **{b: f"{x[(x['model_name'] == n) & (x['budget'] == b)].iloc[0]['r2']:.2f}"
                                             for b in order}} for n in names])

    cov = out["coverage"].copy()
    cov[["model_name", "budget"]] = cov["model"].str.split("@", expand=True)
    cov = cov[["target", "model_name", "budget", "coverage80", "width80_median", "coverage95", "width95_median",
               "within_tolerance80", "within_tolerance95"]]
    mu, c = prior_report["mu"], np.array(prior_report["cov"])
    return f"""# Experiment 011: a field-learned prior for VO2 peak estimates from little running

Pre-registered in `docs/phase2/exp011_preregistration.md` and `configs/exp011.json`; run at
commit `{manifest['git_commit']}`. Málaga development folds 0-4 only: {manifest['tests']} tests from
{manifest['participants']} participants. FitRec training-split runs only. The Málaga internal test
set, TCD and Phase 1's test athletes were not opened.

The label is **measured VO2 peak** from gas analysis, not VO2 max (Exp 009/010).

## Primary result (pre-registered: relative VO2 peak, 2-minute budget)

`curve_fitrec` − `curve_flat`, participant-mean MAE: **{prim['mae_diff']:+.3f} mL/kg/min** (95%
participant bootstrap interval {prim['lo']:+.3f} to {prim['hi']:+.3f}). Verdict: **{prim['verdict']}**.

## FitRec prior (fitted on FitRec only, before any Málaga data was read)

- {prior_report['runs']} runs from {prior_report['athletes']} training-split athletes ({prior_report['candidate_runs']} candidates, {prior_report['bins']} 30-second bins).
- Lag τ = **{prior_report['tau_s']:.0f} s**, chosen by pooled residual variance on FitRec:

{t(out['fitrec_tau'])}

- Prior mean: a = {mu[0]:.1f} bpm, b = {mu[1]:.2f} bpm per km/h. Prior SD: a {np.sqrt(c[0, 0]):.1f}, b
  {np.sqrt(c[1, 1]):.2f}; correlation {c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]):.2f}.
- FitRec residual SD per 30-second bin: {prior_report['sigma_fitrec_30s']:.2f} bpm (for comparison only).
{edge_note(prior_report, cfg)}

## Domain shift: FitRec prior against Málaga curves (no labels)

{t(out['domain_shift'])}

Per-fold σ (Málaga training-fold 15-second bins) and lab-centred prior mean:

{t(out['lab_fold_quantities'])}

## Learning curve: relative VO2 peak, participant-mean MAE (95% CI), mL/kg/min

{t(curve_table('vo2peak_rel'))}

R²:

{t(r2_table('vo2peak_rel'))}

## Learning curve: absolute VO2 peak (L/min)

{t(curve_table('vo2peak_abs'))}

## Paired differences (negative = first model better)

The first row is the primary test. All others are secondary and descriptive.

{t(d)}

## Uncertainty: coverage of prediction intervals (participant-weighted) and median width

Nominal 80% and 95%. Within tolerance means within {cfg.coverage_tolerance:.0%} of nominal.

{t(cov)}

## Extrapolation stability (share of held-out tests)

`above_observed` / `below_observed`: `v85_hat` outside the lagged speeds in the person's bins.
`implausible`: outside {cfg.v85_plausible_kmh[0]:.0f}-{cfg.v85_plausible_kmh[1]:.0f} km/h; these and b ≤ 0 are set to
missing. `not_estimated`: no curve (flat with too few bins or too little speed range).

{t(out['stability'], 3)}

## Windows

{t(out['windows'])}

Participant-level outputs: `data/phase2/exp011/` (git-ignored), hashes in its `manifest.json`.
Figure: `figures/learning_curve.png`.

Run: `python -m fitrec.vo2.exp011` ({manifest['seconds']:.0f} s).
"""


def edge_note(prior_report: dict, cfg: Exp011Config) -> str:
    tau = prior_report["tau_s"]
    if tau not in (min(cfg.tau_grid_s), max(cfg.tau_grid_s)):
        return ""
    return (f"- **τ sits on the edge of the pre-registered grid** ({tau:.0f} s); the FitRec residual variance was still\n"
            "  falling. The grid was not extended after seeing this. Outdoor HR drift over long runs may favour a\n"
            "  long lag that does not reflect treadmill HR kinetics.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/exp011.json"))
    ap.add_argument("--exp010-config", type=Path, default=Path("configs/exp010.json"))
    ap.add_argument("--phase2-config", type=Path, default=Path("configs/exp009.json"))
    ap.add_argument("--exp009-dir", type=Path, default=Path("data/phase2/exp009"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/phase2"))
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--sequence-dir", type=Path, default=Path("data/interim/hr_sequences"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/phase2/exp011"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp011"))
    ap.add_argument("--fake-labels", type=Path, default=None, help="dry run only: random labels instead of the real ones")
    ap.add_argument("--allow-uncommitted", action="store_true", help="debug only: skip the pre-registration check")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not args.allow_uncommitted and not preregistration_committed():
        raise SystemExit("commit the Exp 011 pre-registration, code and tests unchanged before running")
    if args.fake_labels and not args.allow_uncommitted:
        raise SystemExit("--fake-labels is for dry runs only")
    manifest = run(args.config, args.exp010_config, args.phase2_config, args.exp009_dir, args.raw_dir, args.processed,
                   args.sequence_dir, args.out_dir, args.report_dir, args.fake_labels)
    log.info("done in %.0f s", manifest["seconds"])


if __name__ == "__main__":
    main()
