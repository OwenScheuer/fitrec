"""Experiment 014 (exploratory): reducing under-prediction of highly fit people.

Pre-registered in `docs/phase2/exp014_preregistration.md` and `configs/exp014.json`; refuses to
run unless those files, this code and its tests are committed unchanged. Uses Exp 010's
development feature table only (Málaga folds 0-4). No breath file is read, neither Exp 013 test
set is touched, and Exp 013's frozen models are not used.

Run with `python -m fitrec.vo2.exp014`.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from . import exp010
from .data import SEALED, sha256
from .exp013 import committed

log = logging.getLogger("fitrec.exp014")

PREREGISTERED = ("configs/exp014.json", "docs/phase2/exp014_preregistration.md", "src/fitrec/vo2/exp010.py",
                 "src/fitrec/vo2/exp014.py", "tests/test_vo2_exp014.py")
REPORT = Path("reports/experiments/exp014")


@dataclass(frozen=True)
class Exp014Config:
    seed: int
    bootstrap_reps: int
    dev_folds: tuple
    target: str
    features: tuple
    baseline: str
    approaches: tuple
    ridge_alphas: tuple
    inner_folds: int
    high_fit_share: float
    weight_bin_width: float
    weight_cap: float
    poly_degree: int
    calib_lambda: float
    calib_lambda_sweep: tuple
    noninferiority_margin: float
    fitness_groups: int


def load_config(path: Path) -> Exp014Config:
    raw = json.loads(Path(path).read_text())["experiment"]
    names = {f.name for f in fields(Exp014Config)}
    if set(raw) != names:
        raise ValueError(f"settings differ from Exp014Config: {sorted(set(raw) ^ names)}")
    return Exp014Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def specs(cfg: Exp014Config) -> dict:
    """Each model: polynomial degree, fitness-range weighting, calibration penalty λ."""
    return {"ridge": (1, False, 0.0), "ridge_weighted": (1, True, 0.0), "ridge_poly2": (cfg.poly_degree, False, 0.0),
            "ridge_calib": (1, False, cfg.calib_lambda)}


# ---------------------------------------------------------------- data


def load_frame(exp009_dir: Path, exp010_dir: Path, cfg: Exp014Config) -> pd.DataFrame:
    """Exp 010's development feature table, checked against its manifest and the sealed split."""
    path = exp010_dir / "features.parquet"
    expected = json.loads((exp010_dir / "manifest.json").read_text())["outputs_sha256"]["features.parquet"]
    if sha256(path) != expected:
        raise SystemExit(f"{path} does not match Exp 010's manifest")
    frame = pd.read_parquet(path)
    splits = pd.read_parquet(exp009_dir / "malaga_splits.parquet")
    sealed = set(splits.loc[splits["split"].eq(SEALED), "ID"])
    assert not sealed & set(frame["ID"]), "a sealed participant is in the development table"
    assert set(frame["fold"]) == set(cfg.dev_folds)
    return frame.reset_index(drop=True)


def high_fit_split(frame: pd.DataFrame, share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the least fit (1 - share) of participants, test on the fittest share (all their tests)."""
    fitness = frame.groupby("ID")["vo2peak_rel"].mean().reset_index().sort_values(["vo2peak_rel", "ID"])
    top = set(fitness["ID"].iloc[len(fitness) - int(round(share * len(fitness))):])
    test = frame["ID"].isin(top)
    return frame[~test], frame[test]


def fitness_weights(y: np.ndarray, width: float, cap: float) -> np.ndarray:
    """1 / tests in the label's bin, normalised to mean 1 and capped."""
    bins = np.floor(np.asarray(y) / width)
    _, inverse, counts = np.unique(bins, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    return np.minimum(w / w.mean(), cap)


# ---------------------------------------------------------------- models


def preprocessor(degree: int):
    steps = [SimpleImputer(strategy="median", add_indicator=True)]
    if degree > 1:
        steps.append(PolynomialFeatures(degree=degree, include_bias=False))
    return make_pipeline(*steps, StandardScaler())


def solve(Z: np.ndarray, y: np.ndarray, alpha: float, w: np.ndarray | None = None, lam: float = 0.0) -> tuple[np.ndarray, float]:
    """Ridge coefficients and intercept; with lam > 0, plus lam * n * var(y) * (b - 1)^2 where
    b = cov(Z beta, y) / var(y) is the training calibration slope of predictions on labels."""
    if lam == 0.0:
        m = Ridge(alpha=alpha).fit(Z, y, sample_weight=w)
        return m.coef_, float(m.intercept_)
    assert w is None
    n = len(y)
    zbar, ybar = Z.mean(axis=0), y.mean()
    Zc, yc = Z - zbar, y - ybar
    v = yc @ yc / n
    c = Zc.T @ yc / (n * v)
    A = Zc.T @ Zc + alpha * np.eye(Z.shape[1]) + lam * n * v * np.outer(c, c)
    beta = np.linalg.solve(A, Zc.T @ yc + lam * n * v * c)
    return beta, float(ybar - zbar @ beta)


@dataclass
class Fitted:
    pre: object
    coef: np.ndarray
    intercept: float
    alpha: float

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pre.transform(X) @ self.coef + self.intercept


def _fit_alpha(X, y, w, degree, alpha, lam) -> Fitted:
    pre = preprocessor(degree).fit(X)
    coef, b0 = solve(pre.transform(X), y, alpha, w, lam)
    return Fitted(pre, coef, b0, alpha)


def fit(name: str, tr: pd.DataFrame, cfg: Exp014Config, lam: float | None = None) -> Fitted:
    """One model fitted on `tr`; alpha from an inner participant-grouped CV on (weighted) MSE.
    The calibration penalty is not part of alpha selection (plain ridge MSE), then applied."""
    degree, weighted, default_lam = specs(cfg)[name]
    lam = default_lam if lam is None else lam
    X, y, groups = tr[list(cfg.features)], tr[cfg.target].to_numpy(), tr["ID"].to_numpy()
    w = fitness_weights(y, cfg.weight_bin_width, cfg.weight_cap) if weighted else None
    inner = list(GroupKFold(n_splits=cfg.inner_folds).split(X, y, groups=groups))
    scores = []
    for alpha in cfg.ridge_alphas:
        mse = []
        for a, b in inner:
            wa = None if w is None else fitness_weights(y[a], cfg.weight_bin_width, cfg.weight_cap)
            m = _fit_alpha(X.iloc[a], y[a], wa, degree, alpha, 0.0)
            e2 = (m.predict(X.iloc[b]) - y[b]) ** 2
            mse.append(np.average(e2, weights=None if w is None else fitness_weights(y[b], cfg.weight_bin_width, cfg.weight_cap)))
        scores.append(np.mean(mse))
    return _fit_alpha(X, y, w, degree, cfg.ridge_alphas[int(np.argmin(scores))], lam)


def _rows(te: pd.DataFrame, fold, validation: str, model: str, pred: np.ndarray, cfg: Exp014Config) -> pd.DataFrame:
    return pd.DataFrame({"ID": te["ID"].to_numpy(), "ID_test": te["ID_test"].to_numpy(), "fold": fold,
                         "validation": validation, "target": cfg.target, "model": model, "pred": pred,
                         "label": te[cfg.target].to_numpy()})


def validate(frame: pd.DataFrame, cfg: Exp014Config, models: list[str], lam: float | None = None) -> tuple[pd.DataFrame, list]:
    """V1 (the five development folds) and V2 (train least fit, test fittest). Long predictions and chosen alphas."""
    rows, alphas = [], []
    for fold in sorted(frame["fold"].unique()):
        tr, te = frame[frame["fold"] != fold], frame[frame["fold"] == fold]
        assert not set(tr["ID"]) & set(te["ID"])
        for name in models:
            m = fit(name, tr, cfg, lam)
            rows.append(_rows(te, fold, "overall", name, m.predict(te[list(cfg.features)]), cfg))
            alphas.append({"validation": "overall", "fold": fold, "model": name, "alpha": m.alpha})
    tr, te = high_fit_split(frame, cfg.high_fit_share)
    assert not set(tr["ID"]) & set(te["ID"])
    for name in models:
        m = fit(name, tr, cfg, lam)
        rows.append(_rows(te, -1, "high_fit", name, m.predict(te[list(cfg.features)]), cfg))
        alphas.append({"validation": "high_fit", "fold": -1, "model": name, "alpha": m.alpha})
    return pd.concat(rows, ignore_index=True), alphas


# ---------------------------------------------------------------- metrics


def paired(pr: pd.DataFrame, a: str, c: str, key: str, cfg: Exp014Config) -> dict:
    """Participant-mean difference a - c in `key` ("ae" = absolute error, "sb" = signed error),
    with a paired participant-bootstrap 95% interval."""
    sums = exp010.participant_sums(pr)["ae" if key == "ae" else "sb"]
    ids = sorted(pr["ID"].unique())
    d = (sums.loc[(cfg.target, a)].reindex(ids) - sums.loc[(cfg.target, c)].reindex(ids)).to_numpy()
    C = exp010.bootstrap_counts(len(ids), cfg.bootstrap_reps, cfg.seed)
    lo, hi = np.percentile(C @ d / C.sum(axis=1), [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def outcome(high_fit: dict, overall: dict, margin: float) -> str:
    if high_fit["hi"] < 0:
        return "success" if overall["hi"] < margin else "tradeoff"
    return "worse for the high fit" if high_fit["lo"] > 0 else "no high-fitness gain"


def by_fitness(pr: pd.DataFrame, frame: pd.DataFrame, groups: int) -> pd.DataFrame:
    """V1 mean signed error by fifth of measured fitness (participant level)."""
    fitness = frame.groupby("ID")["vo2peak_rel"].mean()
    band = pd.qcut(fitness.rank(method="first"), groups, labels=[f"Q{i + 1}" for i in range(groups)])
    per = pr.assign(e=pr["pred"] - pr["label"], ae=(pr["pred"] - pr["label"]).abs()).groupby(["model", "ID"])[["e", "ae"]].mean()
    per = per.join(band.rename("fifth"), on="ID").join(fitness.rename("fitness"), on="ID")
    out = per.groupby(["fifth", "model"], observed=True).agg(participants=("e", "size"), fitness=("fitness", "mean"),
                                                             bias=("e", "mean"), mae=("ae", "mean"))
    return out.reset_index()


def error_slope(pr: pd.DataFrame) -> pd.DataFrame:
    """Slope of (prediction - label) on label per model, participant level: 0 = no conditional bias."""
    per = pr.groupby(["model", "ID"])[["pred", "label"]].mean().reset_index()
    rows = []
    for model, g in per.groupby("model"):
        rows.append({"model": model, "error_on_label_slope": float(np.polyfit(g["label"], g["pred"] - g["label"], 1)[0])})
    return pd.DataFrame(rows)


def by_sex(pr: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    sex = frame.drop_duplicates("ID").set_index("ID")["sex"]
    per = pr.assign(e=pr["pred"] - pr["label"], ae=(pr["pred"] - pr["label"]).abs()).groupby(["model", "ID"])[["e", "ae"]].mean()
    per = per.join(sex, on="ID")
    return per.groupby(["sex", "model"]).agg(participants=("e", "size"), mae=("ae", "mean"), bias=("e", "mean")).reset_index()


def sweep(frame: pd.DataFrame, cfg: Exp014Config) -> pd.DataFrame:
    """Descriptive: ridge_calib over the pre-registered λ values (point estimates only)."""
    rows = []
    for lam in cfg.calib_lambda_sweep:
        pr, _ = validate(frame, cfg, ["ridge_calib"], lam)
        row = {"lambda": lam}
        for v, g in pr.groupby("validation"):
            per = g.assign(e=g["pred"] - g["label"]).groupby("ID")["e"].mean()
            ae = g.assign(ae=(g["pred"] - g["label"]).abs()).groupby("ID")["ae"].mean()
            row.update({f"{v}_mae": float(ae.mean()), f"{v}_bias": float(per.mean())})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run


def run(cfg_path: Path, exp009_dir: Path, exp010_dir: Path, out_dir: Path, report_dir: Path) -> dict:
    cfg = load_config(cfg_path)
    t0 = time.time()
    frame = load_frame(exp009_dir, exp010_dir, cfg)
    models = [cfg.baseline, *cfg.approaches]
    pr, alphas = validate(frame, cfg, models)

    # The baseline must reproduce Exp 010's out-of-fold ridge_DS predictions.
    ref = pd.read_parquet(exp010_dir / "predictions.parquet")
    ref = ref[ref["model"].eq("ridge_DS") & ref["target"].eq(cfg.target)].set_index("ID_test")["pred"]
    base = pr[pr["validation"].eq("overall") & pr["model"].eq(cfg.baseline)].set_index("ID_test")["pred"]
    np.testing.assert_allclose(base, ref.loc[base.index], rtol=1e-8, atol=1e-8)

    pairs = [(a, cfg.baseline) for a in cfg.approaches]
    metrics, comp = [], []
    for v, g in pr.groupby("validation"):
        m, _ = exp010.summarize(g.drop(columns="validation"), cfg, [])
        metrics.append(m.assign(validation=v))
    for a, c in pairs:
        hf = pr[pr["validation"].eq("high_fit")]
        ov = pr[pr["validation"].eq("overall")]
        r = {"model": a, "versus": c}
        for label, g in (("high_fit", hf), ("overall", ov)):
            for key in ("ae", "sb"):
                p = paired(g, a, c, key, cfg)
                name = f"{label}_{'mae' if key == 'ae' else 'bias'}_diff"
                r.update({name: p["diff"], f"{name}_lo": p["lo"], f"{name}_hi": p["hi"]})
        r["outcome"] = outcome({"lo": r["high_fit_mae_diff_lo"], "hi": r["high_fit_mae_diff_hi"]},
                               {"lo": r["overall_mae_diff_lo"], "hi": r["overall_mae_diff_hi"]}, cfg.noninferiority_margin)
        comp.append(r)
    metrics, comp = pd.concat(metrics, ignore_index=True), pd.DataFrame(comp)
    ov, hf = pr[pr["validation"].eq("overall")], pr[pr["validation"].eq("high_fit")]
    out = {"metrics": metrics, "comparisons": comp, "overall_by_fitness": by_fitness(ov, frame, cfg.fitness_groups),
           "error_slope": pd.concat([error_slope(ov).assign(validation="overall"), error_slope(hf).assign(validation="high_fit")]),
           "high_fit_by_sex": by_sex(hf, frame), "lambda_sweep": sweep(frame, cfg), "alphas": pd.DataFrame(alphas),
           "cohort": cohort(frame, cfg)}
    tables = report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(tables / f"{name}.csv", index=False, float_format="%.4f")
    figure(out, cfg, report_dir / "figures")
    manifest = {"experiment": "014", "git_commit": exp010._git_commit(), "config": asdict(cfg),
                "input_sha256": sha256(exp010_dir / "features.parquet"), "tests": len(frame),
                "participants": int(frame["ID"].nunique()), "python": platform.python_version(),
                "pandas": pd.__version__, "sklearn": sklearn.__version__, "seconds": round(time.time() - t0, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    pr.to_parquet(out_dir / "predictions.parquet", index=False)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(render(out, cfg, manifest))
    return manifest


def cohort(frame: pd.DataFrame, cfg: Exp014Config) -> pd.DataFrame:
    tr, te = high_fit_split(frame, cfg.high_fit_share)
    rows = []
    for name, g in (("all development", frame), ("V2 training (least fit 80%)", tr), ("V2 test (fittest 20%)", te)):
        fit_ = g.groupby("ID")["vo2peak_rel"].mean()
        rows.append({"group": name, "participants": g["ID"].nunique(), "tests": len(g), "fitness_mean": fit_.mean(),
                     "fitness_min": fit_.min(), "fitness_max": fit_.max(),
                     "female_share": g.drop_duplicates("ID")["sex"].eq("F").mean()})
    return pd.DataFrame(rows)


def figure(out: dict, cfg: Exp014Config, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    q = out["overall_by_fitness"]
    for model, g in q.groupby("model", sort=False):
        a.plot(g["fitness"], g["bias"], marker="o", label=model)
    a.axhline(0, color="grey", lw=0.8)
    a.set(xlabel="Measured VO2 peak, fifth mean (mL/kg/min)", ylabel="Mean error, predicted − measured",
          title="V1: under-prediction of the fittest (all five folds)")
    a.legend(fontsize=8)
    s = out["lambda_sweep"]
    b.plot(s["high_fit_bias"], s["overall_mae"], marker="o", color="tab:red")
    for _, r in s.iterrows():
        b.annotate(f"λ={r['lambda']:g}", (r["high_fit_bias"], r["overall_mae"]), fontsize=7, xytext=(3, 3),
                   textcoords="offset points")
    b.set(xlabel="V2 mean error on the fittest 20% (mL/kg/min)", ylabel="V1 overall MAE (mL/kg/min)",
          title="Calibration penalty: bias on the fittest vs overall error")
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration_tradeoff.png", dpi=150)
    plt.close(fig)


def render(out: dict, cfg: Exp014Config, manifest: dict) -> str:
    t = exp010._table
    comp = out["comparisons"]
    fmt = lambda r, k: f"{r[k]:+.3f} ({r[k + '_lo']:+.3f} to {r[k + '_hi']:+.3f})"
    res = pd.DataFrame([{"approach": r["model"], "V2 high-fit MAE diff": fmt(r, "high_fit_mae_diff"),
                         "V1 overall MAE diff": fmt(r, "overall_mae_diff"), "outcome": r["outcome"]}
                        for _, r in comp.iterrows()])
    bias = pd.DataFrame([{"approach": r["model"], "V2 bias diff": fmt(r, "high_fit_bias_diff"),
                          "V1 bias diff": fmt(r, "overall_bias_diff")} for _, r in comp.iterrows()])
    m = out["metrics"]
    cols = ["model", "participants", "mae", "mae_lo", "mae_hi", "bias", "bias_lo", "bias_hi", "cal_slope", "r2"]
    return f"""# Experiment 014 (exploratory): cross-population calibration

**Exploratory, motivated by the Exp 013 calibration failure on TCD; not an independent
confirmation.** Málaga development folds 0-4 only ({manifest['tests']} tests, {manifest['participants']}
participants). Neither Exp 013 test set was used. Pre-registered in
`docs/phase2/exp014_preregistration.md`; run at commit `{manifest['git_commit']}`.
The baseline reproduces Exp 010's out-of-fold `ridge_DS` predictions exactly (checked in the run).

## Result (pre-registered criteria, relative VO2 peak, mL/kg/min)

Paired participant-mean MAE differences, approach − ridge, with 95% participant-bootstrap
intervals. Negative = approach better. Success needs the V2 interval below 0 **and** the V1
upper bound below +{cfg.noninferiority_margin}.

{t(res)}

## Bias differences (approach − ridge; positive = less under-prediction)

{t(bias)}

## Cohorts

{t(out['cohort'])}

## V2: fittest 20%, trained on the other 80%

{t(m[m['validation'].eq('high_fit')][cols])}

## V1: overall (five development folds)

{t(m[m['validation'].eq('overall')][cols])}

## V1 mean error by fifth of measured fitness

{t(out['overall_by_fitness'])}

## Slope of error on measured value (0 = no conditional bias)

{t(out['error_slope'])}

## V2 by sex (descriptive)

{t(out['high_fit_by_sex'])}

## Calibration penalty sweep (descriptive; not used to choose λ = {cfg.calib_lambda:g})

{t(out['lambda_sweep'])}

![tradeoff](figures/calibration_tradeoff.png)
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/exp014.json"))
    ap.add_argument("--exp009-dir", type=Path, default=Path("data/phase2/exp009"))
    ap.add_argument("--exp010-dir", type=Path, default=Path("data/phase2/exp010"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/phase2/exp014"))
    ap.add_argument("--report-dir", type=Path, default=REPORT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not committed(PREREGISTERED):
        raise SystemExit("commit the Exp 014 pre-registration, config, code and tests unchanged before running")
    log.info("done: %s", run(args.config, args.exp009_dir, args.exp010_dir, args.out_dir, args.report_dir))


if __name__ == "__main__":
    main()
