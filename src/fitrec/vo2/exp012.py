"""Experiment 012: does Phase 1's population HR network transfer to VO2 peak?

Pre-registered in `docs/phase2/exp012_preregistration.md` and `configs/exp012.json`; refuses to
run unless those files and this code are committed unchanged. Málaga development folds 0-4
only (Exp 010's loader: sealed tests dropped as parsed, gas columns never parsed, TCD never
opened); FitRec training-split samples only, to rebuild Model A's standardisers.

Run with `python -m fitrec.vo2.exp012`.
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
import torch
from sklearn.model_selection import GroupKFold

from . import exp010
from .data import load_config as load_phase2_config, sha256, verify_raw
from .exp011 import fit_ridge
from .features import causal_cutoff, load_dev_breaths
from .transfer import (ensemble_predict, malaga_inputs, phase1_model_a, random_model, residual_features, train_inhouse)
from ..hr.nets import predict_samples

log = logging.getLogger("fitrec.exp012")

PREREGISTERED = ("configs/exp012.json", "docs/phase2/exp012_preregistration.md", "src/fitrec/vo2/data.py",
                 "src/fitrec/vo2/features.py", "src/fitrec/vo2/transfer.py", "src/fitrec/vo2/exp010.py",
                 "src/fitrec/vo2/exp011.py", "src/fitrec/vo2/exp012.py", "tests/test_vo2_exp012.py",
                 "src/fitrec/hr/features.py", "src/fitrec/hr/nets.py", "src/fitrec/hr/experiment.py")
RES = ["res_mean", "res_slope"]


@dataclass(frozen=True)
class Exp012Config:
    seed: int
    bootstrap_reps: int
    folds: tuple
    targets: tuple
    primary_target: str
    primary_comparison: tuple
    success_also_requires: tuple
    demographics: tuple
    submaximal: tuple
    references: tuple
    running_speed_kmh: float
    min_breaths_slope: int
    net_hidden: int
    net_dropout: float
    probe_tolerance_bpm: float
    inhouse_epochs: int
    inhouse_batch: int
    inhouse_lr: float
    inhouse_weight_decay: float
    inhouse_crossfit_folds: int
    ridge_alphas: tuple
    inner_folds: int
    inner_scoring: str


def load_config(path: Path) -> Exp012Config:
    raw = json.loads(Path(path).read_text())["experiment"]
    names = {f.name for f in fields(Exp012Config)}
    if set(raw) != names:
        raise ValueError(f"settings differ from Exp012Config: {sorted(set(raw) ^ names)}")
    return Exp012Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def preregistration_committed() -> bool:
    for path in PREREGISTERED:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0
        if not (tracked and clean):
            return False
    return True


def window_arrays(g: pd.DataFrame, age: float, share: float, smooth: int, running_kmh: float) -> dict:
    """Phase 1 inputs, HR and speed of the running breaths with valid HR strictly before the
    cutoff breath. Inputs are computed on breaths before the cutoff only (causal)."""
    cut = causal_cutoff(g, age, share, smooth)
    w = g.iloc[:cut]
    X = malaga_inputs(w["time"].to_numpy(dtype=float), w["Speed"].to_numpy(dtype=float))
    keep = ((w["Speed"] >= running_kmh) & w["HR"].notna()).to_numpy()
    return {"X": X[keep].astype(np.float64), "hr": w["HR"].to_numpy(dtype=float)[keep],
            "speed": w["Speed"].to_numpy(dtype=float)[keep]}


def reference_features(win: dict, ids: list[str], expected: dict) -> pd.DataFrame:
    rows = []
    for t in ids:
        f = residual_features(win[t]["hr"], win[t]["speed"], expected[t])
        rows.append({"ID_test": t, **f, "hr_abs_err": float(np.mean(np.abs(win[t]["hr"] - expected[t])))})
    return pd.DataFrame(rows).set_index("ID_test")


def crossfit_assignment(train: pd.DataFrame, k: int) -> np.ndarray:
    """Inner fold of each training test, grouped by participant (deterministic)."""
    out = np.empty(len(train), dtype=int)
    for i, (_, idx) in enumerate(GroupKFold(n_splits=k).split(train, groups=train["ID"])):
        out[idx] = i
    return out


def inhouse_expected(train_ids: list, win: dict, cfg: Exp012Config, seed: int):
    X = np.concatenate([win[t]["X"] for t in train_ids])
    hr = np.concatenate([win[t]["hr"] for t in train_ids])
    std, model = train_inhouse(X, hr, cfg.net_hidden, cfg.net_dropout, cfg.inhouse_epochs, cfg.inhouse_batch,
                               cfg.inhouse_lr, cfg.inhouse_weight_decay, seed)
    return lambda t: predict_samples(model, std(win[t]["X"]))


def run_fold(fold: int, frame: pd.DataFrame, win: dict, fixed: dict, cfg: Exp012Config) -> tuple[list, list, pd.DataFrame]:
    tr, te = frame[frame["fold"] != fold].reset_index(drop=True), frame[frame["fold"] == fold].reset_index(drop=True)
    assert not set(tr["ID"]) & set(te["ID"])
    # inhouse: cross-fitted features for training tests, full-training network for held-out tests.
    inner = crossfit_assignment(tr, cfg.inhouse_crossfit_folds)
    expected = {}
    for k in range(cfg.inhouse_crossfit_folds):
        fit_ids = tr.loc[inner != k, "ID_test"].tolist()
        assert not set(tr.loc[inner != k, "ID"]) & set(tr.loc[inner == k, "ID"])
        predict = inhouse_expected(fit_ids, win, cfg, cfg.seed + 10 * fold + k)
        expected.update({t: predict(t) for t in tr.loc[inner == k, "ID_test"]})
    predict = inhouse_expected(tr["ID_test"].tolist(), win, cfg, cfg.seed + 10 * fold + 9)
    expected.update({t: predict(t) for t in te["ID_test"]})
    feats = {"inhouse": reference_features(win, list(frame["ID_test"][frame["ID_test"].isin(expected)]), expected),
             **fixed}

    def table(df, refs, with_s):
        cols = list(cfg.demographics) + (list(cfg.submaximal) if with_s else [])
        X = df[cols].reset_index(drop=True)
        for r in refs:
            X = X.join(feats[r].loc[df["ID_test"], RES].reset_index(drop=True).add_prefix(f"{r}_"))
        return X

    specs = {"ridge_D": ([], False), "ridge_DS": ([], True), "ridge_DS_fitrec": (["fitrec"], True),
             "ridge_DS_inhouse": (["inhouse"], True), "ridge_DS_random": (["random"], True),
             "ridge_D_fitrec": (["fitrec"], False), "ridge_D_inhouse": (["inhouse"], False)}
    preds, coefs = [], []
    for target in cfg.targets:
        for name, (refs, with_s) in specs.items():
            Xtr, Xte = table(tr, refs, with_s), table(te, refs, with_s)
            m, _ = fit_ridge(Xtr, tr[target].to_numpy(), tr["ID"].to_numpy(), cfg)
            preds.append(pd.DataFrame({"ID": te["ID"], "ID_test": te["ID_test"], "fold": fold, "target": target,
                                       "model": name, "pred": m.predict(Xte), "label": te[target]}))
            best = m.best_estimator_
            coefs.append({"fold": fold, "target": target, "model": name, "alpha": m.best_params_["ridge__alpha"],
                          **dict(zip(best[:-1].get_feature_names_out(), best[-1].coef_))})
    hr_err = pd.DataFrame({"fold": fold, "ID": te["ID"], "ID_test": te["ID_test"],
                           **{f"{r}_hr_mae": feats[r].loc[te["ID_test"], "hr_abs_err"].to_numpy() for r in cfg.references}})
    log.info("fold %d done", fold)
    return preds, coefs, hr_err


def run(cfg_path: Path, exp010_cfg_path: Path, p2_path: Path, exp009_dir: Path, raw_dir: Path, processed: Path,
        sequence_dir: Path, exp003_dir: Path, fold_info: Path, out_dir: Path, report_dir: Path,
        labels_path: Path | None = None) -> dict:
    cfg = load_config(cfg_path)
    cfg10 = exp010.load_config(exp010_cfg_path)
    p2, expected_hashes = load_phase2_config(p2_path)
    verify_raw(raw_dir, {k: v for k, v in expected_hashes.items() if k.startswith("malaga/")})  # TCD is not opened
    torch.set_num_threads(1)
    t0 = time.time()

    # 1. Phase 1 Model A, reproduced exactly (stops otherwise), before any Málaga data is read.
    model_a = phase1_model_a(processed, sequence_dir, exp003_dir, fold_info, cfg.net_hidden, cfg.net_dropout,
                             cfg.probe_tolerance_bpm)
    std0, a0 = model_a[0]
    rand = random_model(cfg.net_hidden, cfg.net_dropout, float(a0.hr_mean), float(a0.hr_std), cfg.seed)

    # 2. Málaga development tests, Exp 010's features and windows.
    tests = pd.read_parquet(exp009_dir / "malaga_tests.parquet")
    splits = pd.read_parquet(exp009_dir / "malaga_splits.parquet")
    dev = exp010.dev_cohort(tests, splits, cfg.folds)
    breaths = load_dev_breaths(raw_dir, set(dev["ID_test"]), p2.hr_range)
    frame = exp010.feature_table(dev, breaths, cfg10, p2)
    np.testing.assert_array_equal(frame["cutoff_time"], frame["cutoff_time_exp009"])
    win = {t.ID_test: window_arrays(breaths[t.ID_test], t.age, p2.cutoff_share, p2.hr_smooth_breaths, cfg.running_speed_kmh)
           for t in frame.itertuples(index=False)}
    ids = frame["ID_test"].tolist()
    fixed = {"fitrec": reference_features(win, ids, {t: ensemble_predict(model_a, win[t]["X"]) for t in ids}),
             "random": reference_features(win, ids, {t: predict_samples(rand, std0(win[t]["X"])) for t in ids})}
    labels = pd.read_parquet(labels_path or exp009_dir / "malaga_dev_labels.parquet")
    assert set(labels["ID_test"]) == set(frame["ID_test"])
    frame = frame.merge(labels.drop(columns="ID"), on="ID_test", validate="one_to_one")

    # 3. Cross-validation.
    preds, coefs, hr_err = [], [], []
    for fold in sorted(frame["fold"].unique()):
        p, c, h = run_fold(fold, frame, win, fixed, cfg)
        preds += p
        coefs += c
        hr_err.append(h)
    pr = pd.concat(preds, ignore_index=True)
    pairs = [tuple(cfg.primary_comparison), tuple(cfg.success_also_requires), ("ridge_DS_fitrec", "ridge_DS_random"),
             ("ridge_D_fitrec", "ridge_D_inhouse"), ("ridge_DS_inhouse", "ridge_DS"), ("ridge_D_fitrec", "ridge_D")]
    metrics, diffs = exp010.summarize(pr, cfg, pairs)
    hr = pd.concat(hr_err, ignore_index=True)
    hr_table = pd.DataFrame([{"reference": r, "hr_mae_bpm_participant_mean": hr.groupby("ID")[f"{r}_hr_mae"].mean().mean(),
                              "hr_mae_bpm_median_test": hr[f"{r}_hr_mae"].median()} for r in cfg.references])
    coef = pd.DataFrame(coefs)
    feat_desc = pd.concat({r: fixed[r][RES] for r in ["fitrec", "random"]}, axis=1)
    feat_desc.columns = [f"{a}_{b}" for a, b in feat_desc.columns]
    feat_desc = feat_desc.describe(percentiles=[0.1, 0.5, 0.9]).T.reset_index(names="feature")

    out_dir.mkdir(parents=True, exist_ok=True)
    pr.to_parquet(out_dir / "predictions.parquet", index=False)
    tables = report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out = {"metrics": metrics, "differences": diffs, "hr_error": hr_table, "ridge_coefficients": coef,
           "residual_features": feat_desc}
    for name, df in out.items():
        df.to_csv(tables / f"{name}.csv", index=False, float_format="%.4f")
    manifest = {
        "experiment": "012", "git_commit": exp010._git_commit(), "config": asdict(cfg),
        "model_a_probe_reproduced": True, "raw_sha256": {k: v for k, v in expected_hashes.items() if k.startswith("malaga/")},
        "inputs_sha256": {p.name: sha256(p) for p in sorted(exp009_dir.glob("malaga_*.parquet"))},
        "outputs_sha256": {p.name: sha256(p) for p in sorted(out_dir.glob("*.parquet"))},
        "tests": len(frame), "participants": int(frame["ID"].nunique()), "python": platform.python_version(),
        "pandas": pd.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(render(out, cfg, manifest))
    return manifest


def render(out: dict, cfg: Exp012Config, manifest: dict) -> str:
    t = exp010._table
    diffs = out["differences"]
    prim, also = diffs.iloc[0], diffs.iloc[1]
    useful = prim["verdict"] == "supported" and also["verdict"] == "supported"
    d = diffs.assign(**{"MAE difference (95% CI)": [f"{a:+.3f} ({lo:+.3f} to {hi:+.3f})" for a, lo, hi in
                                                    zip(diffs["mae_diff"], diffs["lo"], diffs["hi"])]})
    d = d[["target", "model", "versus", "MAE difference (95% CI)", "verdict"]]
    models = ["ridge_D", "ridge_D_inhouse", "ridge_D_fitrec", "ridge_DS", "ridge_DS_random", "ridge_DS_inhouse", "ridge_DS_fitrec"]
    coef = out["ridge_coefficients"]
    coef = coef[coef["target"].eq(cfg.primary_target) & coef["model"].str.contains("fitrec|inhouse|random")]
    coef = coef.drop(columns=["fold", "target"]).groupby("model").mean().reset_index()
    coef = coef[[c for c in coef.columns if c == "model" or c == "alpha" or coef[c].notna().any()]]
    return f"""# Experiment 012: does the Phase 1 network transfer to VO2 peak?

Pre-registered in `docs/phase2/exp012_preregistration.md` and `configs/exp012.json`; run at
commit `{manifest['git_commit']}`. Málaga development folds 0-4 only: {manifest['tests']} tests from
{manifest['participants']} participants. The Málaga internal test set, TCD and Phase 1's test
athletes were not opened. The label is **measured VO2 peak**, not VO2 max.

Phase 1's chosen network (`MLP_feat`) needs earlier workouts, which Málaga does not have, so it
was not used (§2 of the pre-registration). The transferred network is Exp 003's population
Model A. All five of its fold models reproduced Exp 003's recorded 10 km/h prediction to within
{cfg.probe_tolerance_bpm} bpm before any Málaga data was read.

## Primary result (pre-registered, relative VO2 peak)

`ridge_DS_fitrec` − `ridge_DS_inhouse`: **{prim['mae_diff']:+.3f} mL/kg/min** (95% participant bootstrap
interval {prim['lo']:+.3f} to {prim['hi']:+.3f}). Verdict: **{prim['verdict']}**.

Transfer also had to beat the existing baseline: `ridge_DS_fitrec` − `ridge_DS` = {also['mae_diff']:+.3f}
({also['lo']:+.3f} to {also['hi']:+.3f}), {also['verdict']}. **Transfer useful by the pre-registered criterion:
{'yes' if useful else 'no'}.**

## Relative VO2 peak (mL/kg/min)

{t(exp010._metric_table(out['metrics'], 'vo2peak_rel', models))}

## Absolute VO2 peak (L/min)

{t(exp010._metric_table(out['metrics'], 'vo2peak_abs', models))}

## Paired differences (negative = first model better)

The first row is the primary test, and the second is the extra condition for calling transfer
useful. The rest are descriptive.

{t(d)}

## How well each reference predicts HR on Málaga windows (held-out folds)

`fitrec` is Phase 1 Model A, used as is. `inhouse` is the same architecture trained in the lab.
`random` is untrained.

{t(out['hr_error'])}

## Residual features (fitrec and random; fixed, no fitting)

{t(out['residual_features'])}

## Ridge coefficients (standardised, relative target, mean of 5 folds)

{t(coef, 3)}

Run: `python -m fitrec.vo2.exp012` ({manifest['seconds']:.0f} s).
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/exp012.json"))
    ap.add_argument("--exp010-config", type=Path, default=Path("configs/exp010.json"))
    ap.add_argument("--phase2-config", type=Path, default=Path("configs/exp009.json"))
    ap.add_argument("--exp009-dir", type=Path, default=Path("data/phase2/exp009"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/phase2"))
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--sequence-dir", type=Path, default=Path("data/interim/hr_sequences"))
    ap.add_argument("--exp003-dir", type=Path, default=Path("data/experiments/exp003"))
    ap.add_argument("--fold-info", type=Path, default=Path("reports/experiments/exp003/tables/fold_info.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/phase2/exp012"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp012"))
    ap.add_argument("--fake-labels", type=Path, default=None, help="dry run only: random labels instead of the real ones")
    ap.add_argument("--allow-uncommitted", action="store_true", help="debug only: skip the pre-registration check")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not args.allow_uncommitted and not preregistration_committed():
        raise SystemExit("commit the Exp 012 pre-registration, code and tests unchanged before running")
    if args.fake_labels and not args.allow_uncommitted:
        raise SystemExit("--fake-labels is for dry runs only")
    manifest = run(args.config, args.exp010_config, args.phase2_config, args.exp009_dir, args.raw_dir, args.processed,
                   args.sequence_dir, args.exp003_dir, args.fold_info, args.out_dir, args.report_dir, args.fake_labels)
    log.info("done in %.0f s", manifest["seconds"])


if __name__ == "__main__":
    main()
