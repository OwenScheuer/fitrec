"""Experiment 013: the one-time evaluation on the sealed Málaga internal test set and TCD.

Pre-registered in `docs/phase2/exp013_preregistration.md` and `configs/exp013.json`.

- `freeze`: fit every model on Málaga development participants only and write their
  parameters to `configs/exp013_frozen_models.json` (no participant rows), with its SHA-256 in
  `configs/exp013_frozen_models.sha256`. Both are committed before anything is opened.
- `dry-run`: the Málaga evaluation path with development fold 0 standing in for the sealed
  participants (models fitted on folds 1-4), so the code can be checked without opening.
- `open malaga`, then `open tcd`: each runs once. They refuse unless the pre-registration,
  code and frozen models are committed unchanged, and they write a sentinel that blocks
  re-runs. TCD refuses until Málaga has been opened. Evaluation uses the frozen parameters
  only and cannot refit.

Run with `python -m fitrec.vo2.exp013 freeze | dry-run | open malaga --confirm-open | open tcd --confirm-open`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from . import exp010
from .data import (SEALED, TCD_ZIP, clean_breaths, load_config as load_phase2_config, peak_label, sha256, tcd_tests,
                   verify_raw)
from .exp011 import fit_ridge
from .exp013_stagecheck import load as load_config
from .features import load_dev_breaths
from .stages import malaga_pseudo_stages, stage_features

log = logging.getLogger("fitrec.exp013")

FROZEN = Path("configs/exp013_frozen_models.json")
FROZEN_HASH = Path("configs/exp013_frozen_models.sha256")
PREREGISTERED = ("configs/exp013.json", "docs/phase2/exp013_preregistration.md", "src/fitrec/vo2/data.py",
                 "src/fitrec/vo2/features.py", "src/fitrec/vo2/stages.py", "src/fitrec/vo2/exp010.py",
                 "src/fitrec/vo2/exp013.py", "src/fitrec/vo2/exp013_stagecheck.py", "tests/test_vo2_exp013.py",
                 str(FROZEN), str(FROZEN_HASH))
REPORT = Path("reports/experiments/exp013")
SEALED_MALAGA = REPORT / "opened_malaga.json"
SEALED_TCD = REPORT / "opened_tcd.json"
SEALED_TCD_CORRECTED = REPORT / "opened_tcd_corrected.json"  # deviation 13.5: one corrected re-run
MALAGA_MODELS = {"ridge_DS": "malaga", "ridge_D": "malaga", "acsm_cal": "malaga"}
TCD_MODELS = {"ridge_DS_stage_ext": "tcd", "ridge_D_stage": "tcd"}


# ---------------------------------------------------------------- frozen linear models


def model_features(cfg, ext) -> dict:
    D = list(cfg.demographics)
    return {"ridge_DS": D + list(cfg.submaximal), "ridge_D": D, "acsm_cal": ["acsm_input"],
            "ridge_DS_stage_ext": D + list(ext["features"]), "ridge_D_stage": D}


def export(model, features: list[str]) -> dict:
    """Parameters of a fitted (imputer + indicator [+ scaler] + linear) pipeline as plain numbers."""
    est = model.best_estimator_ if hasattr(model, "best_estimator_") else model
    steps = dict(est.named_steps)
    imp = steps["simpleimputer"]
    lin = est[-1]
    n_out = len(features) + (len(imp.indicator_.features_) if imp.indicator_ is not None else 0)
    scaler = steps.get("standardscaler")
    return {
        "features": features,
        "impute_median": dict(zip(features, map(float, imp.statistics_))),
        "indicator_features": [features[i] for i in (imp.indicator_.features_ if imp.indicator_ is not None else [])],
        "scale_mean": (scaler.mean_ if scaler is not None else np.zeros(n_out)).tolist(),
        "scale_std": (scaler.scale_ if scaler is not None else np.ones(n_out)).tolist(),
        "coef": np.ravel(lin.coef_).tolist(), "intercept": float(lin.intercept_),
        "alpha": float(model.best_params_["ridge__alpha"]) if hasattr(model, "best_params_") else None,
    }


def predict_frozen(p: dict, X: pd.DataFrame) -> np.ndarray:
    """Predictions from exported parameters only (no fitting possible)."""
    x = X[p["features"]].to_numpy(dtype=float)
    filled = np.where(np.isnan(x), np.array([p["impute_median"][f] for f in p["features"]]), x)
    ind = np.column_stack([np.isnan(X[f].to_numpy(dtype=float)) for f in p["indicator_features"]]) if p["indicator_features"] else np.empty((len(X), 0))
    z = (np.hstack([filled, ind]) - np.array(p["scale_mean"])) / np.array(p["scale_std"])
    return z @ np.array(p["coef"]) + p["intercept"]


def with_acsm_input(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    if "acsm_rel" not in frame:  # TCD: no ACSM model is evaluated (deviation 13.3)
        return frame
    est = frame["acsm_rel"]
    return frame.assign(acsm_input=est if target == "vo2peak_rel" else est * frame["weight"] / 1000.0)


# ---------------------------------------------------------------- development data


def malaga_frame(ids: set, tests: pd.DataFrame, raw_dir: Path, cfg10, p2) -> tuple[pd.DataFrame, dict]:
    """Exp 010 features for the given eligible tests (breaths read without gas columns)."""
    sub = tests[tests["ID_test"].isin(ids)].assign(fold=-1).reset_index(drop=True)
    breaths = load_dev_breaths(raw_dir, set(sub["ID_test"]), p2.hr_range)
    frame = exp010.feature_table(sub, breaths, cfg10, p2)
    np.testing.assert_array_equal(frame["cutoff_time"], frame["cutoff_time_exp009"])
    frame["sex_female"] = frame["sex"].eq("F").astype(float)
    return frame, breaths


def stage_columns(frame: pd.DataFrame, breaths: dict, sc) -> pd.DataFrame:
    rows = [{"ID_test": t.ID_test, **stage_features(malaga_pseudo_stages(breaths[t.ID_test], sc.running_speed_kmh,
                                                                         sc.stage_width_kmh, sc.stage_final_share),
                                                    t.age, sc.cutoff_share, sc.min_input_stages)}
            for t in frame.itertuples(index=False)]
    out = frame.merge(pd.DataFrame(rows), on="ID_test", validate="one_to_one")
    out["stage_eligible"] = out["crossed"] & (out["n_input_stages"] >= sc.min_input_stages)
    return out


def fit_all(train: pd.DataFrame, cfg, ext) -> dict:
    """Every frozen model, for both targets, fitted on `train` (development participants)."""
    feats = model_features(cfg, ext)
    stage_train = train[train["stage_eligible"]]
    out = {}
    for target in cfg.targets:
        for name, cols in feats.items():
            df = stage_train if name in TCD_MODELS else train
            df = with_acsm_input(df, target)
            if name == "acsm_cal":
                _, m = exp010.fit_predict("acsm_cal", df, df, target, exp010.load_config(Path("configs/exp010.json")))
            else:
                m, _ = fit_ridge(df[cols], df[target].to_numpy(), df["ID"].to_numpy(), cfg)
            p = export(m, cols)
            p.update({"train_tests": len(df), "train_participants": int(df["ID"].nunique())})
            ref = m.predict(df[cols].to_numpy() if name == "acsm_cal" else df[cols])
            np.testing.assert_allclose(predict_frozen(p, df), ref, rtol=1e-9, atol=1e-9)  # export is exact
            out[f"{name}|{target}"] = p
    return out


# ---------------------------------------------------------------- metrics and reports


def evaluate(pr: pd.DataFrame, cfg, pairs: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics, diffs = exp010.summarize(pr, cfg, pairs)
    first = pr.sort_values(["ID", "test_number"]).drop_duplicates(["target", "model", "ID"])
    ba = exp010.bland_altman(pr, set(first["ID_test"]))
    return metrics, diffs, ba


def predictions(frame: pd.DataFrame, frozen: dict, names: list[str], cfg) -> pd.DataFrame:
    rows = []
    for target in cfg.targets:
        X = with_acsm_input(frame, target)
        for name in names:
            rows.append(pd.DataFrame({"ID": frame["ID"], "ID_test": frame["ID_test"], "test_number": frame["test_number"],
                                      "fold": -1, "target": target, "model": name,
                                      "pred": predict_frozen(frozen[f"{name}|{target}"], X), "label": frame[target]}))
    return pd.concat(rows, ignore_index=True)


def statement(malaga: str, tcd: str) -> str:
    if malaga == "supported" and tcd == "supported":
        return "The gain from submaximal HR and speed replicates on unseen people and in a second lab."
    if malaga == "supported":
        return "The gain holds on unseen people from the same lab; transfer to another lab is not shown."
    if tcd == "supported":
        return "Unexpected: not shown in the same lab, but shown in the second lab. No claim that the method works generally."
    return "The development gain did not replicate; Phase 2's main claim is not confirmed."


def write_report(name: str, pr: pd.DataFrame, cfg, pairs, extra: dict, header: str) -> dict:
    metrics, diffs, ba = evaluate(pr, cfg, pairs)
    tables = REPORT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for k, df in {f"{name}_metrics": metrics, f"{name}_differences": diffs, f"{name}_bland_altman": ba, **extra}.items():
        df.to_csv(tables / f"{k}.csv", index=False, float_format="%.4f")
    prim = diffs.iloc[0]
    t = exp010._table
    models = list(dict.fromkeys(pr["model"]))
    d = diffs.assign(**{"MAE difference (95% CI)": [f"{a:+.3f} ({lo:+.3f} to {hi:+.3f})" for a, lo, hi in
                                                    zip(diffs["mae_diff"], diffs["lo"], diffs["hi"])]})
    text = f"""{header}

## Primary result (pre-registered, relative VO2 peak)

`{prim['model']}` − `{prim['versus']}`, participant-mean MAE: **{prim['mae_diff']:+.3f} mL/kg/min** (95%
participant bootstrap interval {prim['lo']:+.3f} to {prim['hi']:+.3f}). Verdict: **{prim['verdict']}**.

## Relative VO2 peak (mL/kg/min)

{t(exp010._metric_table(metrics, 'vo2peak_rel', models))}

## Absolute VO2 peak (L/min)

{t(exp010._metric_table(metrics, 'vo2peak_abs', models))}

## Paired differences (negative = first model better)

{t(d[['target', 'model', 'versus', 'MAE difference (95% CI)', 'verdict']])}

## Bland-Altman (first test per participant; prediction − measured)

{t(ba)}
"""
    for k, df in extra.items():
        text += f"\n## {k.replace('_', ' ')}\n\n{t(df)}\n"
    (REPORT / f"summary_{name}.md").write_text(text)
    return {"verdict": prim["verdict"], "mae_diff": float(prim["mae_diff"]), "lo": float(prim["lo"]), "hi": float(prim["hi"])}


# ---------------------------------------------------------------- gates


def committed(paths) -> bool:
    for path in paths:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0
        if not (tracked and clean):
            return False
    return True


def load_frozen(path: Path = FROZEN, hash_path: Path = FROZEN_HASH) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != hash_path.read_text().split()[0]:
        raise SystemExit(f"{path} does not match its recorded SHA-256")
    return json.loads(path.read_text())


def gate(dataset: str, confirm: bool) -> None:
    if not confirm:
        raise SystemExit("opening a sealed set needs --confirm-open")
    if not committed(PREREGISTERED):
        raise SystemExit("commit the Exp 013 pre-registration, code, tests and frozen models unchanged before opening")
    if (SEALED_MALAGA if dataset == "malaga" else SEALED_TCD).exists():
        raise SystemExit(f"{dataset} has already been opened once; Exp 013 does not re-run")
    if dataset == "tcd" and not SEALED_MALAGA.exists():
        raise SystemExit("open Málaga first (pre-registered order)")


def corrected_gate(dataset: str, confirm: bool) -> None:
    """Deviation 13.5: one corrected TCD re-run, only after the invalid first TCD run and Málaga."""
    if dataset != "tcd" or not confirm:
        raise SystemExit("the corrected re-run is `open tcd --confirm-open --corrected-rerun`")
    if not committed(PREREGISTERED):
        raise SystemExit("commit the deviation, code and tests unchanged before the corrected re-run")
    if not (SEALED_MALAGA.exists() and SEALED_TCD.exists()):
        raise SystemExit("the corrected re-run follows the Málaga run and the invalid first TCD run")
    if SEALED_TCD_CORRECTED.exists():
        raise SystemExit("the corrected TCD re-run has already been made; it does not run again")


def conclusion(malaga: dict, tcd: dict) -> str:
    return f"""# Experiment 013: conclusion

Two separately reported primary comparisons on relative VO2 peak (measured, not VO2 max).
Participant-mean MAE difference, confirmatory model minus demographics-only, with a paired 95%
participant-bootstrap interval:

| Validation | Result | Verdict |
| --- | --- | --- |
| **Within-laboratory** (Málaga sealed internal test set, 141 people) | {malaga['mae_diff']:+.3f} ({malaga['lo']:+.3f} to {malaga['hi']:+.3f}) | **{malaga['verdict']}** |
| **External laboratory** (TCD, corrected re-run, see deviation 13.5) | {tcd['mae_diff']:+.3f} ({tcd['lo']:+.3f} to {tcd['hi']:+.3f}) | **{tcd['verdict']}** |

{statement(malaga['verdict'], tcd['verdict'])}

The TCD result comes from a **corrected re-run after an invalid first opening** (height units;
deviations 13.4-13.5). One TCD label value was seen during preparation (deviation 13). Details:
`summary_malaga.md`, `summary_tcd_corrected.md`; the invalid run is kept in `summary_tcd.md`.
"""


def sentinel(path: Path, frozen_digest: str, result: dict) -> None:
    path.write_text(json.dumps({"opened": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": exp010._git_commit(),
                                "frozen_models_sha256": frozen_digest, "primary": result}, indent=2))


# ---------------------------------------------------------------- Málaga


def sealed_malaga_labels(raw_dir: Path, sub: pd.DataFrame, p2) -> pd.DataFrame:
    """Exp 009's label for the given tests only, from their full breaths (gas columns included)."""
    ids = set(sub["ID_test"])
    parts = [c[c["ID_test"].isin(ids)] for c in pd.read_csv(raw_dir / "malaga" / "test_measure.csv", chunksize=100_000)]
    meas = pd.concat(parts)
    rows = []
    for t in sub.itertuples(index=False):
        g = clean_breaths(meas[meas["ID_test"] == t.ID_test], p2)
        rows.append({"ID_test": t.ID_test, **peak_label(g, t.weight, t.age, p2)})
    return pd.DataFrame(rows)


def open_malaga(raw_dir: Path, exp009_dir: Path, frozen: dict, cfg, cfg10, p2, dry_run: bool = False) -> dict:
    tests = pd.read_parquet(exp009_dir / "malaga_tests.parquet")
    splits = pd.read_parquet(exp009_dir / "malaga_splits.parquet")
    eligible = tests[tests["exclusion"].isna()].merge(splits[["ID", "split"]], on="ID")
    if dry_run:  # development fold 0 stands in for the sealed participants
        ids = set(eligible.loc[eligible["split"].eq("0"), "ID_test"])
    else:
        ids = set(eligible.loc[eligible["split"].eq(SEALED), "ID_test"])
    frame, _ = malaga_frame(ids, tests, raw_dir, cfg10, p2)
    frame = frame.merge(sealed_malaga_labels(raw_dir, frame, p2), on="ID_test", validate="one_to_one")
    if dry_run:  # the label code must reproduce Exp 009's labels exactly
        ref = pd.read_parquet(exp009_dir / "malaga_dev_labels.parquet").set_index("ID_test").loc[frame["ID_test"]]
        np.testing.assert_allclose(frame["vo2peak_rel"], ref["vo2peak_rel"], rtol=1e-12)
    pr = predictions(frame, frozen, list(MALAGA_MODELS), cfg)
    counts = pd.DataFrame([{"tests": len(frame), "participants": frame["ID"].nunique(),
                            "female_share": frame.drop_duplicates("ID")["sex"].eq("F").mean(),
                            "maximal_share": (frame["rer_criterion"] & frame["hr_criterion"]).mean()}])
    name = "malaga_dryrun" if dry_run else "malaga"
    header = (f"# Experiment 013{' (DRY RUN on development fold 0)' if dry_run else ''}: Málaga internal test set\n\n"
              "Frozen models fitted on Málaga development participants only; no refitting. Label: measured VO2 peak.")
    return write_report(name, pr, cfg, [("ridge_DS", "ridge_D"), ("ridge_DS", "acsm_cal")], {f"{name}_cohort": counts}, header)


# ---------------------------------------------------------------- TCD


def tcd_unit_rule(values: pd.Series, weight: pd.Series) -> tuple[pd.Series, str]:
    """Relative VO2 peak from TCD's summary column, by the pre-registered unit rule."""
    med = float(values.median())
    if 20 <= med <= 100:
        return values.astype(float), "mL/kg/min"
    if 1 <= med <= 8:
        return values.astype(float) * 1000.0 / weight, "L/min (converted)"
    raise SystemExit(f"TCD vo2max median {med} fits neither unit; stopping as pre-registered")


def tcd_inputs(raw_dir: Path, exp009_dir: Path, p2, sc, ext) -> pd.DataFrame:
    """Stage features of Exp 009's eligible TCD tests. Reads no label."""
    tcd, stages = tcd_tests(raw_dir, p2)
    frozen_cohort = pd.read_parquet(exp009_dir / "tcd_tests.parquet")
    keep = tcd[tcd["exclusion"].isna()]
    assert set(keep["file"]) == set(frozen_cohort.loc[frozen_cohort["exclusion"].isna(), "file"])
    rows = [{"file": t.file, **stage_features(stages[t.file], t.age, sc.cutoff_share, sc.min_input_stages)}
            for t in keep.itertuples(index=False)]
    frame = keep.merge(pd.DataFrame(rows), on="file", validate="one_to_one")
    frame["sex_female"] = frame["sex"].str.upper().str.startswith("F").astype(float)
    frame["protocol_ramp"] = 0.0
    frame["ID_test"] = frame["file"]
    frame["test_number"] = frame.groupby("ID").cumcount()
    frame["height"] = height_cm(frame["height"])
    return frame


def height_cm(height: pd.Series) -> pd.Series:
    """Deviation 13.5: TCD records height in metres, Málaga in centimetres."""
    return height * 100.0 if float(height.median()) < 3.0 else height


def check_units(frame: pd.DataFrame, frozen_model: dict, ratio: float = 3.0) -> pd.DataFrame:
    """Deviation 13.5: before any label is read, every continuous input's median must lie within a
    factor `ratio` of the development training median; binary inputs must be 0/1. Stops otherwise."""
    rows = []
    for f, dev_median in frozen_model["impute_median"].items():
        x = frame[f].astype(float)
        if f in ("sex_female", "protocol_ramp"):
            ok = bool(x.dropna().isin([0.0, 1.0]).all())
            rows.append({"feature": f, "tcd_median": float(x.median()), "development_median": dev_median, "ok": ok})
        else:
            m = float(x.median())
            ok = dev_median / ratio <= m <= dev_median * ratio
            rows.append({"feature": f, "tcd_median": m, "development_median": dev_median, "ok": ok})
    out = pd.DataFrame(rows)
    if not out["ok"].all():
        raise SystemExit(f"input units do not match development data: {out.loc[~out['ok'], 'feature'].tolist()}")
    return out


def tcd_labels(raw_dir: Path, files: list[str]) -> pd.DataFrame:
    zf = zipfile.ZipFile(raw_dir / TCD_ZIP)
    summ = pd.read_excel(io.BytesIO(zf.read("data/Data_Summary.xlsx")), usecols=["file", "vo2max"])
    summ = summ[summ["file"].isin(files)]
    sheet3 = []
    for f in files:
        ws = openpyxl.load_workbook(io.BytesIO(zf.read(f"data/{f}")), read_only=True)["Sheet3"]
        first = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
        sheet3.append({"file": f, "sheet3_vo2max": pd.to_numeric(first[1], errors="coerce") if str(first[0]).strip().lower() == "vo2max" else np.nan})
    return summ.merge(pd.DataFrame(sheet3), on="file", how="right")


def open_tcd(raw_dir: Path, exp009_dir: Path, frozen: dict, cfg, p2, sc, ext, name: str = "tcd") -> dict:
    frame = tcd_inputs(raw_dir, exp009_dir, p2, sc, ext)
    tables = REPORT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    cols = ["age", "weight", "height", "sex_female"] + list(ext["features"])
    frame[cols].describe(percentiles=[0.1, 0.5, 0.9]).T.reset_index(names="feature").to_csv(
        tables / f"{name}_inputs_before_labels.csv", index=False, float_format="%.4f")  # written before any label is read
    units = check_units(frame, frozen["ridge_DS_stage_ext|vo2peak_rel"])  # stops before labels on a mismatch
    units.to_csv(tables / f"{name}_unit_check.csv", index=False, float_format="%.4f")
    lab = tcd_labels(raw_dir, frame["file"].tolist())
    frame = frame.merge(lab, on="file", validate="one_to_one")
    # Deviation 13.2: a non-numeric entry (e.g. a censored '>40.8') is not a measurement; it is
    # treated as a missing label (excluded and counted), the pre-registered rule for missing labels.
    numeric = pd.to_numeric(frame["vo2max"], errors="coerce")
    n_non_numeric = int((numeric.isna() & frame["vo2max"].notna()).sum())
    frame["vo2max"] = numeric
    n_missing = int(frame["vo2max"].isna().sum())
    frame = frame[frame["vo2max"].notna()].reset_index(drop=True)
    frame["vo2peak_rel"], unit = tcd_unit_rule(frame["vo2max"], frame["weight"])
    frame["vo2peak_abs"] = frame["vo2peak_rel"] * frame["weight"] / 1000.0
    agree = pd.DataFrame([{"unit_rule": unit, "label_missing_excluded": n_missing, "of_which_non_numeric": n_non_numeric,
                           "tests": len(frame),
                           "participants": frame["ID"].nunique(),
                           "sheet3_available": int(frame["sheet3_vo2max"].notna().sum()),
                           "sheet3_equal_within_0.1": float((frame["vo2max"] - frame["sheet3_vo2max"]).abs().le(0.1).mean())}])
    pr = predictions(frame, frozen, list(TCD_MODELS), cfg)
    header = ("# Experiment 013: TCD (external)\n\nFrozen external models fitted on the 572 stage-eligible Málaga "
              "development tests only; no refitting or recalibration. Label: TCD's reported VO2 peak.")
    by_sex = pr.assign(sex=pr["ID_test"].map(frame.set_index("ID_test")["sex"]), ae=(pr["pred"] - pr["label"]).abs(),
                       e=pr["pred"] - pr["label"]).groupby(["target", "model", "sex"]).agg(
        tests=("ae", "size"), mae_tests=("ae", "mean"), mean_error=("e", "mean")).reset_index()
    return write_report(name, pr, cfg, [("ridge_DS_stage_ext", "ridge_D_stage")],
                        {f"{name}_label_check": agree, f"{name}_by_sex": by_sex, f"{name}_unit_check": units}, header)


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["freeze", "dry-run", "open"])
    ap.add_argument("dataset", nargs="?", choices=["malaga", "tcd"])
    ap.add_argument("--confirm-open", action="store_true")
    ap.add_argument("--corrected-rerun", action="store_true", help="deviation 13.5: the one corrected TCD re-run")
    ap.add_argument("--config", type=Path, default=Path("configs/exp013.json"))
    ap.add_argument("--exp010-config", type=Path, default=Path("configs/exp010.json"))
    ap.add_argument("--phase2-config", type=Path, default=Path("configs/exp009.json"))
    ap.add_argument("--exp009-dir", type=Path, default=Path("data/phase2/exp009"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/phase2"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg, sc = load_config(args.config)
    ext = json.loads(args.config.read_text())["external_model"]
    cfg10 = exp010.load_config(args.exp010_config)
    p2, hashes = load_phase2_config(args.phase2_config)
    verify_raw(args.raw_dir, {k: v for k, v in hashes.items() if k.startswith("malaga/")})

    if args.command in ("freeze", "dry-run"):
        tests = pd.read_parquet(args.exp009_dir / "malaga_tests.parquet")
        splits = pd.read_parquet(args.exp009_dir / "malaga_splits.parquet")
        dev = exp010.dev_cohort(tests, splits, cfg.dev_folds)
        if args.command == "dry-run":
            dev = dev[dev["fold"] != 0]
        frame, breaths = malaga_frame(set(dev["ID_test"]), tests, args.raw_dir, cfg10, p2)
        frame = stage_columns(frame, breaths, sc)
        labels = pd.read_parquet(args.exp009_dir / "malaga_dev_labels.parquet")
        frame = frame.merge(labels.drop(columns="ID"), on="ID_test", validate="one_to_one")
        frozen = fit_all(frame, cfg, ext)
        if args.command == "freeze":
            FROZEN.write_text(json.dumps({"_note": "Exp 013 frozen models: parameters fitted on Malaga development "
                                          "participants only (no participant rows).", "models": frozen}, indent=1))
            FROZEN_HASH.write_text(f"{sha256(FROZEN)}  {FROZEN}\n")
            log.info("frozen %d models; SHA-256 %s", len(frozen), sha256(FROZEN))
        else:
            r = open_malaga(args.raw_dir, args.exp009_dir, frozen, cfg, cfg10, p2, dry_run=True)
            log.info("dry run (development fold 0): %s", r)
        return

    if args.corrected_rerun:
        corrected_gate(args.dataset, args.confirm_open)
    else:
        gate(args.dataset, args.confirm_open)
    frozen = load_frozen()["models"]
    digest = sha256(FROZEN)
    if args.corrected_rerun:
        r = open_tcd(args.raw_dir, args.exp009_dir, frozen, cfg, p2, sc, ext, name="tcd_corrected")
        sentinel(SEALED_TCD_CORRECTED, digest, r)
        m = json.loads(SEALED_MALAGA.read_text())["primary"]
        (REPORT / "summary.md").write_text(conclusion(m, r))
        log.info("TCD corrected re-run: %s", r)
        return
    if args.dataset == "malaga":
        r = open_malaga(args.raw_dir, args.exp009_dir, frozen, cfg, cfg10, p2)
        sentinel(SEALED_MALAGA, digest, r)
    else:
        r = open_tcd(args.raw_dir, args.exp009_dir, frozen, cfg, p2, sc, ext)
        sentinel(SEALED_TCD, digest, r)
        m = json.loads(SEALED_MALAGA.read_text())["primary"]["verdict"]
        (REPORT / "summary.md").write_text(f"# Experiment 013: conclusion\n\nMálaga internal: **{m}**. TCD: "
                                           f"**{r['verdict']}**.\n\n{statement(m, r['verdict'])}\n\nDetails: "
                                           "`summary_malaga.md`, `summary_tcd.md`.\n")
    log.info("%s opened once: %s", args.dataset, r)


if __name__ == "__main__":
    main()
