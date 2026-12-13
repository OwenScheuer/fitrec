"""Mode B backend: submaximal VO2 peak estimation on one Málaga development participant.

Model: Exp 010's `ridge_DS` (demographics + four submaximal HR/speed features), refitted here
for the participant's development fold exactly as Exp 010's `cross_validate` did: trained only on
the other four development folds, so the displayed participant was never seen in training. The
refit is deterministic (participant-grouped inner CV for the ridge penalty) and is checked against
Exp 010's saved out-of-fold prediction for this test. The frozen Exp 013 model (fitted on all
development participants) is not used, because it would be an in-sample prediction here.

Data separation:
  * Inputs: the participant's age, sex, weight and height, and breaths read through
    `fitrec.vo2.features.load_dev_breaths`, which parses only time, speed and HR. The four
    submaximal features are recomputed from those breaths with Exp 010's `window_features`
    (causal 85% HRmax cutoff) and checked against Exp 010's saved features.
  * Display only: the full breath table with VO2, read separately, and the VO2 peak label
    computed with Exp 009's `peak_label` (highest mean of 10 consecutive valid breaths).
    Neither is passed to the model.
  * Sealed participants (Málaga internal test set) are refused before any breath is read.
    TCD is never opened.

Exp 011 values shown in the exploratory overlay are read from its saved out-of-fold predictions;
they are not recomputed here.
"""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from fitrec.vo2 import exp010
from fitrec.vo2.data import MALAGA_DIR, SEALED, clean_breaths, exercise_end, load_config as load_p2, peak_label, tanaka
from fitrec.vo2.features import FEATURES, causal_cutoff, load_dev_breaths, window_features

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "phase2"
P2 = ROOT / "data" / "phase2"
DEMO_SEED = 0            # fixed seed for the default participant draw (not chosen by error)
TARGET = "vo2peak_rel"
MODEL = "ridge_DS"
TOLERANCE = 1e-6         # mL/kg/min, allowed gap to Exp 010's saved prediction
EXP011_BUDGETS = ["120s", "180s", "300s", "full"]


@lru_cache(maxsize=1)
def settings():
    p2, _ = load_p2(ROOT / "configs" / "exp009.json")
    cfg = exp010.load_config(ROOT / "configs" / "exp010.json")
    return p2, cfg


@lru_cache(maxsize=1)
def frame() -> pd.DataFrame:
    """Exp 010's development table (631 tests, folds 0-4); the model's training data."""
    f = pd.read_parquet(P2 / "exp010" / "features.parquet")
    splits = pd.read_parquet(P2 / "exp009" / "malaga_splits.parquet")
    sealed = set(splits.loc[splits["split"] == SEALED, "ID"])
    if set(f["ID"]) & sealed:
        raise RuntimeError("a sealed participant appears in the development table")
    return f


def eligible_tests() -> list[str]:
    """Development test ids, in a fixed order (sorted by participant, then test number)."""
    f = frame().sort_values(["ID", "test_number"])
    return f["ID_test"].tolist()


def default_test() -> str:
    """One development test drawn uniformly with a fixed seed."""
    tests = eligible_tests()
    return tests[int(np.random.default_rng(DEMO_SEED).integers(len(tests)))]


def _row(test_id: str) -> pd.Series:
    f = frame()
    hit = f[f["ID_test"] == test_id]
    if len(hit) != 1:
        raise ValueError(f"{test_id} is not an eligible Málaga development test")
    return hit.iloc[0]


def model_inputs(test_id: str) -> dict:
    """Everything the model sees for this test, recomputed from raw HR and speed only."""
    p2, cfg = settings()
    r = _row(test_id)
    g = load_dev_breaths(RAW, {test_id}, p2.hr_range)[test_id]          # time, Speed, HR only
    feats = window_features(g, r["age"], p2.cutoff_share, p2.hr_smooth_breaths, p2.running_speed_kmh,
                            cfg.hr_start_breaths, p2.ramp_step_kmh)
    cut_idx = causal_cutoff(g, r["age"], p2.cutoff_share, p2.hr_smooth_breaths)
    saved = {k: float(r[k]) for k in FEATURES + ["cutoff_time"]}
    match = all((np.isnan(feats[k]) and np.isnan(v)) or abs(feats[k] - v) < 1e-9 for k, v in saved.items())
    demo = {"age": float(r["age"]), "sex_female": float(r["sex_female"]), "weight": float(r["weight"]),
            "height": float(r["height"])}
    # Which breaths each feature is computed from (same selections as window_features), for display.
    before = g.iloc[:cut_idx]
    hr_valid = before["HR"].dropna()
    run = before[(before["Speed"] >= p2.running_speed_kmh) & before["HR"].notna()]
    sources = {
        "hr_start_t": before.loc[hr_valid.index[:cfg.hr_start_breaths], "time"].to_numpy(float),
        "hr_start_hr": hr_valid.iloc[:cfg.hr_start_breaths].to_numpy(float),
        "slope_t": run["time"].to_numpy(float), "slope_hr": run["HR"].to_numpy(float),
        "slope_speed": run["Speed"].to_numpy(float),
        "speed_cut_t": g["time"].iloc[cut_idx - p2.hr_smooth_breaths + 1: cut_idx + 1].to_numpy(float),
        "running_kmh": p2.running_speed_kmh,
    }
    return {"features": {**demo, **{k: feats[k] for k in FEATURES}}, "cutoff_time": feats["cutoff_time"],
            "sources": sources,
            "cutoff_idx": cut_idx, "breaths_used": int(cut_idx), "features_match_exp010": match,
            "hr_threshold": p2.cutoff_share * float(tanaka(r["age"]))}


def predict(test_id: str) -> dict:
    """Refit ridge_DS on the other development folds and predict this test (real inference)."""
    _, cfg = settings()
    r = _row(test_id)
    f = frame()
    tr = f[f["fold"] != r["fold"]]
    if int(r["ID"]) in set(tr["ID"]):
        raise RuntimeError("participant appears in the training folds")
    inp = model_inputs(test_id)
    te = pd.DataFrame([inp["features"]])        # no label column: the model cannot see it
    t0 = time.perf_counter()
    pred, m = exp010.fit_predict(MODEL, tr, te, TARGET, cfg)
    fit_ms = (time.perf_counter() - t0) * 1000
    saved = pd.read_parquet(P2 / "exp010" / "predictions.parquet")
    hit = saved[(saved["ID_test"] == test_id) & (saved["model"] == MODEL) & (saved["target"] == TARGET)]
    saved_pred = float(hit["pred"].iloc[0])
    return {"pred": float(pred[0]), "fit_ms": fit_ms, "fold": int(r["fold"]), "alpha": m.best_params_["ridge__alpha"],
            "train_tests": len(tr), "train_participants": int(tr["ID"].nunique()), "saved_pred": saved_pred,
            "matches_exp010": abs(float(pred[0]) - saved_pred) <= TOLERANCE, **inp}


def recording(test_id: str) -> dict:
    """The full recorded test for display, including VO2, plus the label and where it sits.
    Display only: nothing here is passed to `predict`."""
    p2, _ = settings()
    r = _row(test_id)
    parts = [c[c["ID_test"] == test_id] for c in
             pd.read_csv(RAW / MALAGA_DIR / "test_measure.csv", usecols=["time", "Speed", "HR", "VO2", "VCO2", "ID_test"],
                         chunksize=200_000)]
    g = clean_breaths(pd.concat(parts, ignore_index=True), p2)
    label = peak_label(g, r["weight"], r["age"], p2)
    # Where the label sits: the same rolling window peak_label maximises.
    ex = g[g["time"] <= exercise_end(g)]
    valid = ex.dropna(subset=["VO2", "VCO2"]).reset_index(drop=True)
    roll = valid["VO2"].rolling(p2.label_breaths, min_periods=p2.label_breaths).mean()
    i = int(roll.idxmax())
    assert abs(roll.iloc[i] / r["weight"] - label["vo2peak_rel"]) < 1e-9
    assert abs(label["vo2peak_rel"] - r[TARGET]) < 1e-9, "label differs from Exp 009's saved label"
    hr_ex = ex["HR"]
    return {
        "time_s": g["time"].to_numpy(float),
        "hr": g["HR"].to_numpy(float),
        "speed": g["Speed"].to_numpy(float),
        "vo2_rel": (g["VO2"] / r["weight"]).to_numpy(float),
        "label": label["vo2peak_rel"],
        "label_start_s": float(valid["time"].iloc[i - p2.label_breaths + 1]),
        "label_end_s": float(valid["time"].iloc[i]),
        "exercise_end_s": float(exercise_end(g)),
        "hr_peak": float(hr_ex.max()),
        "hr_peak_s": float(ex.loc[hr_ex.idxmax(), "time"]),
        "rer_peak": label["rer_peak"],
        "maximal": bool(r["maximal"]),
        "participant": {"ID": int(r["ID"]), "test": test_id, "age": float(r["age"]), "sex": r["sex"],
                        "weight": float(r["weight"]), "height": float(r["height"]), "protocol": r["protocol"],
                        "fold": int(r["fold"])},
    }


def exp011_points(test_id: str, t0: float) -> list[dict]:
    """Exp 011's saved out-of-fold ridge_DS_budget predictions for this test, placed at the end
    of each input window. Exploratory, precomputed, not refitted here."""
    pr = pd.read_parquet(P2 / "exp011" / "predictions.parquet")
    win = pd.read_parquet(P2 / "exp011" / "windows.parquet")
    out = []
    for b in EXP011_BUDGETS:
        p = pr[(pr["ID_test"] == test_id) & (pr["target"] == TARGET) & (pr["model"] == f"ridge_DS_budget@{b}")]
        w = win[(win["ID_test"] == test_id) & (win["budget"] == b)]
        if len(p) == 1 and len(w) == 1:
            out.append({"budget": b, "pred": float(p["pred"].iloc[0]), "t": t0 + float(w["window_s"].iloc[0]),
                        "capped": bool(w["capped"].iloc[0])})
    return out


def dev_aggregate() -> dict:
    """Exp 010's out-of-fold participant-mean MAE for ridge_DS and ridge_D (development)."""
    pr = pd.read_parquet(P2 / "exp010" / "predictions.parquet")
    pr = pr[pr["target"] == TARGET]
    out = {}
    for m in ("ridge_DS", "ridge_D"):
        x = pr[pr["model"] == m]
        out[m] = float((x["pred"] - x["label"]).abs().groupby(x["ID"]).mean().mean())
    return out
