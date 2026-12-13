"""Mode A backend: Exp 008 dry-run, development fold 0, personalised heart-rate prediction.

Everything here is a thin wrapper around `scripts/demo_inference.py`, which is imported
unchanged. That script rebuilds the dry run's fold-0 setup from the training split only
(it refuses to continue if a non-training row is loaded), refits the two ridge baselines and
the MLP input scaling deterministically, and loads the three trained MLPs read-only from
data/experiments/exp008_dryrun/cache/nets_fold0.pt. No network weights are fitted and nothing
is written to disk.

Inference is real: `predict(workout_id)` runs the three MLPs on the workout's features every
time it is called (the Streamlit app caches the result per workout id).
"""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("demo_inference", ROOT / "scripts" / "demo_inference.py")
di = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(di)

# Column positions in the per-sample input matrix (fitrec.hr.features.build_inputs):
# (elapsed, elapsed^2, v30, v120, v600, v120^2, g60, g300, g60*v120, v600*elapsed)
COL_SPEED_V30 = 2   # GPS speed, km/h, 30 s exponential smoothing
COL_GRADE_G60 = 6   # grade (rise/run), 60 s exponential smoothing


@dataclass
class Pipeline:
    sh: object
    ctx: object
    boosted: object
    prep: object
    models: list
    build_seconds: float


def build_pipeline() -> Pipeline:
    """The fold-0 setup, exactly as demo_inference.main builds it (about a minute)."""
    if not di.CHECKPOINT.exists() or not di.SAVED_METRICS.exists():
        raise FileNotFoundError("missing Exp 008 dry-run artefacts in data/experiments/exp008_dryrun/")
    t0 = time.perf_counter()
    cfg8, cfg3, cfg4, params = di.load_settings()
    sh, ctx = di.build_fold(cfg3, cfg4)
    boosted = di.Boosted(sh, ctx, cfg4, params["A"], params["B"])
    prep = di.rebuild_feature_scaling(sh, ctx, boosted, cfg3, cfg4)
    models = di.load_networks(len(prep.mean) + len(prep.missing), cfg8, cfg3)
    return Pipeline(sh, ctx, boosted, prep, models, time.perf_counter() - t0)


def eligible_workouts(pipe: Pipeline) -> pd.DataFrame:
    """Fold-0 v2 target workouts (all development-split athletes), in the script's order."""
    t = pipe.ctx.ts.targets.reset_index(drop=True)
    return t[["userId", "id"]].assign(index=np.arange(len(t)))


def default_workout_id(pipe: Pipeline) -> int:
    """The script's fixed-seed draw (DEMO_SEED = 0); not chosen for how well it does."""
    j = di.choose_workout(pipe.ctx.ts, None)
    return int(pipe.ctx.ts.targets.reset_index(drop=True)["id"].iloc[j])


def predict(pipe: Pipeline, workout_id: int) -> dict:
    """Run the models on one workout and check the MAEs against the dry run's saved values."""
    ts = pipe.ctx.ts
    j = di.choose_workout(ts, int(workout_id))
    target = ts.targets.reset_index(drop=True).iloc[j]

    t0 = time.perf_counter()
    p = di.predict_workout(j, pipe.sh, pipe.ctx, pipe.boosted, pipe.prep, pipe.models)
    infer_ms = (time.perf_counter() - t0) * 1000

    # Speed and grade shown on screen are the model's own smoothed inputs for these samples.
    idx = np.flatnonzero(ts.in_target)[ts.t_idx == j]
    X = pipe.sh.samples.X[idx]

    maes = {name: di.weighted_mae(p["actual"], p[key], p["weight"])
            for name, key in (("fit4", "baseline_fit4"), ("fit3", "ridge_fit3"), ("personalised", "personalised"))}
    check = verify(int(target["userId"]), int(target["id"]), maes)
    order = np.argsort(p["elapsed_min"], kind="stable")
    return {
        "workout_id": int(target["id"]),
        "user_id": int(target["userId"]),
        "infer_ms": infer_ms,
        "elapsed_min": p["elapsed_min"][order].astype(float),
        "weight": p["weight"][order].astype(float),
        "actual": p["actual"][order].astype(float),
        "baseline": p["baseline_fit4"][order].astype(float),
        "personalised": p["personalised"][order].astype(float),
        "speed_kmh": X[order, COL_SPEED_V30].astype(float),
        "grade_pct": 100.0 * X[order, COL_GRADE_G60].astype(float),
        "maes": maes,
        "check": check,
    }


def verify(user_id: int, workout_id: int, maes: dict) -> dict:
    """Same comparison as demo_inference.verify, returned instead of printed."""
    saved = pd.read_parquet(di.SAVED_METRICS)
    hit = saved[(saved["userId"] == user_id) & (saved["id"] == workout_id)]
    if len(hit) != 1:
        return {"ok": False, "reason": "workout not in the dry run's saved metrics"}
    expected = {"fit4": float(hit["population_ridge"].iloc[0]), "personalised": float(hit[di.CHOSEN.name].iloc[0])}
    gaps = {k: abs(maes[k] - v) for k, v in expected.items()}
    return {"ok": max(gaps.values()) <= di.TOLERANCE_BPM, "saved": expected, "gaps": gaps,
            "tolerance": di.TOLERANCE_BPM}


def fold0_aggregate() -> dict:
    """Athlete-mean MAE over every fold-0 target, read from the dry run's saved per-workout
    metrics (development data; not the held-out test set)."""
    saved = pd.read_parquet(di.SAVED_METRICS)
    per_athlete = saved.groupby("userId")[["population_ridge", di.CHOSEN.name]].mean()
    return {"workouts": len(saved), "athletes": int(saved["userId"].nunique()),
            "population_ridge": float(per_athlete["population_ridge"].mean()),
            "personalised": float(per_athlete[di.CHOSEN.name].mean())}
