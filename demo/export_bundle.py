"""Freeze the Exp 008 fold-0 heart-rate model into one self-contained JSON bundle.

The bundle holds only fitted parameters, never data: the two population ridges (fit3 and
fit4: standardisation means/scales and coefficients), the offset shrinkage k, the MLP
input scaling (per-feature mean, std and which columns get a missing indicator), the three
MLPs' weights, and the frozen settings the features are built with. With it, a person's
own runs are enough to reproduce `demo/own_runs.py`'s predictions (see demo/standalone.py),
so the browser demo needs no dataset.

Nothing is trained: the ridges and the scaling are refitted deterministically exactly as
`scripts/demo_inference.py` does, and the networks are loaded read-only. Before writing,
dataset workout 306107793 must reproduce the dry run's saved MAEs.

    .venv/bin/python demo/export_bundle.py --out data/demo/hr_bundle.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import logging
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fitrec.config import EligibilityConfig
from fitrec.hr.boosting import VARIANTS, feature_names
from fitrec.hr.features import FEATURES, FeatureConfig
from fitrec.hr.history import SPEED_BANDS_KMH
from fitrec.sequences import EARTH_RADIUS_KM

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("demo_inference", ROOT / "scripts" / "demo_inference.py")
di = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(di)

CHECK_ID = 306107793
log = logging.getLogger("export_bundle")


def floats(a) -> list:
    """Full-precision floats (repr round-trips), so the bundle reproduces Python exactly."""
    return [float(v) for v in np.asarray(a, dtype=np.float64).ravel()]


def ridge(fit) -> dict:
    m = fit.model
    return {"mean": floats(m.mean_), "scale": floats(m.scale_), "coef": floats(m.coef_)}


def network(model) -> dict:
    sd = model.state_dict()
    linear = sorted({k.rsplit(".", 1)[0] for k in sd if k.startswith("net.") and k.endswith(".weight")},
                    key=lambda k: int(k.split(".")[1]))
    layers = [{"shape": list(sd[f"{k}.weight"].shape), "W": floats(sd[f"{k}.weight"].numpy()),
               "b": floats(sd[f"{k}.bias"].numpy())} for k in linear]
    return {"layers": layers, "hr_mean": float(sd["hr_mean"]), "hr_std": float(sd["hr_std"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    di.safe_output(args.out)

    cfg8, cfg3, cfg4, params = di.load_settings()
    sh, ctx = di.build_fold(cfg3, cfg4)
    boosted = di.Boosted(sh, ctx, cfg4, params["A"], params["B"])
    prep = di.rebuild_feature_scaling(sh, ctx, boosted, cfg3, cfg4)
    models = di.load_networks(len(prep.mean) + len(prep.missing), cfg8, cfg3)

    j = di.choose_workout(ctx.ts, CHECK_ID)
    p = di.predict_workout(j, sh, ctx, boosted, prep, models)
    t = ctx.ts.targets.reset_index(drop=True).iloc[j]
    di.verify(t["userId"], t["id"], di.weighted_mae(p["actual"], p["baseline_fit4"], p["weight"]),
              di.weighted_mae(p["actual"], p["personalised"], p["weight"]))

    fcfg = FeatureConfig()
    grid = lambda g: {"speed_edges": floats(g.speed_edges), "grade_edges": floats(g.grade_edges),
                      "elapsed_edges": floats(g.elapsed_edges)}
    match = lambda m: {"decay_days": float(m.decay_days), "route_weight": float(m.route_weight),
                       "bandwidths": floats(m.bandwidths), "kappa": float(m.kappa)}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    bundle = {
        "about": "FitRec Exp 008 dry-run model (development fold 0): fitted parameters only, no data.",
        "generated": dt.date.today().isoformat(), "commit": commit,
        "check": {"workout": CHECK_ID, "reproduced": True},
        "features": list(FEATURES), "mlp_features": feature_names(VARIANTS["GBM"]),
        "settings": {
            "feature": {k: (floats(v) if isinstance(v, tuple) else float(v)) for k, v in asdict(fcfg).items()},
            "earth_radius_km": EARTH_RADIUS_KM,
            "speed_bands_kmh": [float(v) if np.isfinite(v) else None for v in SPEED_BANDS_KMH],
            "window_days": float(EligibilityConfig().window_days),
            "max_tokens": int(cfg3.max_tokens), "route_radius_km": float(cfg3.route_radius_km),
            "token_decay_days": float(cfg4.boost.token_decay_days),
            "grid_a": grid(cfg4.grid_a), "grid_b": grid(cfg4.grid_b),
            "match_a": match(params["A"]), "match_b": match(params["B"]),
        },
        "fit3": ridge(ctx.fit3), "fit4": ridge(ctx.fit4), "k": float(ctx.fit3.k),
        "prep": {"mean": floats(prep.mean), "std": floats(prep.std), "missing": [int(v) for v in prep.missing]},
        "nets": [network(m) for m in models],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, separators=(",", ":")))
    log.info("wrote %s (%.0f KB, %d MLP inputs)", args.out, args.out.stat().st_size / 1024,
             len(prep.mean) + len(prep.missing))


if __name__ == "__main__":
    main()
