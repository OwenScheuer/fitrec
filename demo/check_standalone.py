"""Gate for the browser port: demo/standalone.py, from the bundle alone, must reproduce own_runs.py.

Feeds Owen's Garmin runs (the ones the frozen quality rules keep, thinned and shifted exactly
as own_runs.py does) to the standalone predictor and compares every sample's population and
personalised prediction with own_runs.py's output. Stops with a non-zero exit on any gap
above TOL_BPM.

    .venv/bin/python demo/own_runs.py --out data/demo/own_runs/reference.json
    .venv/bin/python demo/export_bundle.py --out data/demo/hr_bundle.json
    .venv/bin/python demo/check_standalone.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOL_BPM = 0.01


def module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "demo" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    own, st = module("own_runs"), module("standalone")
    ref = json.loads((ROOT / "data/demo/own_runs/reference.json").read_text())
    bundle = st.load_bundle(ROOT / "data/demo/hr_bundle.json")

    hr_recs, meta_recs, _ = own.garmin_records()
    rows = own.owen_rows(hr_recs, meta_recs)
    keep = set(rows.loc[rows[f"comparable_{own.PRIMARY_TIER}"], "id"])
    runs = [{"id": r["id"], "ts": r["timestamp"], "hr": r["heart_rate"], "lat": r["latitude"],
             "lon": r["longitude"], "alt": r["altitude"]} for r in hr_recs if r["id"] in keep]
    got = {p["id"]: p for p in st.predict(runs, bundle)}

    worst = 0.0
    for r in ref["runs"]:
        p = got.get(r["id"])
        if p is None:
            print(f"run {r['id']}: missing from standalone output")
            return 1
        o = np.argsort(p["t"], kind="stable")
        gaps = {}
        for key in ("population", "personalised", "hr"):
            a = np.array([np.nan if v is None else v for v in r[key]], dtype=float)
            b = np.asarray(p[key], dtype=float)[o]
            gaps[key] = float(np.nanmax(np.abs(a - b))) if len(a) == len(b) else np.inf
        if r["prior_runs"] != p["prior_runs"]:
            gaps["prior_runs"] = np.inf
        worst = max(worst, *gaps.values())
        print(f"run {r['id']}: " + "  ".join(f"{k} {v:.3f}" for k, v in gaps.items()))
    extra = set(got) - {r["id"] for r in ref["runs"]}
    if extra:
        print(f"standalone predicted runs own_runs did not: {sorted(extra)}")
        return 1
    # Reference values are rounded to 0.1 bpm, so a faithful port differs by at most 0.05.
    ok = worst <= 0.05 + TOL_BPM
    print(f"largest gap {worst:.3f} bpm: {'MATCH' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
