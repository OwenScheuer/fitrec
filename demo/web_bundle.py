"""Compact the frozen HR bundle for the browser: MLP weights as base64 little-endian float32.

The networks run in float32 (demo/standalone.py casts every weight to float32), so this loses
nothing. Ridge coefficients, the input scaling and the settings stay as full-precision JSON.
Also writes the fixture the JS check uses: Owen's quality-passing Garmin runs, thinned and
shifted exactly as own_runs.py does (git-ignored, under data/).

    .venv/bin/python demo/web_bundle.py
"""
from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/demo/hr_bundle.json"
OUT = ROOT / "data/demo/hr_bundle_web.json"
FIXTURE = ROOT / "data/demo/own_runs/fixture_runs.json"
QUALITY = ROOT / "data/demo/own_runs/fixture_quality.json"


def f32(values) -> str:
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode()


def main() -> None:
    b = json.loads(SRC.read_text())
    for net in b["nets"]:
        for layer in net["layers"]:
            layer["W"], layer["b"] = f32(layer["W"]), f32(layer["b"])
    b["weights_encoding"] = "base64 little-endian float32"
    OUT.write_text(json.dumps(b, separators=(",", ":")))
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1024:.0f} KB (was {SRC.stat().st_size / 1024:.0f} KB)")

    spec = importlib.util.spec_from_file_location("own_runs", ROOT / "demo/own_runs.py")
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    hr_recs, meta_recs, _ = own.garmin_records()
    rows = own.owen_rows(hr_recs, meta_recs)
    keep = set(rows.loc[rows[f"comparable_{own.PRIMARY_TIER}"], "id"])
    runs = [{"id": r["id"], "ts": r["timestamp"], "hr": r["heart_rate"], "lat": r["latitude"],
             "lon": r["longitude"], "alt": r["altitude"]} for r in hr_recs if r["id"] in keep]
    FIXTURE.write_text(json.dumps(runs))
    print(f"{FIXTURE.relative_to(ROOT)}: {len(runs)} runs")

    # Every run with its summary values and the pipeline's decision, for quality.js.
    by_id = rows.set_index("id")
    stats = ["hr_invalid_fraction", "gps_speed_moving_kmh", "gps_speed_cv", "pause_fraction",
             "gps_jump_fraction", "gps_path_km_nojump", "alt_invalid_fraction", "span_s"]
    every = []
    for r, m in zip(hr_recs, meta_recs):
        row = by_id.loc[r["id"]]
        reason = row["first_exclusion_reason"]
        every.append({"id": r["id"], "ts": r["timestamp"], "hr": r["heart_rate"], "lat": r["latitude"],
                      "lon": r["longitude"], "alt": r["altitude"],
                      "summary": {"duration_s": m["duration"], "distance_km": m["distance"], "ascent_m": m["ascent"]},
                      "python": {"comparable": bool(row[f"comparable_{own.PRIMARY_TIER}"]),
                                 "reason": None if pd.isna(reason) else str(reason),
                                 **{k: (None if pd.isna(row[k]) else float(row[k])) for k in stats}}})
    QUALITY.write_text(json.dumps(every))
    print(f"{QUALITY.relative_to(ROOT)}: {len(every)} runs with the pipeline's decisions")


if __name__ == "__main__":
    main()
