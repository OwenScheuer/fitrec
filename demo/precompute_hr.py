"""Run live HR inference for workouts ahead of a demo and save the results to data/demo/cache/.

    .venv/bin/python demo/precompute_hr.py              # the fixed-seed default workout
    .venv/bin/python demo/precompute_hr.py 123 456      # specific fold-0 workout ids

The app labels these as saved outputs of a live run, not as live inference.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]
import os; os.chdir(ROOT)
import json, time
import hr_backend, player

pipe = hr_backend.build_pipeline()
ids = [int(a) for a in sys.argv[1:]] or [hr_backend.default_workout_id(pipe)]
out = ROOT / "data" / "demo" / "cache"; out.mkdir(parents=True, exist_ok=True)
for wid in ids:
    r = hr_backend.predict(pipe, wid)
    r["computed_at"] = time.strftime("%Y-%m-%d %H:%M")
    (out / f"hr_{wid}.json").write_text(json.dumps(player._clean(r)))
    print(wid, "fit4 %.3f personalised %.3f" % (r["maes"]["fit4"], r["maes"]["personalised"]),
          "matches dry run" if r["check"]["ok"] else "MISMATCH")
