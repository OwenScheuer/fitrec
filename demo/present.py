"""Terminal entry point for a recorded demonstration.

    demo/fitrec-demo vo2              # VO2peak: real inference in the terminal, then the dashboard
    demo/fitrec-demo hr               # heart rate: saved output of an earlier live run, verified
    demo/fitrec-demo hr --live        # heart rate: rebuild fold 0 and run the networks (~4 min)
    demo/fitrec-demo vo2 --id 446_1   # another development test

Every line printed reports a step that actually ran, with its real result and timing. Then the
dashboard is started (or reused if it is already running) and opened on the same mode and id,
where playback starts automatically.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]
os.chdir(ROOT)
PORT = 8501
LOG = ROOT / "data" / "demo" / "streamlit.log"

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
def c(code, s): return f"\033[{code}m{s}\033[0m" if COLOR else s
dim = lambda s: c("2", s)
bold = lambda s: c("1", s)
blue = lambda s: c("38;5;33", s)
purple = lambda s: c("38;5;135", s)
green = lambda s: c("38;5;77", s)
red = lambda s: c("38;5;203", s)

T0 = time.perf_counter()


def step(text: str) -> float:
    print(f"{dim(f'{time.perf_counter() - T0:6.1f}s')}  {text}", flush=True)
    return time.perf_counter()


def ok(text: str) -> None:
    print(f"{' ' * 8}{green('✓')} {text}", flush=True)


def detail(text: str) -> None:
    print(f"{' ' * 10}{dim(text)}", flush=True)


def header(title: str, sub: str) -> None:
    print()
    print(bold(title))
    print(dim(sub))
    print()


# ----------------------------------------------------------------------------------- VO2


def run_vo2(test_id: str | None) -> str:
    import pandas as pd
    import vo2_backend as vb
    from fitrec.vo2 import exp010

    header("FitRec · submaximal VO₂peak estimation",
           "Exp 010 ridge_DS · Málaga development data only · sealed sets never opened")

    step("Loading the development table (Exp 009 splits, Exp 010 features)")
    f = vb.frame()
    ok(f"{len(f)} tests from {f['ID'].nunique()} development participants; no sealed participant present")
    tid = test_id or vb.default_test()
    r = f[f["ID_test"] == tid].iloc[0]
    detail(f"test {tid}" + (" (seed-0 draw, not chosen by error)" if test_id is None else " (chosen by id)"))
    detail(f"participant {int(r['ID'])}: {r['sex']}, {r['age']:.0f} y, {r['weight']:.0f} kg, {r['height']:.0f} cm, "
           f"development fold {int(r['fold'])}")

    t = step("Reading breaths for this test: time, speed and HR columns only (no gas data)")
    inp = vb.model_inputs(tid)
    ok(f"window closes at {inp['cutoff_time'] / 60:.0f}:{inp['cutoff_time'] % 60:02.0f} "
       f"(HR reaches 85% of age-predicted max = {inp['hr_threshold']:.0f} bpm), {inp['breaths_used']} breaths")
    x = inp["features"]
    print(f"{' ' * 10}{bold('model inputs')}  age {x['age']:.0f} · {'female' if x['sex_female'] else 'male'} · "
          f"{x['weight']:.0f} kg · {x['height']:.0f} cm · " + red(f"starting HR {x['hr_start']:.0f} bpm · "
          f"HR rise {x['hr_slope']:.1f} bpm per km/h") + " · " +
          green(f"speed at cutoff {x['speed_at_cutoff']:.1f} km/h · {'ramp' if x['protocol_ramp'] else 'step'} protocol"))
    (ok if inp["features_match_exp010"] else print)("features identical to Exp 010's saved values"
                                                     if inp["features_match_exp010"] else red("FEATURE MISMATCH"))

    tr = f[f["fold"] != r["fold"]]
    step(f"Fitting ridge_DS on the other four folds: {len(tr)} tests, {tr['ID'].nunique()} participants "
         f"(participant {int(r['ID'])} excluded)")
    p = vb.predict(tid)
    ok(f"penalty α = {p['alpha']:g} chosen by participant-grouped inner CV · fit {p['fit_ms'] / 1000:.1f} s")

    step("Predicting from the 8 inputs (the label column is not in the input table)")
    print(f"{' ' * 10}{bold('predicted VO₂peak')}  {blue(f'{p['pred']:.1f} mL/kg/min')}")
    (ok if p["matches_exp010"] else print)(f"equals Exp 010's saved out-of-fold prediction ({p['saved_pred']:.4f})"
                                           if p["matches_exp010"] else red("PREDICTION MISMATCH"))
    detail("measured VO₂peak is revealed only at the end of the replay")
    return f"mode=vo2&id={tid}"


# ----------------------------------------------------------------------------------- HR


def run_hr(workout_id: int | None, live: bool) -> str:
    import hr_backend as hb
    import player

    header("FitRec · personalised heart-rate prediction",
           "Exp 008 dry run · development fold 0 · training split only · test set never opened")
    wid = workout_id or 306107793   # demo_inference.py's seed-0 draw (re-checked when --live)
    cache = ROOT / "data" / "demo" / "cache" / f"hr_{wid}.json"

    if live:
        logging.basicConfig(level=logging.INFO, format=" " * 10 + "\033[2m%(message)s\033[0m" if COLOR else " " * 10 + "%(message)s")
        step("Rebuilding fold 0 from the training split (ridge baselines and input scaling; about 4 minutes)")
        pipe = hb.build_pipeline()
        logging.getLogger().setLevel(logging.WARNING)
        ok(f"pipeline ready in {pipe.build_seconds:.0f} s; 3 MLPs loaded read-only (seeds 61-63), no training")
        if workout_id is None:
            assert hb.default_workout_id(pipe) == wid
            detail(f"workout {wid} is the script's seed-0 draw, not chosen by error")
        step(f"Running the networks on workout {wid}")
        r = hb.predict(pipe, wid)
        r["computed_at"] = time.strftime("%Y-%m-%d %H:%M")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(player._clean(r)))
        ok(f"{len(r['actual'])} samples predicted in {r['infer_ms']:.0f} ms")
    else:
        step(f"Loading the saved output of this dashboard's live run for workout {wid}")
        if not cache.exists():
            sys.exit(f"no saved result for {wid}; run with --live (about 4 minutes)")
        r = json.loads(cache.read_text())
        ok(f"computed {r['computed_at']} by the live pipeline; replayed here, not re-run")
        detail("pass --live to rebuild fold 0 and run the networks on camera")

    m = r["maes"]
    step("Scoring with Exp 008's time-weighted MAE")
    print(f"{' ' * 10}population ridge baseline  {m['fit4']:5.2f} bpm")
    print(f"{' ' * 10}{bold('personalised')} (fit3 + 3 MLPs) {blue(f'{m['personalised']:5.2f} bpm')}"
          f"   {dim(f'{100 * (m['fit4'] - m['personalised']) / m['fit4']:.0f}% lower, this workout only')}")
    chk = r["check"]
    (ok if chk["ok"] else print)("matches the dry run's saved per-workout metrics"
                                 if chk["ok"] else red("MISMATCH with the dry run's saved metrics"))
    return f"mode=hr&id={wid}"


# ----------------------------------------------------------------------------------- server


def port_open() -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def ensure_dashboard() -> None:
    if port_open():
        ok(f"dashboard already running on port {PORT}")
        return
    LOG.parent.mkdir(parents=True, exist_ok=True)
    subprocess.Popen([str(ROOT / "demo" / "run.sh"), "--server.port", str(PORT)],
                     stdout=open(LOG, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/_stcore/health", timeout=1)
            ok(f"dashboard started on port {PORT} (log: {LOG.relative_to(ROOT)})")
            return
        except Exception:
            time.sleep(0.5)
    sys.exit(f"dashboard did not start; see {LOG}")


def main() -> None:
    ap = argparse.ArgumentParser(description="FitRec research demonstration")
    ap.add_argument("mode", choices=["hr", "vo2"])
    ap.add_argument("--id", help="workout id (hr) or test id such as 715_1 (vo2); default: the seeded draw")
    ap.add_argument("--live", action="store_true", help="hr only: rebuild fold 0 and run the networks (~4 min)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    query = run_vo2(a.id) if a.mode == "vo2" else run_hr(int(a.id) if a.id else None, a.live)
    print()
    step("Opening the dashboard: recorded data replay alongside these predictions")
    ensure_dashboard()
    url = f"http://127.0.0.1:{PORT}/?{query}"
    if not a.no_browser:
        webbrowser.open(url)
    detail(url)
    print()


if __name__ == "__main__":
    main()
