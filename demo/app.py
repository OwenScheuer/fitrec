"""FitRec research demonstration (Streamlit). Launch: demo/run.sh

Mode A: Exp 008 dry-run personalised HR prediction, development fold 0.
Mode B: Exp 010 ridge_DS submaximal VO2 peak estimate, Málaga development participant,
        out-of-fold (model trained without the displayed participant).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                                  # the research code uses repo-relative paths
for p in (ROOT / "src", ROOT / "demo"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import player

CACHE = ROOT / "data" / "demo" / "cache"        # dashboard's own outputs; never an experiment folder

st.set_page_config(page_title="FitRec · research demonstration", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
#MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility:hidden;height:0}
.block-container {padding-top:20px; padding-bottom:8px; max-width:1680px}
html, body, [class*="css"] {font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",system-ui,sans-serif}
h1 {font-size:22px!important;font-weight:600!important;letter-spacing:-.015em;margin:0!important;padding:0!important}
.meta {font-size:13px;font-weight:500;color:#98989d;margin-top:2px}
.ctx {font-size:13px;line-height:1.45;color:#c7c7cc}
.ctx b {color:#f2f2f7;font-weight:600}
.ctx .eyebrow {font-size:11px;font-weight:600;letter-spacing:.02em;color:#98989d;text-transform:none;margin-bottom:4px}
.tag {display:inline-block;font-size:11px;font-weight:600;color:#c7c7cc;border:1px solid #3a3a3c;border-radius:10px;
      padding:1px 8px;margin-left:8px;vertical-align:2px}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- Mode A plumbing

@st.cache_resource(show_spinner=False)
def hr_pipeline():
    import hr_backend
    return hr_backend.build_pipeline()


def hr_cache_path(wid: int) -> Path:
    return CACHE / f"hr_{wid}.json"


def hr_live(wid: int) -> dict:
    import hr_backend
    r = hr_backend.predict(hr_pipeline(), wid)
    r["source"] = "live"
    r["computed_at"] = time.strftime("%Y-%m-%d %H:%M")
    CACHE.mkdir(parents=True, exist_ok=True)
    hr_cache_path(wid).write_text(json.dumps(player._clean(
        {k: v for k, v in r.items() if k != "source"})))
    return r


def hr_saved(wid: int) -> dict | None:
    f = hr_cache_path(wid)
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    for k in ("elapsed_min", "weight", "actual", "baseline", "personalised", "speed_kmh", "grade_pct"):
        r[k] = np.array([np.nan if v is None else v for v in r[k]], dtype=float)
    r["source"] = "saved"
    return r


@st.cache_data(show_spinner=False)
def hr_static():
    """Workout list, default id and fold-0 aggregate, without the 4-minute pipeline build."""
    import hr_backend
    import pandas as pd
    saved = pd.read_parquet(hr_backend.di.SAVED_METRICS)
    return hr_backend.fold0_aggregate(), saved["id"].astype(int).tolist()


# --------------------------------------------------------------------------- Mode B plumbing

@st.cache_data(show_spinner=False)
def vo2_bundle(test_id: str):
    import vo2_backend as vb
    pred = vb.predict(test_id)
    rec = vb.recording(test_id)
    return pred, rec, vb.exp011_points(test_id, rec["time_s"][0])


@st.cache_data(show_spinner=False)
def vo2_static():
    import vo2_backend as vb
    return vb.eligible_tests(), vb.default_test(), vb.dev_aggregate()


# --------------------------------------------------------------------------- header

top_l, top_r = st.columns([0.55, 0.45], vertical_alignment="bottom")
with top_r:
    # ?mode=hr|vo2&id=... (set by demo/present.py) chooses the opening view
    qp = st.query_params
    start_mode = "VO₂peak estimation" if qp.get("mode") == "vo2" else "Heart-rate prediction"
    mode = st.segmented_control("Mode", ["Heart-rate prediction", "VO₂peak estimation"],
                                default=start_mode, label_visibility="collapsed")
mode = mode or "Heart-rate prediction"


def context_hr(agg: dict):
    st.markdown(f"""<div class="ctx">
<div class="eyebrow">Phase 1 · question</div>
Can a person's own running history predict their heart rate from speed, grade and time, better than one
population model? Endomondo data: about 30,000 qualifying runs from 442 athletes.
<br><br><div class="eyebrow">Held-out test set (Exp 008, opened once)</div>
78 unseen athletes, 5,149 runs, athlete-mean MAE: population ridge <b>14.05</b> bpm, personalised MLP ensemble
<b>7.14</b> bpm, gradient boosting 7.44. Ensemble − boosting: −0.30 bpm (95% CI −0.63 to −0.09).
<br><br><div class="eyebrow">What this screen shows</div>
One development-fold-0 workout from the Exp 008 dry run (fold 0 stands in for unseen athletes; the test set is not
used). Across all {agg['workouts']:,} fold-0 workouts ({agg['athletes']} athletes) the dry run's athlete-mean MAE was
{agg['population_ridge']:.2f} (population ridge) and {agg['personalised']:.2f} bpm (personalised). A single workout's error is
not the aggregate. This predicts heart rate, not fitness.
</div>""", unsafe_allow_html=True)


def context_vo2(agg: dict):
    st.markdown(f"""<div class="ctx">
<div class="eyebrow">Phase 2 · question</div>
Does adding submaximal heart-rate and speed features (up to 85% of age-predicted max HR) to demographics improve
estimates of measured VO₂peak? Model: ridge regression on age, sex, weight, height + 4 submaximal features.
<br><br><div class="eyebrow">Results, mixed</div>
<b>Development</b> (553 Málaga participants, out-of-fold): MAE {agg['ridge_DS']:.2f} vs {agg['ridge_D']:.2f} mL/kg/min for
demographics alone; −0.55 (−0.77 to −0.34), supported.
<b>Sealed Málaga test</b> (141): −0.37 (−0.77 to +0.04), <b>not supported</b> at this sample size.
<b>External lab, TCD</b> (157): −5.22 (−5.65 to −4.77), supported, but mostly a level shift between labs
(TCD runners far fitter, both models under-predict); the result comes from a corrected re-run after an invalid
first run (height units). Not ready to use in a new population without recalibration.
<br><br><div class="eyebrow">What this screen shows</div>
One Málaga development test. The model shown was trained on the other four development folds, so this participant
is out-of-sample. One person's error is not the aggregate MAE. Label: measured VO₂peak (highest 10-breath mean),
not VO₂max.
</div>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- Mode A

if mode == "Heart-rate prediction":
    import hr_backend
    agg, ids = hr_static()
    default_id = 306107793  # demo_inference.py's DEMO_SEED=0 draw; asserted below once the pipeline exists
    with top_l:
        st.markdown("<h1>Personalised heart-rate prediction</h1>"
                    "<div class='meta'>Exp 008 dry run · development fold 0 · recorded workout replay</div>",
                    unsafe_allow_html=True)
    c1, c2, c5 = st.columns([0.24, 0.14, 0.62], vertical_alignment="bottom")
    wid = c1.selectbox("Workout (fold-0 development target)", ids, index=ids.index(int(qp["id"]) if qp.get("mode") == "hr" and qp.get("id", "").isdigit()
                                and int(qp["id"]) in ids else default_id),
                       help="Default: the fixed-seed draw from scripts/demo_inference.py (seed 0), not chosen by error.")
    show_grade = c2.toggle("Grade", value=True)
    with c5:
        live = st.button("Run live inference", help="Build the fold-0 pipeline (about 4 minutes once per server "
                         "session), then run the three MLPs on this workout.")

    r = None
    # Once the pipeline exists in this server session, every workout switch is live (about 0.2 s).
    if live or st.session_state.get("hr_ready"):
        with st.status("Rebuilding the fold-0 pipeline from the training split (no network training)…",
                       expanded=False) as s:
            pipe = hr_pipeline()
            st.session_state["hr_ready"] = True
            assert hr_backend.default_workout_id(pipe) == default_id, "fixed-seed default changed"
            r = hr_live(wid)
            s.update(label=f"Live inference: 3 MLPs on {len(r['actual'])} samples in {r['infer_ms']:.0f} ms",
                     state="complete")
    if r is None:
        r = hr_saved(wid)
    if r is None:
        st.info("No saved result for this workout yet. Press Run live inference (about 4 minutes the first time).")
        context_hr(agg)
        st.stop()

    chk = r["check"]
    src = ("Live inference in this session" if r["source"] == "live" else
           f"Saved output of this dashboard's live run on {r['computed_at']} (replayed, not re-run)")
    check_txt = (f"Final MAEs match the dry run's saved values (within its {chk['tolerance']:g} bpm tolerance)."
                 if chk["ok"] else "<b>MISMATCH with the dry run's saved values: do not use.</b>")
    note = (f"Recorded data replay, not live sensor streaming. Workout {r['workout_id']}, "
            f"{len(r['actual'])} samples. {src}. MAE is time-weighted as in Exp 008, for this workout only. {check_txt} "
            "Speed and grade are the model's smoothed GPS inputs (30 s and 60 s).")
    h = 840 if show_grade else 820
    components.html(player.hr_page(r, show_grade, note), height=h, scrolling=False)
    with st.expander("Research context"):
        context_hr(agg)

# --------------------------------------------------------------------------- Mode B

else:
    tests, default_test, agg = vo2_static()
    with top_l:
        st.markdown("<h1>Submaximal VO₂peak estimation</h1>"
                    "<div class='meta'>Exp 010 ridge_DS · Málaga development participant · out-of-fold · recorded test replay</div>",
                    unsafe_allow_html=True)
    c1, c2 = st.columns([0.24, 0.76], vertical_alignment="bottom")
    tid = c1.selectbox("Test (Málaga development)", tests, index=tests.index(qp["id"] if qp.get("mode") == "vo2" and qp.get("id") in tests else default_test),
                       help="Default: a uniform draw with seed 0 over the 631 development tests, not chosen by error.")
    with st.spinner("Recomputing features and refitting ridge_DS on the other four folds…"):
        pred, rec, e11 = vo2_bundle(tid)
    pp = rec["participant"]
    ok = pred["matches_exp010"] and pred["features_match_exp010"]
    c2.markdown(
        f"<div class='meta'>Participant {pp['ID']} · {pp['sex']}, {pp['age']:.0f} y, {pp['weight']:.0f} kg, "
        f"{pp['height']:.0f} cm · {pp['protocol']} protocol · fold {pred['fold']} held out; model trained on "
        f"{pred['train_tests']} tests from {pred['train_participants']} other participants (α = {pred['alpha']:g})</div>",
        unsafe_allow_html=True)
    check_txt = ("Prediction and features reproduce Exp 010's saved out-of-fold values exactly." if ok else
                 "<b>MISMATCH with Exp 010's saved values: do not use.</b>")
    note = ("Recorded data replay, not live sensor streaming. Inference ran in this session: ridge_DS refitted on folds "
            f"≠ {pred['fold']} ({pred['fit_ms'] / 1000:.1f} s), features recomputed from time, speed and HR only. "
            f"{check_txt} Measured VO₂ is shown for comparison and never passed to the model. "
            "Exp 011 points (toggle) are saved out-of-fold predictions from shorter running windows: exploratory, "
            "and not evidence that the 85% model works at arbitrary cutoffs.")
    components.html(player.vo2_page(rec, pred, e11, note), height=842, scrolling=False)
    with st.expander("Research context"):
        context_vo2(agg)
