# FitRec demos

| Demo | For | Start it |
| --- | --- | --- |
| Research dashboard (this file) | Showing professors the HR and VO₂ models on dataset examples | `demo/fitrec-demo hr` or `demo/fitrec-demo vo2` |
| Try-it-yourself page ([web/README.md](web/README.md)) | Anyone, on their own Garmin `.fit` files, in the browser | `python3 -m http.server 8931 --bind 127.0.0.1`, open `/demo/web/` |

# FitRec research demonstration

A local dashboard that replays recorded physiological data next to genuine model output, for
the Exp 008 (heart rate) and Exp 010 (VO₂peak) models. It is isolated from the research pipeline:
it imports the research code and never edits it, never writes under `data/experiments/`,
`data/phase2/` or `reports/`, and never opens either sealed test set.

## Launch

For a recorded demo, start from the terminal. Each command prints the real steps (data loaded,
inputs, model fit, prediction, check against the saved experiment output), then opens the
dashboard on the same mode and participant, where playback starts by itself:

```sh
demo/fitrec-demo vo2               # VO₂peak: genuine out-of-fold inference, about 2 s
demo/fitrec-demo hr                # heart rate: saved output of an earlier live run, verified
demo/fitrec-demo hr --live         # heart rate: rebuild fold 0 and run the networks (~4 min)
demo/fitrec-demo vo2 --id 446_1    # another development test (say how you chose it)
```

Or start only the dashboard:

```sh
demo/run.sh                        # http://127.0.0.1:8501 (local only)
.venv/bin/python demo/precompute_hr.py [workout ids…]   # optional, before a demo
```

Streamlit and Plotly were added to `.venv` (new packages only; no pinned research package
changed). For recording: a 1920×1080 browser window at 100% zoom fits one mode without
scrolling.

## Files

| File | Role |
| --- | --- |
| `app.py` | Streamlit page: mode switch, selectors, provenance notes, research context |
| `hr_backend.py` | Mode A: imports `scripts/demo_inference.py` unchanged and calls its functions |
| `vo2_backend.py` | Mode B: Exp 009/010 functions for features, out-of-fold refit, label |
| `player.py` | Browser playback (Plotly.js inlined, works offline); reveals precomputed arrays |
| `precompute_hr.py` | Runs live HR inference ahead of time and saves it to `data/demo/cache/` |
| `run.sh` | Launch command with the dark theme |
| `present.py`, `fitrec-demo` | Terminal entry point: real steps printed, then the dashboard opens |

## Mode A: personalised heart-rate prediction (Exp 008 dry run, fold 0)

Data flow, all through `scripts/demo_inference.py`:

1. `build_fold`: training split only (it stops if a non-training row loads); fold 0 is the
   evaluation fold, exactly as in the dry run. Refits the two ridges (fit3 on folds 2-4, fit4 on 1-4).
2. `rebuild_feature_scaling`: refits the MLP input scaling with the dry run's seeded draws.
3. `load_networks`: the three MLPs (seeds 61-63) loaded read-only from
   `data/experiments/exp008_dryrun/cache/nets_fold0.pt`. No weights are trained.
4. `predict_workout`: baseline = fit4 ridge; personalised = fit3 ridge + mean of the three
   MLP residuals. Speed and grade on screen are the model's own smoothed inputs.
5. MAEs use Exp 008's time weights; the final values are checked against the dry run's saved
   per-workout metrics (default workout 306107793: fit4 9.188, personalised 3.149 bpm, gap
   ≤ 6e-9 bpm). The cumulative MAE readouts are running sums of the same weighted errors, so the
   last frame equals that verified value.

Steps 1-3 take about 4 minutes, once per server session. After that, switching workouts runs the
networks live (about 0.2 s). Each live result is saved to `data/demo/cache/hr_<id>.json`. If the
pipeline has not been built in this session, the page replays that saved output and says so.
**Run live inference** rebuilds the pipeline and switches the page to live inference.

The default workout is the script's fixed-seed draw (seed 0). Any of the 6,695 fold-0 targets can
be selected. Each panel is tagged as a model input or the target; this run's heart rate is never an input.

## Mode B: submaximal VO₂peak estimation (Exp 010 `ridge_DS`)

1. Default test: uniform draw with seed 0 over the 631 Málaga development tests (`715_1`), not
   chosen by error. Any development test can be selected; sealed participants are not in the list.
2. Inputs: `load_dev_breaths` parses only time, speed and HR. `window_features` recomputes the four
   submaximal features up to the causal cutoff (rolling-median HR reaches 85% of 208 − 0.7 × age).
   Checked against Exp 010's saved features.
3. Model: `exp010.fit_predict("ridge_DS", …)` refitted on the **other four development folds**
   (inner grouped CV for α), then applied to a one-row table that has no label column. The result
   equals Exp 010's saved out-of-fold prediction (checked; 26 sampled tests reproduce exactly).
   The frozen Exp 013 model is deliberately not used: it was fitted on every development
   participant, so here it would be in-sample.
4. Display only: VO₂ breaths are read separately, and the label comes from Exp 009's `peak_label`
   (highest 10-consecutive-valid-breath mean in the exercise phase, over body mass), checked
   against the saved label. The shaded band marks those 10 breaths.
5. Exp 011 toggle: saved out-of-fold `ridge_DS_budget` predictions for 120, 180 and 300 s of
   running and the full window, placed at each window's end. Exploratory, read from disk, not refitted.

## What is real-time and what is not

- Real inference this session: the VO₂ refit and predict on every test selection (about 7 s, then
  cached); the HR networks after **Run live inference**.
- Saved output: HR results from `data/demo/cache/` (labelled on screen with the time they were
  computed); Exp 011 points.
- Playback: everything is recorded data revealed over time. Nothing streams from a sensor, and
  the browser computes no model output.

## Limitations to say out loud

- Mode A is a development-fold demonstration, not the held-out test (78 athletes,
  population ridge 14.05 vs personalised 7.14 bpm). One workout's error is not the aggregate.
- Phase 2 is mixed: supported in development, not supported on the sealed Málaga set (−0.37,
  CI −0.77 to +0.04), supported at TCD but mostly a between-lab level shift, after a corrected
  re-run.
- The label is measured VO₂peak, not VO₂max. The model predicts that one number; it does not
  predict the VO₂ curve.
- The default participants are seeded draws. Picking a different one because its error looks
  better would be selection; if you show another, say how you chose it.
