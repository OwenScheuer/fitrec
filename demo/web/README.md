# Try-it-yourself demo (browser, `.fit` upload)

Visitors drop their own Garmin `.fit` files and see the Exp 008 heart-rate model predict their
runs. Everything happens in the browser: files are read locally and never uploaded. Only the HR
model is included; the VO₂ model is not (Málaga licence).

## Commands

Run all of these from the repository root.

```sh
# 1. Build the model file the page loads (fold-0 dry-run model, ~130 KB). Needs the dry-run cache.
.venv/bin/python demo/export_bundle.py        # full-precision bundle + self-check against the dry run
.venv/bin/python demo/web_bundle.py           # compact web bundle + test fixtures from your own runs

# 2. Prove the browser code matches the Python pipeline (each prints MATCH or fails)
node demo/web/check.mjs                       # predictions vs own_runs.py and standalone.py
node demo/web/check-quality.mjs               # quality rules vs the pipeline, all 17 runs
node demo/web/check-fit.mjs                   # .fit reader round trip (synthetic file)
node demo/web/check-zip.mjs a.fit b.fit       # Garmin .zip intake, duplicates, junk files (two real runs)
node demo/garmin_json_to_fit.mjs data/demo/garmin ~/Downloads/"FitRec runs"   # your own Garmin JSON runs as .fit files to drop in

# 3. Look at it
python3 -m http.server 8931 --bind 127.0.0.1  # then open one of:
#   http://127.0.0.1:8931/demo/web/              (add ?fixture=../../data/demo/own_runs/fixture_quality.json to preload Owen's runs; local only)

# 4. Copy it to the website (~/Developer/portfolio/projects/fitrec/demo), then commit there
bash demo/web/publish_site.sh
```

To get a `.fit` file: Garmin Connect, open a run, gear menu, Export Original. The download is a
`.zip` with the `.fit` inside. The page needs at least two runs within six months: earlier runs
are the history the personalised model learns from.

## Files

| File | Role |
| --- | --- |
| `route.js` | Draws the run's GPS route, coloured by heart rate (no map tiles, nothing leaves the browser) |
| `features.js` | Display-only extras: heart-rate zones from a typed max HR, hill and stop tags. Never fed to the model |
| `sample/` | The "Try my runs" sample: 17 of Owen's runs, built from the local runs by `publish_site.sh` (or `node demo/make_sample.mjs data/demo/garmin demo/web/sample`) and never tracked. Heart rate, timing, elevation and every step's length are real; the route is redrawn around 0.25° N 0.25° E, so no real location is published. Predictions are within 0.5 bpm of the original files (the .fit format rounds positions to about 1 cm). `check-zip.mjs` fails if any point lands outside that area |
| `zip.js` | Opens Garmin's `.zip` downloads in the browser (built-in decompression) |
| `fit.js` | Reads `.fit` files (records, session, compressed timestamps, developer fields) |
| `quality.js` | The pipeline's quality rules (v2 + primary comparable tier), with plain-words reasons |
| `fitrec-model.js` | The model: features, history, matching, ridge baselines and the 3-network ensemble |
| `core.js` | Files in, results out: screening, overlap removal, prediction, average errors |
| `chart.js` | Small canvas line chart used by every layout |
| `ui.css` | Shared look, same tokens as the professor dashboard |
| `index.html` | The page (option A of three prototypes, chosen 2026-12-12) |
| `publish_site.sh` | Copies the page and model file into the website repo |
| `check*.mjs` | Parity checks against the Python pipeline |

## What it is and isn't

- The model is the Exp 008 dry run's fold-0 model, trained on training-split athletes only. The
  held-out result (78 athletes: population 14.05 vs personalised 7.14 bpm) is quoted on the page
  as context; a visitor's run is one more example, not a test.
- Rules the browser can't check are skipped: checks that need the dataset's metadata or other
  athletes (`timestamp_out_of_range`, `no_meta_match`, `sport_disagrees`,
  `timestamp_files_disagree`, `duplicate_across_athletes`).
- The model file is derived from Endomondo data (academic use). Hosting the fitted model was
  approved on 2026-12-12; the raw data never leaves this machine.
