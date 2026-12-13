#!/usr/bin/env bash
# Copy the try-it-yourself page into the website repo. Run from the FitRec repo root.
# Only the page, its scripts and the fitted model file go; no data, no fixtures.
set -euo pipefail
SITE="${SITE:-$HOME/Developer/portfolio}"
DEST="$SITE/projects/fitrec/demo"
mkdir -p "$DEST"
for f in core.js chart.js route.js features.js zip.js fit.js quality.js fitrec-model.js ui.css; do cp "demo/web/$f" "$DEST/$f"; done
cp data/demo/hr_bundle_web.json "$DEST/hr_bundle_web.json"
# The sample runs: Owen's own, with the route redrawn by demo/make_sample.mjs (no real location in them).
# Built here from the local, git-ignored runs, and checked before anything is copied.
node demo/make_sample.mjs data/demo/garmin demo/web/sample
node demo/web/check-zip.mjs demo/web/sample/sample-run-2026-10-12-16.fit demo/web/sample/sample-run-2026-11-26-17.fit >/dev/null
rm -rf "$DEST/sample"; cp -R demo/web/sample "$DEST/sample"
# The site serves /projects/fitrec/demo without a trailing slash, so pin relative paths with <base>,
# point the page at its own model file, and drop the local-only fixture loader.
sed -e 's#<head><meta charset="utf-8">#<head><meta charset="utf-8"><base href="/projects/fitrec/demo/">#' \
    -e 's#<html lang="en">#<html lang="en" data-bundle="hr_bundle_web.json">#' \
    -e '/const fx = new URLSearchParams/d' -e '/if (fx) add(await fixtureRuns(fx));/d' \
    demo/web/index.html > "$DEST/index.html"
grep -q '<base href' "$DEST/index.html" && ! grep -q fixtureRuns\(fx "$DEST/index.html"
echo "copied to $DEST"
