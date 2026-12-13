#!/usr/bin/env bash
# Pre-push audit: no restricted FitRec content, athlete-level data or secrets in any commit.
# Checks every path and every text blob ever tracked, on all branches, not just HEAD.
set -euo pipefail
cd "$(dirname "$0")/.."
fail=0

echo "1. Paths ever tracked outside code, configs, docs and aggregate reports:"
bad=$(git log --all --name-only --format= | sort -u | grep -vE \
  '^(src|tests|configs|docs|scripts)/.*\.(py|json|md|sh)$|^configs/.*\.sha256$|^reports/.*\.(md|csv|png)$|^(README\.md|LICENSE|pyproject\.toml|requirements\.txt|\.gitignore)$|^papers/Scheuer-heart-rate-(research-brief|technical-report)\.pdf$|'\
'^demo/.*\.(py|md|sh|js|mjs|html|css)$|^demo/(fitrec-demo|web/package\.json)$|'\
'^research-paper/.*\.(md|csv|png|py|json|toml|sha256|sh|txt)$|^research-paper/primary-sources/\.gitignore$|'\
'^research-report/.*\.(md|tex|pdf|png|csv|py)$' || true)
# demo/ is code only (data and model bundles are rebuilt locally and ignored). research-paper/ is the
# evidence pack: copies of committed code, configs and aggregate tables plus provenance logs.
# research-report/ is the paper and brief, built only from committed aggregate tables.
if [[ -n "$bad" ]]; then echo "$bad"; fail=1; else echo "   none"; fi

echo "2. Raw, processed or model files ever tracked:"
bad=$(git log --all --name-only --format= | sort -u | grep -E \
  '\.(gz|parquet|pt|joblib|npy|pkl|log)$|^data/|example_workouts' || true)
if [[ -n "$bad" ]]; then echo "$bad"; fail=1; else echo "   none"; fi

echo "3. Secrets, coordinates or bare ID-like numbers in any revision:"
hits=""
for c in $(git rev-list --all); do
  hits+=$(git grep -nIE 'gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY|(api[_-]?key|secret|password)[[:space:]]*[:=]' \
    "$c" -- . ':!scripts/audit_repo.sh' || true)
  # Field names in loader code are not coordinates: own_runs.py maps Garmin fields to the dataset's keys.
  hits+=$(git grep -nIE '"(latitude|longitude)"[[:space:]]*:' "$c" -- . ':!tests' ':!research-paper/primary-sources/tests' ':!demo/own_runs.py' || true)
  hits+=$(git grep -noIE '(^|[^0-9.,_a-f])[0-9]{6,}([^0-9.,]|$)' "$c" -- reports docs README.md || true)
done
# Allowed: two timestamp constants, the public Zenodo record of the TCD dataset, the PMC id of Rosoł et al. 2024
# and 9138463, this repository's own Exp 011 commit, whose short hash happens to be all digits.
hits=$(echo "$hits" | sed -E 's/^[0-9a-f]{40}://' | sort -u | grep -vE '1167609600|1546300800|10841412|10781163|9138463|^$' || true)
# Also allowed: short hashes of this repository's own commits cited in the docs (some start with digits).
own=$(git rev-list --all | cut -c1-7)
hits=$(echo "$hits" | grep -vF "$own" || true)
# Public copy (fresh history): 259483e is a commit of the private working repo cited in a pre-registration,
# and 230618 is Exp 011's count of 30-second bins, an aggregate.
hits=$(echo "$hits" | grep -vE '259483e|exp011/summary.md:17: 230618 $' || true)
if [[ -n "$hits" ]]; then echo "$hits" | head -40; fail=1; else echo "   none"; fi

echo "4. Largest tracked files at HEAD:"
git ls-files -z | xargs -0 du -k | sort -n | tail -3

if [[ $fail -eq 0 ]]; then echo "AUDIT PASSED"; else echo "AUDIT FAILED"; fi
exit $fail
