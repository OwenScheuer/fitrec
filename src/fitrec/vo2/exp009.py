"""Experiment 009: Phase 2 cohorts, labels, input windows and splits. No modelling.

Pre-registered in `configs/exp009.json`; refuses to run unless that file and the Phase 2
data code are committed unchanged. Writes participant-level outputs to
`data/phase2/exp009/` (git-ignored) and aggregate tables to `reports/experiments/exp009/`.
Labels are computed only for Málaga development participants; the Málaga internal test set
and all of TCD stay sealed (counts only).

Run with `python -m fitrec.vo2.exp009`.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .data import (SEALED, assign_splits, dev_labels, load_config, malaga_strata, malaga_tests, sha256,
                   tcd_tests, verify_raw)

log = logging.getLogger("fitrec.exp009")

PREREGISTERED = ("configs/exp009.json", "src/fitrec/vo2/data.py", "src/fitrec/vo2/exp009.py")


def preregistration_committed() -> bool:
    for path in PREREGISTERED:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0
        if not (tracked and clean):
            return False
    return True


def flow(tests: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Exclusion counts in rule order: tests and participants remaining after each rule."""
    rows, left = [], tests
    rows.append({"step": "all tests", "removed_tests": 0, "tests": len(left), "participants": left["ID"].nunique()})
    for reason in order:
        gone = left["exclusion"].eq(reason)
        left = left[~gone]
        rows.append({"step": f"excluded: {reason}", "removed_tests": int(gone.sum()), "tests": len(left),
                     "participants": left["ID"].nunique()})
    return pd.DataFrame(rows)


def split_counts(tests: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    el = tests[tests["exclusion"].isna()].merge(splits[["ID", "split"]], on="ID")
    g = el.groupby("split")
    out = pd.DataFrame({
        "participants": g["ID"].nunique(), "tests": g.size(),
        "female_share": g.apply(lambda d: d.drop_duplicates("ID")["sex"].eq("F").mean()),
        "ramp_share": g["protocol"].apply(lambda s: s.eq("ramp").mean()),
        "median_age": g["age"].median(),
    })
    return out.reset_index()


def describe(s: pd.Series) -> dict:
    return {"n": int(s.notna().sum()), "mean": s.mean(), "sd": s.std(), "p10": s.quantile(0.1),
            "median": s.median(), "p90": s.quantile(0.9)}


def run(cfg_path: Path, raw_dir: Path, out_dir: Path, report_dir: Path) -> dict:
    cfg, expected = load_config(cfg_path)
    verify_raw(raw_dir, expected)
    t0 = time.time()
    tests, breaths = malaga_tests(raw_dir, cfg)
    splits = assign_splits(malaga_strata(tests), cfg, "malaga")
    labels = dev_labels(tests, splits, breaths, cfg)
    tcd, _ = tcd_tests(raw_dir, cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    tests.to_parquet(out_dir / "malaga_tests.parquet", index=False)
    splits.to_parquet(out_dir / "malaga_splits.parquet", index=False)
    labels.to_parquet(out_dir / "malaga_dev_labels.parquet", index=False)
    tcd.to_parquet(out_dir / "tcd_tests.parquet", index=False)

    tables = report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    mal_flow = flow(tests, ["no_breaths", "minor", "vo2_missing", "cutoff_not_reached", "short_input", "hr_missing"])
    tcd_flow = flow(tcd, ["identity_unknown", "minor", "cutoff_not_reached", "few_stages"])
    counts = split_counts(tests, splits)
    dev = tests[tests["exclusion"].isna()].merge(splits, on="ID").query("split != @SEALED")
    window = pd.DataFrame({c: describe(dev[c]) for c in ["window_seconds", "running_seconds", "window_speeds"]}).T
    lab = labels.merge(tests[["ID_test", "sex"]], on="ID_test")
    label_summary = pd.DataFrame({
        "all": describe(lab["vo2peak_rel"]), "female": describe(lab.loc[lab["sex"] == "F", "vo2peak_rel"]),
        "male": describe(lab.loc[lab["sex"] == "M", "vo2peak_rel"]), "absolute_L_min": describe(lab["vo2peak_abs"]),
    }).T
    criteria = pd.DataFrame([{"rer_criterion": lab["rer_criterion"].mean(), "hr_criterion": lab["hr_criterion"].mean(),
                              "both": (lab["rer_criterion"] & lab["hr_criterion"]).mean(), "tests": len(lab)}])
    el_tcd = tcd[tcd["exclusion"].isna()]
    tcd_summary = pd.DataFrame([{
        "tests": len(el_tcd), "participants": el_tcd["ID"].nunique(), "female_share": el_tcd.drop_duplicates("ID")["sex"].eq("F").mean(),
        "median_age": el_tcd["age"].median(), "median_input_stages": el_tcd["n_input_stages"].median(),
        "rest_hr_share": el_tcd["rest_hr_available"].mean(),
        "header_actual_power": int(tcd["speed_header"].eq("Actual Power").sum()), "header_velocity": int(tcd["speed_header"].eq("Velocity").sum()),
    }])
    repeats = tests[tests["exclusion"].isna()].groupby("ID").size().value_counts().sort_index().rename_axis("tests_per_participant").rename("participants").reset_index()
    for name, df in {"malaga_flow": mal_flow, "tcd_flow": tcd_flow, "split_counts": counts, "dev_window": window.reset_index(names="measure"),
                     "dev_labels": label_summary.reset_index(names="group"), "dev_maximality": criteria, "tcd_summary": tcd_summary,
                     "malaga_repeats": repeats}.items():
        df.to_csv(tables / f"{name}.csv", index=False, float_format="%.3f")

    manifest = {
        "experiment": "009", "git_commit": _git_commit(), "config": asdict(cfg), "raw_sha256": expected,
        "outputs_sha256": {p.name: sha256(p) for p in sorted(out_dir.glob("*.parquet"))},
        "python": platform.python_version(), "pandas": pd.__version__, "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(render(mal_flow, tcd_flow, counts, window, label_summary, criteria, tcd_summary, repeats, manifest))
    return manifest


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _table(df: pd.DataFrame) -> str:
    def fmt(v):
        return f"{v:.2f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n| " + " | ".join("---" for _ in df.columns) + " |\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def render(mal_flow, tcd_flow, counts, window, label_summary, criteria, tcd_summary, repeats, manifest) -> str:
    c = manifest["config"]
    dev_tests = int(counts.loc[counts["split"] != SEALED, "tests"].sum())
    dev_people = int(counts.loc[counts["split"] != SEALED, "participants"].sum())
    sealed = counts.loc[counts["split"] == SEALED].iloc[0]
    tcd = tcd_summary.iloc[0]
    return f"""# Experiment 009: Phase 2 cohorts, labels and splits

Pre-registered in `configs/exp009.json`; run at commit `{manifest['git_commit']}`. No model was
trained. This experiment freezes the Phase 2 data rules. The raw files matched their recorded
SHA-256 hashes.

## Frozen rules

- **Label**: relative VO2 peak (mL/kg/min), the highest mean of {c['label_breaths']} consecutive
  valid breaths between the start of the test and the last breath at its maximum speed,
  divided by body mass (TCD's own definition uses 10 breaths). Absolute VO2 peak (L/min) is
  secondary. Maximality is recorded, never used to exclude: RER at the peak window
  >= {c['rer_max']:.2f}, and peak HR >= {c['hr_max_share']:.0%} of 208 - 0.7 x age.
- **Input window (VO2-free)**: from the start of the test until the rolling median of
  {c['hr_smooth_breaths']} HR values first reaches {c['cutoff_share']:.0%} of 208 - 0.7 x age. For
  TCD, the stages before the first stage at or above that HR. No gas, lactate, body-fat, peak
  speed or test-duration variable may be an input.
- **Cohort**: adults (age >= {c['min_age']:.0f}); HR outside {c['hr_range'][0]:.0f}-{c['hr_range'][1]:.0f} bpm and VO2 or VCO2
  outside {c['vo2_range_ml_min'][0]:.0f}-{c['vo2_range_ml_min'][1]:.0f} mL/min set missing; a test needs at least
  {c['min_valid_share']:.0%} valid VO2 breaths in the exercise phase and valid HR in the input window,
  and at least {c['min_running_seconds']:.0f} s at >= {c['running_speed_kmh']} km/h before the cutoff.
- **Splits**: Málaga participants (all {mal_flow.iloc[0]['participants']}, before exclusions) assigned
  by a seeded hash (seed {c['seed']}) within sex x first-test protocol strata: {c['test_share']:.0%} to a
  sealed internal test set, the rest to {c['n_folds']} CV folds. All repeat tests of a participant
  share one split. TCD is entirely sealed for external validation.

## Málaga (development and internal test)

{_table(mal_flow)}

Eligible tests per participant:

{_table(repeats)}

{_table(counts)}

Development set: {dev_tests} tests from {dev_people} participants. Sealed internal test:
{int(sealed['tests'])} tests from {int(sealed['participants'])} participants (labels not computed).

### Development set only: input window

{_table(window.reset_index(names='measure'))}

### Development set only: label

Computed after the splits were fixed; the splits use no measurement.

{_table(label_summary.reset_index(names='group'))}

Share of development tests meeting each maximality criterion:

{_table(criteria)}

## TCD (sealed external set)

Running tests only. Participants are reconstructed as unique (gender, date of birth)
pairs; the date of birth is never stored. The label sheet and the summary's VO2 max column
were not read.

{_table(tcd_flow)}

{_table(tcd_summary)}

## Notes

- Málaga stores speed only: treadmill grade is not recorded, so it is treated as constant.
- TCD running files label the speed column "Actual Power" in {int(tcd['header_actual_power'])} of
  {int(tcd['header_actual_power']) + int(tcd['header_velocity'])} files; its values are treadmill speeds in km/h,
  and it is read as speed.
- TCD gives one HR value per stage (end of a 3-minute stage); Málaga gives one per breath.
  Any model meant for external validation must use features computable from stage values.
- Participant-level outputs: `data/phase2/exp009/` (git-ignored). Output hashes are in its
  `manifest.json`.

Run: `python -m fitrec.vo2.exp009` ({manifest['seconds']:.0f} s).
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/exp009.json"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/phase2"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/phase2/exp009"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp009"))
    ap.add_argument("--allow-uncommitted", action="store_true", help="debug only: skip the pre-registration check")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not args.allow_uncommitted and not preregistration_committed():
        raise SystemExit("commit configs/exp009.json and src/fitrec/vo2/ unchanged before running")
    manifest = run(args.config, args.raw_dir, args.out_dir, args.report_dir)
    log.info("done in %.0f s", manifest["seconds"])


if __name__ == "__main__":
    main()
