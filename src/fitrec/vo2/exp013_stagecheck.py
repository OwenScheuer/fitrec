"""Exp 013 preparation: what does TCD's stage format cost? Málaga development folds only.

Simulates TCD's format (1 km/h stages, HR averaged over each stage's final third, stage-level
85% cutoff) on Málaga development tests, and compares by cross-validation, on the same tests:
ridge_D, ridge_DS (Exp 010's breath-level features) and ridge_DS_stage (the stage-level
features TCD will get). No sealed data is read.

Run with `python -m fitrec.vo2.exp013_stagecheck`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import exp010
from .data import load_config as load_phase2_config, verify_raw
from .exp011 import fit_ridge
from .features import load_dev_breaths
from .stages import malaga_pseudo_stages, stage_features

log = logging.getLogger("fitrec.exp013")


def load(path: Path) -> tuple[SimpleNamespace, SimpleNamespace]:
    raw = json.loads(Path(path).read_text())
    conv = lambda d: SimpleNamespace(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
    return conv(raw["experiment"]), conv(raw["stage_check"])


def cross_validate(frame: pd.DataFrame, cfg, specs: dict) -> pd.DataFrame:
    preds = []
    for fold in sorted(frame["fold"].unique()):
        tr, te = frame[frame["fold"] != fold], frame[frame["fold"] == fold]
        assert not set(tr["ID"]) & set(te["ID"])
        for target in cfg.targets:
            for name, cols in specs.items():
                m, _ = fit_ridge(tr[cols], tr[target].to_numpy(), tr["ID"].to_numpy(), cfg)
                preds.append(pd.DataFrame({"ID": te["ID"], "ID_test": te["ID_test"], "fold": fold, "target": target,
                                           "model": name, "pred": m.predict(te[cols]), "label": te[target]}))
    return pd.concat(preds, ignore_index=True)


def run(cfg_path: Path, exp010_cfg: Path, p2_path: Path, exp009_dir: Path, raw_dir: Path, report_dir: Path) -> dict:
    cfg, sc = load(cfg_path)
    cfg10 = exp010.load_config(exp010_cfg)
    p2, hashes = load_phase2_config(p2_path)
    verify_raw(raw_dir, {k: v for k, v in hashes.items() if k.startswith("malaga/")})  # TCD is not opened
    tests = pd.read_parquet(exp009_dir / "malaga_tests.parquet")
    splits = pd.read_parquet(exp009_dir / "malaga_splits.parquet")
    dev = exp010.dev_cohort(tests, splits, cfg.dev_folds)
    breaths = load_dev_breaths(raw_dir, set(dev["ID_test"]), p2.hr_range)
    frame = exp010.feature_table(dev, breaths, cfg10, p2)
    rows = []
    for t in frame.itertuples(index=False):
        st = malaga_pseudo_stages(breaths[t.ID_test], sc.running_speed_kmh, sc.stage_width_kmh, sc.stage_final_share)
        rows.append({"ID_test": t.ID_test, "n_stages": len(st), **stage_features(st, t.age, sc.cutoff_share, sc.min_input_stages)})
    stage = pd.DataFrame(rows)
    frame = frame.merge(stage, on="ID_test", validate="one_to_one")
    labels = pd.read_parquet(exp009_dir / "malaga_dev_labels.parquet")
    frame = frame.merge(labels.drop(columns="ID"), on="ID_test", validate="one_to_one")
    frame["stage_eligible"] = frame["crossed"] & (frame["n_input_stages"] >= sc.min_input_stages)

    D, S, SS = list(cfg.demographics), list(cfg.submaximal), list(cfg.stage_submaximal)
    specs = {"ridge_D": D, "ridge_DS": D + S, "ridge_DS_stage": D + SS}
    subsets = {"stage-eligible development tests": frame[frame["stage_eligible"]],
               "step protocol only": frame[frame["stage_eligible"] & frame["protocol"].eq("step")]}
    metrics, diffs = [], []
    for name, df in subsets.items():
        pr = cross_validate(df.reset_index(drop=True), cfg, specs)
        m, d = exp010.summarize(pr, cfg, [tuple(c) for c in sc.comparisons])
        metrics.append(m.assign(subset=name, tests=len(df), participants=df["ID"].nunique()))
        diffs.append(d.assign(subset=name))
        log.info("%s: %d tests", name, len(df))
    metrics, diffs = pd.concat(metrics), pd.concat(diffs)
    flow = pd.DataFrame([{"development tests": len(frame), "crossed at stage level": int(frame["crossed"].sum()),
                          "stage-eligible": int(frame["stage_eligible"].sum()),
                          "step-protocol stage-eligible": len(subsets["step protocol only"])}])
    stage_desc = frame.loc[frame["stage_eligible"], ["n_stages", "n_input_stages", "hr_slope", "hr_slope_stage",
                                                     "speed_at_cutoff", "speed_at_cutoff_stage"]].describe(
        percentiles=[0.1, 0.5, 0.9]).T.reset_index(names="feature")
    agree = frame.loc[frame["stage_eligible"], ["hr_slope", "hr_slope_stage", "speed_at_cutoff", "speed_at_cutoff_stage"]].corr()
    agreement = pd.DataFrame([{"feature": "hr_slope", "correlation_breath_vs_stage": agree.loc["hr_slope", "hr_slope_stage"]},
                              {"feature": "speed_at_cutoff", "correlation_breath_vs_stage": agree.loc["speed_at_cutoff", "speed_at_cutoff_stage"]}])
    tables = report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    out = {"stage_check_metrics": metrics, "stage_check_differences": diffs, "stage_check_flow": flow,
           "stage_check_features": stage_desc, "stage_check_agreement": agreement}
    for name, df in out.items():
        df.to_csv(tables / f"{name}.csv", index=False, float_format="%.4f")
    (report_dir / "stage_check.md").write_text(render(out, sc, exp010._git_commit()))
    return out


def render(out: dict, sc, commit: str | None) -> str:
    t = exp010._table
    m = out["stage_check_metrics"]
    rel = m[m["target"].eq("vo2peak_rel")]
    rows = []
    for subset, g in rel.groupby("subset", sort=False):
        g = g.set_index("model")
        rows.append({"subset": subset, "tests": int(g["tests"].iloc[0]), "participants": int(g["participants"].iloc[0]),
                     **{k: f"{g.loc[k, 'mae']:.2f} ({g.loc[k, 'mae_lo']:.2f}-{g.loc[k, 'mae_hi']:.2f})" for k in ["ridge_D", "ridge_DS", "ridge_DS_stage"]}})
    d = out["stage_check_differences"]
    d = d.assign(**{"MAE difference (95% CI)": [f"{a:+.3f} ({lo:+.3f} to {hi:+.3f})" for a, lo, hi in zip(d["mae_diff"], d["lo"], d["hi"])]})
    return f"""# Exp 013 preparation: the cost of TCD's stage format (Málaga development folds only)

Run at commit `{commit}`. No sealed data was read. Settings fixed in `configs/exp013.json`
(`stage_check`) before this ran.

TCD's format is simulated on Málaga development tests:
- **Stages.** {sc.stage_width_kmh:.0f} km/h speed bands from the first running speed (TCD
  steps by at least 1 km/h). Each stage's speed and HR are averaged over its final third,
  as TCD averages the final minute of each 3-minute stage.
- **Cutoff.** Applied at stage level, as in Exp 009's TCD rule: input stages come before the
  first stage whose HR reaches 85% of 208 − 0.7 × age, and at least
  {sc.min_input_stages} are required.
- **`speed_at_cutoff_stage`** is interpolated between the last input stage and the crossing
  stage.
- **`hr_start`** stays Exp 010's definition; TCD will use its standing resting HR.

The comparison is on the same tests, by 5-fold participant-grouped cross-validation, with Exp
010's ridge settings.

{t(out['stage_check_flow'])}

## Relative VO2 peak, participant-mean MAE (95% CI), mL/kg/min

{t(pd.DataFrame(rows))}

## Paired differences (negative = first model better)

{t(d[['subset', 'target', 'model', 'versus', 'MAE difference (95% CI)', 'verdict']])}

## Agreement of stage and breath features (stage-eligible tests)

{t(out['stage_check_agreement'], 3)}

{t(out['stage_check_features'])}
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/exp013.json"))
    ap.add_argument("--exp010-config", type=Path, default=Path("configs/exp010.json"))
    ap.add_argument("--phase2-config", type=Path, default=Path("configs/exp009.json"))
    ap.add_argument("--exp009-dir", type=Path, default=Path("data/phase2/exp009"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/phase2"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp013"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(args.config, args.exp010_config, args.phase2_config, args.exp009_dir, args.raw_dir, args.report_dir)


if __name__ == "__main__":
    main()
