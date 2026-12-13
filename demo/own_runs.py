"""Exp 008's fold-0 model on Owen's own Garmin runs, for the public demo on owenscheuer.com.

No Endomondo data leaves this machine: the output holds only Owen's own runs and the models'
predictions for them. Nothing is trained and nothing under data/experiments/ or reports/ is written.

How the runs get in, without reimplementing anything:
  1. Each Garmin run becomes a record in the Endomondo file format (timestamps, HR, lat, lon,
     altitude), thinned evenly to the dataset's 500-point cap. Timestamps are moved back exactly
     416 weeks (2912 days, weekday and time of day kept) because the frozen quality rules reject
     anything after 2018; the model only sees elapsed time and gaps between runs, which the shift
     leaves unchanged. The metadata record carries the same constant offset to the HR file that
     the dataset has (-7 h), so the timestamp cross-checks behave as they do for real rows.
  2. The pipeline's own functions summarise, join, flag and count history exactly as
     `pipeline.build_outputs` does (summaries, join, quality flags, history, eligibility).
  3. Owen is a new athlete placed in CV fold 0, the fold the Exp 008 dry run evaluated on, so
     the ridges (fit3: folds 2-4, fit4: folds 1-4) and the three MLPs never saw him. His rows
     are appended after every real row, so the training rows, their order and the seeded draws
     behind the MLP input scaling are unchanged.
  4. Check: dataset workout 306107793 must still reproduce the dry run's saved MAEs after the
     augmentation. If it does not, the script stops.

    .venv/bin/python demo/own_runs.py --out ~/Developer/portfolio/Assets/projects/FitRec/own-runs.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fitrec.config import PRIMARY_TIER, CoverageConfig, EligibilityConfig, QualityConfig
from fitrec.coverage import history_features, prior_eligibility
from fitrec.hr.exp003 import FoldContext
from fitrec.hr.exp005 import EXTRA_COLUMNS, build_shared
from fitrec.hr.experiment import Exp001Config, load_training_workouts
from fitrec.join import join_hr_meta
from fitrec.pipeline import recorded_run_history
from fitrec.quality import apply_quality
from fitrec.sequences import summarize_hr_record, summarize_meta_record

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("demo_inference", ROOT / "scripts" / "demo_inference.py")
di = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(di)

GARMIN = ROOT / "data/demo/garmin"
WORK = ROOT / "data/demo/own_runs"           # git-ignored scratch for the augmented sequence set
OWEN = 99_000_001                             # above every dataset userId (max 15,481,421)
SHIFT_S = 416 * 7 * 86_400                    # 416 weeks back: weekday and time of day kept
META_OFFSET_S = -25_200                       # the dataset's usual meta-minus-HR-file offset
CAP = 500                                     # the dataset's per-workout point cap
CHECK_ID = 306107793                          # dataset workout that must still reproduce
COL_SPEED_V30, COL_GRADE_G60 = 2, 6

log = logging.getLogger("own_runs")


def garmin_records() -> tuple[list[dict], list[dict], list[dict]]:
    hr_recs, meta_recs, info = [], [], []
    for p in sorted(GARMIN.glob("*.json")):
        d = json.loads(p.read_text())
        s, x = d["summary"], d["series"]
        ts = np.array([v / 1000 if v is not None else np.nan for v in x["directTimestamp"]])
        keep = np.isfinite(ts)
        idx = np.flatnonzero(keep)
        if len(idx) > CAP:
            idx = idx[np.unique(np.round(np.linspace(0, len(idx) - 1, CAP)).astype(int))]
        f = lambda k: [None if x[k][i] is None else float(x[k][i]) for i in idx]
        t = [int(round(ts[i])) - SHIFT_S for i in idx]
        wid = int(s["id"])
        hr_recs.append({"userId": OWEN, "id": wid, "sport": "run", "gender": "male", "url": None,
                        "timestamp": t, "heart_rate": f("directHeartRate"), "latitude": f("directLatitude"),
                        "longitude": f("directLongitude"), "altitude": f("directElevation"), "speed": None})
        iso = [dt.datetime.fromtimestamp(v + META_OFFSET_S, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") for v in t]
        meta_recs.append({"userId": OWEN, "id": wid, "sport": "run", "gender": "male", "url": None, "timestamp": iso,
                          "duration": float(t[-1] - t[0]), "distance": (s["distance_m"] or 0) / 1000,
                          "ascent": s.get("ascent"), "descent": s.get("descent"), "calories": s.get("calories")})
        info.append({"id": wid, "date": s["started_at"][:10], "km": round((s["distance_m"] or 0) / 1000, 2)})
    return hr_recs, meta_recs, info


def owen_rows(hr_recs, meta_recs) -> pd.DataFrame:
    """The pipeline's summaries, join, quality flags and history, as in build_outputs."""
    qcfg, cov = QualityConfig(), CoverageConfig()
    hr = pd.DataFrame([{"source_line": i, "seq_shard": "own", **summarize_hr_record(r, qcfg, cov)[0]}
                       for i, r in enumerate(hr_recs)])
    meta = pd.DataFrame([{"source_line": i, **summarize_meta_record(r)} for i, r in enumerate(meta_recs)]).drop(columns="extra_keys")
    joined = join_hr_meta(hr, meta)
    recorded_prior = recorded_run_history(joined, meta)
    flagged = apply_quality(joined)
    history_core = history_features(flagged.loc[flagged["is_core_usable"]], ["userId", "sport"], "sport")
    history_run = history_features(flagged.loc[flagged["is_usable_run"]], ["userId"], "usable_run")
    primary = f"comparable_{PRIMARY_TIER}"
    history_comparable = history_features(flagged.loc[flagged[primary]], ["userId"], "comparable_run")
    elig_cfg = EligibilityConfig()
    eligibility = prior_eligibility(flagged.loc[flagged[f"comparable_{elig_cfg.tier}"]], elig_cfg)
    flagged = flagged.join([history_core, history_run, history_comparable, eligibility])
    flagged["eligible"] = flagged["eligible"].astype("boolean").fillna(False).astype(bool)
    flagged["recorded_runs_prior_n"] = recorded_prior
    flagged["link_group"] = OWEN
    flagged["split"] = "train"      # loader convention for the development pool; fold 0 = evaluation
    flagged["cv_fold"] = 0
    return flagged


def augmented_sequences(hr_recs) -> Path:
    """Every real sequence shard (symlinked, read-only) plus one shard with Owen's runs."""
    src = ROOT / "data/interim/hr_sequences"
    out = WORK / "hr_sequences"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.parquet")):
        link = out / f.name
        if not link.exists():
            os.symlink(f.resolve(), link)
    schema = pq.read_schema(next(src.glob("*.parquet")))
    rows = [{"source_line": i, **r} for i, r in enumerate(hr_recs)]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / "zz-own-runs.parquet")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    hr_recs, meta_recs, info = garmin_records()
    rows = owen_rows(hr_recs, meta_recs)
    qual = rows.set_index("id")[["first_exclusion_reason", f"comparable_{PRIMARY_TIER}", "eligible", "elig_prior_n_window"]]
    log.info("own runs after the frozen quality rules:\n%s", qual.to_string())

    cfg8, cfg3, cfg4, params = di.load_settings()
    processed = ROOT / "data/processed"
    base = load_training_workouts(processed, EXTRA_COLUMNS)
    mine = rows[rows[f"comparable_{PRIMARY_TIER}"]].copy()
    mine["start_ts"] = mine["start_ts_utc"].astype(np.float64)
    mine["end_ts"] = mine["start_ts"] + mine["span_s"]
    mine = mine[base.columns].sort_values(["userId", "end_ts", "id"])
    workouts = pd.concat([base, mine], ignore_index=True)
    assert (workouts["userId"].iloc[:len(base)] < OWEN).all()

    seq_dir = augmented_sequences(hr_recs)
    elig, cfg1 = EligibilityConfig(), Exp001Config()
    sh = build_shared(processed, seq_dir, cfg4, cfg3, elig, cfg1, workouts)
    ctx = FoldContext(di.FOLD, sh.workouts, sh.samples, cfg3, elig, cfg1, sh.raw_tokens, sh.mask, sh.start, sh.count)
    boosted = di.Boosted(sh, ctx, cfg4, params["A"], params["B"])
    prep = di.rebuild_feature_scaling(sh, ctx, boosted, cfg3, cfg4)
    models = di.load_networks(len(prep.mean) + len(prep.missing), cfg8, cfg3)

    # The augmentation must not move a single dataset prediction.
    j = di.choose_workout(ctx.ts, CHECK_ID)
    p = di.predict_workout(j, sh, ctx, boosted, prep, models)
    t = targets_check = ctx.ts.targets.reset_index(drop=True).iloc[j]
    di.verify(t["userId"], t["id"], di.weighted_mae(p["actual"], p["baseline_fit4"], p["weight"]),
              di.weighted_mae(p["actual"], p["personalised"], p["weight"]))

    # Owen's runs are scored with the same per-row construction `predict_workout` uses for
    # targets: fit4 and fit3 ridge predictions for the run's samples, and the MLP features
    # built from the run's real history. The frozen rule only *scores* a run once it has 10
    # earlier comparable runs in the window; runs below that are marked, not hidden.
    W = sh.workouts
    rows_owen = np.flatnonzero((W["userId"].to_numpy() == OWEN) & (W["n_prior_window"].to_numpy() >= 1))
    by_id = {r["id"]: r for r in info}
    runs = []
    groups = di.VARIANTS["GBM"]

    def predict_row(row):
        idx = np.arange(sh.start[row], sh.start[row] + sh.count[row])
        block = di.SampleBlock(idx, np.zeros(len(idx), dtype=np.int64))
        src = boosted.inputs(di.View(np.array([row]), sh.mask[[row]]), block)
        X_mlp = prep(boosted.matrix(block, groups, {g: src for g in groups}))
        resid = np.mean([di.predict_samples(m, X_mlp) for m in models], axis=0)
        return idx, ctx.fit4.pred[idx], ctx.fit3.pred[idx] + resid

    # The per-row path must give the dry run's numbers on the dataset workout too.
    crow = int(targets_check["row"])
    idx_c, pop_c, pers_c = predict_row(crow)
    ic = np.flatnonzero(ctx.ts.in_target)[ctx.ts.t_idx == j]
    if not np.array_equal(np.sort(ic), idx_c):
        raise SystemExit("per-row path selects different samples than predict_workout")
    pos = np.searchsorted(idx_c, ic)
    gap = max(np.abs(pop_c[pos] - p["baseline_fit4"]).max(), np.abs(pers_c[pos] - p["personalised"]).max())
    if gap > 1e-6:
        raise SystemExit(f"per-row path differs from predict_workout by {gap} bpm")
    log.info("per-row path matches predict_workout on workout %d (max gap %.1e bpm)", CHECK_ID, gap)

    for row in rows_owen:
        idx, pop, pers = predict_row(row)
        s = sh.samples
        actual, wts = s.hr[idx].astype(float), s.w[idx].astype(float)
        X = s.X[idx]
        o = np.argsort(s.elapsed[idx], kind="stable")
        wid = int(W["id"].iloc[row])
        maes = {"population": di.weighted_mae(actual, pop, wts), "personalised": di.weighted_mae(actual, pers, wts)}
        r2 = lambda a, n=1: [None if not np.isfinite(v) else round(float(v), n) for v in np.asarray(a)[o]]
        runs.append({"id": wid, "date": by_id[wid]["date"], "km": by_id[wid]["km"],
                     "prior_runs": int(W["n_prior_window"].iloc[row]), "scored_by_rule": bool(W["eligible"].iloc[row]),
                     "maes": {k: round(v, 2) for k, v in maes.items()},
                     "t": r2(s.elapsed[idx], 3), "w": r2(wts, 2), "hr": r2(actual),
                     "population": r2(pop), "personalised": r2(pers),
                     "speed": r2(X[:, COL_SPEED_V30]), "grade": r2(100 * X[:, COL_GRADE_G60])})
        log.info("run %s (%s, %s km, %d earlier runs): population %.2f, personalised %.2f bpm", wid,
                 by_id[wid]["date"], by_id[wid]["km"], runs[-1]["prior_runs"], maes["population"], maes["personalised"])

    agg = pd.read_parquet(di.SAVED_METRICS)
    per = agg.groupby("userId")[["population_ridge", di.CHOSEN.name]].mean()
    out = {"generated": dt.date.today().isoformat(), "runs": runs,
           "dataset_fold0": {"athletes": int(agg["userId"].nunique()), "workouts": len(agg),
                             "population": round(float(per["population_ridge"].mean()), 2),
                             "personalised": round(float(per[di.CHOSEN.name].mean()), 2)},
           "check": {"workout": CHECK_ID, "reproduced": True}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, separators=(",", ":")))
    log.info("wrote %s (%d runs, %.0f KB)", args.out, len(runs), args.out.stat().st_size / 1024)


if __name__ == "__main__":
    main()
