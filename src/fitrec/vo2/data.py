"""Phase 2 data: raw checks, cleaning, the VO2 peak label, the VO2-free input window and splits.

The rules are frozen by Exp 009 (`configs/exp009.json`). Málaga is breath-by-breath; TCD is
one row per stage. Nothing here writes a date of birth, and labels are computed only for
participants outside the sealed sets (`dev_labels`).
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

MALAGA_DIR = "malaga"
TCD_ZIP = "tcd/data_v2.zip"
SEALED = "test"


@dataclass(frozen=True)
class Phase2Config:
    seed: int = 9
    test_share: float = 0.2
    n_folds: int = 5
    min_age: float = 18.0
    hr_range: tuple = (40.0, 230.0)
    vo2_range_ml_min: tuple = (100.0, 8000.0)
    speed_range_tcd_kmh: tuple = (4.0, 30.0)
    min_valid_share: float = 0.8
    label_breaths: int = 10
    rer_max: float = 1.10
    hr_max_share: float = 0.95
    cutoff_share: float = 0.85
    hr_smooth_breaths: int = 10
    running_speed_kmh: float = 6.5
    min_running_seconds: float = 60.0
    min_tcd_stages: int = 2
    ramp_step_kmh: float = 0.15


def load_config(path: Path | None) -> tuple[Phase2Config, dict]:
    """The frozen settings and the expected raw-file hashes."""
    if path is None:
        return Phase2Config(), {}
    raw = json.loads(Path(path).read_text())
    top = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.get("experiment", {}).items()}
    unknown = set(top) - {f.name for f in fields(Phase2Config)}
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    return replace(Phase2Config(), **top), raw.get("raw_sha256", {})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_raw(raw_dir: Path, expected: dict) -> None:
    for name, digest in expected.items():
        actual = sha256(raw_dir / name)
        if actual != digest:
            raise ValueError(f"{name}: SHA-256 {actual} does not match the recorded {digest}")


def tanaka(age):
    """Age-predicted maximal HR (Tanaka et al. 2001)."""
    return 208.0 - 0.7 * np.asarray(age, dtype=float)


def protocol_type(speed: np.ndarray, ramp_step: float) -> str:
    """'ramp' when the typical speed increase is small (continuous ramp), else 'step'."""
    up = np.diff(np.asarray(speed, dtype=float))
    up = up[up > 0]
    return "ramp" if len(up) and np.median(up) <= ramp_step else "step"


def clean_breaths(g: pd.DataFrame, cfg: Phase2Config) -> pd.DataFrame:
    """One test's breaths, sorted, duplicate times dropped, implausible values set missing."""
    g = g.sort_values("time").drop_duplicates("time").reset_index(drop=True).copy()
    lo, hi = cfg.hr_range
    g.loc[~g["HR"].between(lo, hi), "HR"] = np.nan
    lo, hi = cfg.vo2_range_ml_min
    bad = ~g["VO2"].between(lo, hi) | ~g["VCO2"].between(lo, hi)
    g.loc[bad, ["VO2", "VCO2"]] = np.nan
    return g


def exercise_end(g: pd.DataFrame) -> float:
    """Time of the last breath at the test's maximum speed; recovery follows."""
    return float(g.loc[g["Speed"] == g["Speed"].max(), "time"].max())


def input_cutoff(g: pd.DataFrame, age: float, cfg: Phase2Config) -> float | None:
    """First time the rolling median HR reaches cutoff_share of age-predicted maximum.

    Uses HR, speed and age only, never VO2. None when it is not reached before the exercise ends."""
    end = exercise_end(g)
    hr = g["HR"].rolling(cfg.hr_smooth_breaths, min_periods=cfg.hr_smooth_breaths).median()
    hit = g.loc[(hr >= cfg.cutoff_share * float(tanaka(age))) & (g["time"] <= end), "time"]
    return float(hit.iloc[0]) if len(hit) else None


def window_stats(g: pd.DataFrame, cutoff: float, cfg: Phase2Config) -> dict:
    w = g[g["time"] < cutoff]
    dt = w["time"].diff().fillna(0.0)
    running = w["Speed"] >= cfg.running_speed_kmh
    return {
        "window_seconds": float(cutoff - g["time"].iloc[0]),
        "running_seconds": float(dt[running].sum()),
        "window_hr_valid_share": float(w["HR"].notna().mean()) if len(w) else 0.0,
        "window_speeds": int(w.loc[running, "Speed"].round(1).nunique()),
    }


def peak_label(g: pd.DataFrame, weight: float, age: float, cfg: Phase2Config) -> dict:
    """VO2 peak: highest mean of label_breaths consecutive valid breaths in the exercise phase."""
    ex = g[g["time"] <= exercise_end(g)]
    valid = ex.dropna(subset=["VO2", "VCO2"]).reset_index(drop=True)
    roll = valid["VO2"].rolling(cfg.label_breaths, min_periods=cfg.label_breaths).mean()
    i = int(roll.idxmax())
    window = valid.iloc[i - cfg.label_breaths + 1 : i + 1]
    peak_ml = float(roll.iloc[i])
    hr_peak = float(ex["HR"].max())
    return {
        "vo2peak_rel": peak_ml / weight,
        "vo2peak_abs": peak_ml / 1000.0,
        "rer_peak": float(window["VCO2"].sum() / window["VO2"].sum()),
        "hr_peak": hr_peak,
        "rer_criterion": bool(window["VCO2"].sum() / window["VO2"].sum() >= cfg.rer_max),
        "hr_criterion": bool(hr_peak >= cfg.hr_max_share * float(tanaka(age))),
    }


def malaga_tests(raw_dir: Path, cfg: Phase2Config) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """One row per Málaga test with eligibility (no label), and the cleaned breaths by test."""
    subj = pd.read_csv(raw_dir / MALAGA_DIR / "subject-info.csv")
    meas = pd.read_csv(raw_dir / MALAGA_DIR / "test_measure.csv")
    breaths = {t: clean_breaths(g, cfg) for t, g in meas.groupby("ID_test", sort=False)}
    rows = []
    for s in subj.itertuples(index=False):
        g = breaths.get(s.ID_test)
        row = {"ID": int(s.ID), "ID_test": s.ID_test, "test_number": int(str(s.ID_test).split("_")[1]),
               "age": float(s.Age), "sex": "F" if s.Sex == 1 else "M", "weight": float(s.Weight),
               "height": float(s.Height), "protocol": None, "exclusion": None}
        if g is None or g.empty:
            row["exclusion"] = "no_breaths"
            rows.append(row)
            continue
        row["protocol"] = protocol_type(g["Speed"].to_numpy(), cfg.ramp_step_kmh)
        ex = g[g["time"] <= exercise_end(g)]
        row["vo2_valid_share"] = float(ex["VO2"].notna().mean())
        cutoff = input_cutoff(g, row["age"], cfg)
        row["cutoff_time"] = cutoff
        if cutoff is not None:
            row.update(window_stats(g, cutoff, cfg))
        row["exclusion"] = _malaga_exclusion(row, cfg)
        rows.append(row)
    return pd.DataFrame(rows), breaths


def _malaga_exclusion(row: dict, cfg: Phase2Config) -> str | None:
    if row["age"] < cfg.min_age:
        return "minor"
    if row["vo2_valid_share"] < cfg.min_valid_share:
        return "vo2_missing"
    if row["cutoff_time"] is None:
        return "cutoff_not_reached"
    if row["running_seconds"] < cfg.min_running_seconds:
        return "short_input"
    if row["window_hr_valid_share"] < cfg.min_valid_share:
        return "hr_missing"
    return None


def assign_splits(participants: pd.DataFrame, cfg: Phase2Config, dataset: str) -> pd.DataFrame:
    """Participant -> 'test' or fold 0..n_folds-1, by seeded hash within sex x protocol strata.

    `participants` has columns ID and stratum. The result does not depend on row order or on
    any measurement."""
    p = participants.drop_duplicates("ID").copy()
    p["key"] = [hashlib.sha256(f"{cfg.seed}:{dataset}:{i}".encode()).hexdigest() for i in p["ID"]]
    out = []
    for _, g in p.sort_values("key").groupby("stratum", sort=True):
        n_test = int(round(cfg.test_share * len(g)))
        split = [SEALED] * n_test + [str(i % cfg.n_folds) for i in range(len(g) - n_test)]
        out.append(g.assign(split=split))
    return pd.concat(out)[["ID", "stratum", "split"]].sort_values("ID").reset_index(drop=True)


def malaga_strata(tests: pd.DataFrame) -> pd.DataFrame:
    """Each participant's stratum: sex and the protocol of their first test."""
    first = tests.sort_values("test_number").drop_duplicates("ID")
    return first.assign(stratum=first["sex"] + "_" + first["protocol"].fillna("none"))[["ID", "stratum"]]


def dev_labels(tests: pd.DataFrame, splits: pd.DataFrame, breaths: dict, cfg: Phase2Config) -> pd.DataFrame:
    """Labels for eligible tests of development participants only; sealed participants are skipped."""
    dev_ids = set(splits.loc[splits["split"] != SEALED, "ID"])
    rows = []
    for t in tests[tests["exclusion"].isna() & tests["ID"].isin(dev_ids)].itertuples(index=False):
        rows.append({"ID": t.ID, "ID_test": t.ID_test, **peak_label(breaths[t.ID_test], t.weight, t.age, cfg)})
    return pd.DataFrame(rows)


def tcd_participant(gender: str, dob) -> str:
    """Pseudonymous TCD participant key; the date of birth itself is never stored."""
    return hashlib.sha256(f"tcd:{str(gender).strip()}:{pd.Timestamp(dob).date()}".encode()).hexdigest()[:16]


def tcd_stage_table(sheet2: pd.DataFrame) -> tuple[pd.DataFrame, float | None, str]:
    """Running stages (speed km/h, HR) and resting HR. Running files label the speed column
    either 'Velocity' or, mistakenly, 'Actual Power'; it is always the first column."""
    header = str(sheet2.columns[0])
    t = pd.DataFrame({"speed": pd.to_numeric(sheet2.iloc[:, 0], errors="coerce"),
                      "HR": pd.to_numeric(sheet2["HR"], errors="coerce")})
    rest = t.loc[t["speed"] == 0, "HR"]
    return t[t["speed"] > 0].reset_index(drop=True), (float(rest.iloc[0]) if len(rest) else None), header


def tcd_tests(raw_dir: Path, cfg: Phase2Config) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """One row per TCD running test with eligibility, and the stage tables. Never reads the
    label sheet (Sheet3) or the summary's vo2max column."""
    zf = zipfile.ZipFile(raw_dir / TCD_ZIP)
    summ = pd.read_excel(io.BytesIO(zf.read("data/Data_Summary.xlsx")),
                         usecols=["file", "sport", "gender", "DOB", "test_date", "height", "weight"])
    summ = summ[summ["sport"].astype(str).str.strip().str.lower() == "running"]
    rows, stages = [], {}
    lo, hi = cfg.speed_range_tcd_kmh
    for s in summ.itertuples(index=False):
        dob, date = pd.to_datetime(s.DOB, errors="coerce"), pd.to_datetime(s.test_date, errors="coerce")
        if pd.isna(dob) or pd.isna(date):  # without both, neither age nor participant identity is known
            rows.append({"ID": f"unknown:{s.file}", "file": s.file, "sex": str(s.gender).strip(), "exclusion": "identity_unknown"})
            continue
        sheet2 = pd.read_excel(io.BytesIO(zf.read(f"data/{s.file}")), sheet_name="Sheet2")
        st, rest_hr, header = tcd_stage_table(sheet2)
        st.loc[~st["HR"].between(*cfg.hr_range), "HR"] = np.nan
        st = st[st["speed"].between(lo, hi)].reset_index(drop=True)
        age = (date - dob).days / 365.25
        above = (st["HR"] >= cfg.cutoff_share * float(tanaka(age))).to_numpy()
        first_above = int(np.argmax(above)) if above.any() else None
        n_input = int(st["HR"].iloc[: first_above if first_above is not None else len(st)].notna().sum())
        row = {"ID": tcd_participant(s.gender, dob), "file": s.file, "age": float(age),
               "sex": str(s.gender).strip(), "weight": float(s.weight), "height": float(s.height),
               "speed_header": header, "n_stages": len(st), "n_input_stages": n_input,
               "rest_hr_available": rest_hr is not None, "cutoff_reached": first_above is not None}
        row["exclusion"] = ("minor" if age < cfg.min_age else
                            "cutoff_not_reached" if first_above is None else
                            "few_stages" if n_input < cfg.min_tcd_stages else None)
        rows.append(row)
        stages[s.file] = st
    return pd.DataFrame(rows), stages
