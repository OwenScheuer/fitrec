import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fitrec.vo2.data import (SEALED, Phase2Config, assign_splits, dev_labels, input_cutoff, load_config, peak_label,
                             protocol_type, tanaka, tcd_participant, tcd_stage_table)

CFG = Phase2Config()


def breaths(n=300, dt=2.0, recovery=20):
    """Synthetic incremental test: speed and HR rise, VO2 peaks at the end, then a recovery walk."""
    t = np.arange(n + recovery) * dt
    speed = np.r_[np.linspace(5, 18, n), np.full(recovery, 5.0)]
    hr = np.r_[np.linspace(80, 195, n), np.linspace(190, 120, recovery)]
    vo2 = np.r_[np.linspace(800, 4000, n), np.full(recovery, 5000.0)]  # recovery spike must be ignored
    return pd.DataFrame({"time": t, "Speed": speed, "HR": hr, "VO2": vo2, "VCO2": vo2 * 1.1})


def test_shipped_config_loads_and_records_hashes():
    cfg, hashes = load_config(Path("configs/exp009.json"))
    assert cfg.label_breaths == 10 and cfg.cutoff_share == 0.85 and cfg.min_age == 18
    assert set(hashes) == {"malaga/subject-info.csv", "malaga/test_measure.csv", "tcd/data_v2.zip"}
    assert "no VO2 peak value or label distribution was looked at" in json.loads(Path("configs/exp009.json").read_text())["_note"]


def test_config_rejects_unknown_settings(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"experiment": {"window": 30}}))
    with pytest.raises(ValueError):
        load_config(path)


def test_tanaka_and_protocol():
    assert tanaka(40) == pytest.approx(180.0)
    assert protocol_type(np.arange(5, 15, 0.1), 0.15) == "ramp"
    assert protocol_type(np.repeat(np.arange(5, 15, 1.0), 30), 0.15) == "step"


def test_label_uses_exercise_phase_only():
    g = breaths()
    lab = peak_label(g, weight=70.0, age=30.0, cfg=CFG)
    expected = np.linspace(800, 4000, 300)[-10:].mean()
    assert lab["vo2peak_rel"] == pytest.approx(expected / 70.0)
    assert lab["rer_peak"] == pytest.approx(1.1) and lab["rer_criterion"]


def test_label_skips_missing_breaths():
    g = breaths()
    g.loc[g.index[295:300], "VO2"] = np.nan
    lab = peak_label(g, weight=70.0, age=30.0, cfg=CFG)
    valid = np.linspace(800, 4000, 300)[:295]
    assert lab["vo2peak_rel"] == pytest.approx(valid[-10:].mean() / 70.0)


def test_cutoff_uses_hr_only_and_precedes_exercise_end():
    g = breaths()
    cut = input_cutoff(g, age=30.0, cfg=CFG)
    threshold = 0.85 * (208 - 0.7 * 30)
    first = g.loc[g["HR"].rolling(10).median() >= threshold, "time"].iloc[0]
    assert cut == first
    g2 = g.assign(VO2=np.nan, VCO2=np.nan)
    assert input_cutoff(g2, age=30.0, cfg=CFG) == cut
    flat = g.assign(HR=100.0)
    assert input_cutoff(flat, age=30.0, cfg=CFG) is None


def test_splits_are_deterministic_participant_level_and_order_free():
    p = pd.DataFrame({"ID": range(500), "stratum": ["M_ramp", "F_step"] * 250})
    a = assign_splits(p, CFG, "malaga")
    b = assign_splits(p.sample(frac=1, random_state=1), CFG, "malaga")
    pd.testing.assert_frame_equal(a, b)
    assert a["ID"].is_unique
    share = a.groupby("stratum")["split"].apply(lambda s: s.eq(SEALED).mean())
    assert share.between(0.19, 0.21).all()
    assert set(a["split"]) == {SEALED, "0", "1", "2", "3", "4"}


def test_dev_labels_never_touch_sealed_participants():
    tests = pd.DataFrame({"ID": [1, 2], "ID_test": ["1_1", "2_1"], "weight": [70.0, 70.0], "age": [30.0, 30.0],
                          "exclusion": [None, None]})
    splits = pd.DataFrame({"ID": [1, 2], "split": ["0", SEALED]})
    poison = breaths().assign(VO2="sealed")  # would fail if the sealed participant's breaths were read
    out = dev_labels(tests, splits, {"1_1": breaths(), "2_1": poison}, CFG)
    assert out["ID"].tolist() == [1]


def test_tcd_speed_column_is_first_whatever_its_header():
    sheet = pd.DataFrame({"Actual Power": [0, 12, 14], "HR": [60, 130, 145], "VO2": [5, 40, 45], "Bla": [1, 1, 1],
                          "SR/Cadence": [np.nan] * 3})
    stages, rest, header = tcd_stage_table(sheet)
    assert header == "Actual Power" and rest == 60.0
    assert stages["speed"].tolist() == [12, 14] and "VO2" not in stages


def test_tcd_participant_key_is_stable_and_hides_dob():
    k = tcd_participant("M ", "1984-01-11 00:00:00")
    assert k == tcd_participant("M", pd.Timestamp("1984-01-11")) and "1984" not in k
