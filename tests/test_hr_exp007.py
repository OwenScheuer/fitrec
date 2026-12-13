import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fitrec.hr.exp007 import Candidate, athlete_score, candidates, complexity, load_config, select


def test_shipped_config_is_preregistered_and_parses():
    cfg = load_config(Path("configs/exp007.json"))
    assert cfg.margin_bpm == 0.02 and cfg.nn_seeds == (61, 62, 63)
    assert dict(cfg.mlp_lengths)["short"] == (3, 30) and dict(cfg.nn_res_lengths)["long"] == (8, 80)
    note = json.loads(Path("configs/exp007.json").read_text())["_note"]
    assert "before any Exp 007 result" in note and "test set is not read" in note


def test_config_rejects_unknown_settings(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"experiment": {"margin": 0.1}}))
    with pytest.raises(ValueError):
        load_config(path)


def test_candidate_grid_and_names():
    cfg = load_config(Path("configs/exp007.json"))
    cands = candidates(cfg)
    names = [c.name for c in cands]
    assert len(names) == len(set(names)) == 6 + 2 * 2 * 4
    assert "GBM_l31_m100" in names and "MLP_feat_h64_short" in names and "NN_res_h256_long_ens" in names
    assert Candidate("MLP_feat", 64, "short", True).recipe == "MLP_feat_h64_short"


def test_simplicity_order():
    cfg = load_config(Path("configs/exp007.json"))
    order = sorted(candidates(cfg), key=lambda c: complexity(c, cfg))
    names = [c.name for c in order]
    assert names[0] == "GBM_l15_m400"  # fewest leaves, most regularized
    assert names.index("GBM_l63_m100") < names.index("MLP_feat_h64_short") < names.index("MLP_feat_h64_long")
    assert names.index("MLP_feat_h256_long") < names.index("NN_res_h64_short")
    assert names.index("NN_res_h256_long") < names.index("MLP_feat_h64_short_ens")  # every single model before any ensemble


def test_select_takes_simplest_within_margin():
    cfg = load_config(Path("configs/exp007.json"))
    cands = candidates(cfg)
    scores = {c.name: 7.0 for c in cands}
    scores["NN_res_h256_long_ens"] = 6.80
    scores["MLP_feat_h256_short"] = 6.815  # within 0.02 and simpler
    scores["MLP_feat_h64_long"] = 6.83     # outside the margin
    out = select(scores, cands, cfg)
    assert out["lowest"] == "NN_res_h256_long_ens"
    assert out["chosen"] == "MLP_feat_h256_short"
    assert set(out["eligible"]) == {"NN_res_h256_long_ens", "MLP_feat_h256_short"}


def test_select_keeps_best_when_nothing_else_is_close():
    cfg = load_config(Path("configs/exp007.json"))
    cands = candidates(cfg)
    scores = {c.name: 7.0 for c in cands}
    scores["NN_res_h64_short"] = 6.9
    assert select(scores, cands, cfg)["chosen"] == "NN_res_h64_short"


def test_athlete_score_weights_athletes_equally():
    frame = pd.DataFrame({"userId": [1, 1, 1, 2], "m": [1.0, 1.0, 1.0, 5.0]})
    assert athlete_score(frame, "m") == 3.0
    assert np.isclose(athlete_score(frame.assign(m=frame["m"] * 2), "m"), 6.0)
