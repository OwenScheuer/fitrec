import json
from pathlib import Path

import pandas as pd
import pytest

from fitrec.hr.exp008 import CHOSEN, load_config, modal_params, verdict


def test_shipped_config_is_preregistered():
    cfg = load_config(Path("configs/exp008.json"))
    assert cfg.test_fold == 5 and cfg.nn_seeds == (61, 62, 63)
    assert (cfg.hidden, cfg.patience, cfg.max_epochs) == (64, 3, 30)
    note = json.loads(Path("configs/exp008.json").read_text())["_note"]
    assert "before the held-out test split was loaded" in note
    assert CHOSEN.name == "MLP_feat_h64_short_ens"


def test_config_rejects_unknown_settings(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"experiment": {"epochs": 8}}))
    with pytest.raises(ValueError):
        load_config(path)


def test_verdict_follows_the_interval():
    assert verdict(-0.2, -0.01) == "replicated"
    assert verdict(-0.2, 0.05) == "tie"
    assert verdict(0.01, 0.2) == "reversed"


def test_modal_params_take_the_most_common_setting_per_parameter():
    rows = [
        ({"decay_days": 60.0, "route_weight": 1.0, "bandwidths": (1.0, 0.0, 0.0), "kappa": 0.0625},
         {"decay_days": 60.0, "route_weight": 10.0, "bandwidths": (0.5, 0.0, 1.5), "kappa": 0.0625}),
        ({"decay_days": 60.0, "route_weight": 1.0, "bandwidths": (1.0, 0.0, 0.0), "kappa": 0.0625},
         {"decay_days": 60.0, "route_weight": 3.0, "bandwidths": (0.5, 1.0, 1.5), "kappa": 0.0625}),
        ({"decay_days": 60.0, "route_weight": 1.0, "bandwidths": (1.0, 0.0, 0.0), "kappa": 0.0625},
         {"decay_days": 60.0, "route_weight": 10.0, "bandwidths": (0.5, 1.0, 1.5), "kappa": 0.0625}),
    ]
    fi = pd.DataFrame({"fold": range(3), "A_params": [str(a) for a, _ in rows], "B_params": [str(b) for _, b in rows]})
    p = modal_params(fi)
    assert p["B"].route_weight == 10.0 and tuple(p["B"].bandwidths) == (0.5, 1.0, 1.5)
    assert tuple(p["A"].bandwidths) == (1.0, 0.0, 0.0)


def test_exp004_settings_give_the_documented_modal_choice():
    p = modal_params(pd.read_csv("reports/experiments/exp004/tables/fold_info.csv"))
    assert p["B"].route_weight == 10.0 and tuple(p["B"].bandwidths) == (0.5, 1.0, 1.5)
