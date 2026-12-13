import json

import numpy as np
import pytest
import torch

from fitrec.hr.boosting import GROUPS
from fitrec.hr.exp006 import RESIDUAL, FeaturePrep, load_config, predict_rows, residual_inputs, sample_block
from fitrec.hr.history import TOKEN_FIELDS
from fitrec.hr.nets import HistoryConditioned, TrainConfig, WorkoutData, predict_workouts


def test_sample_block_lists_every_sample_of_the_rows_in_order():
    start, count = np.array([0, 3, 5, 9]), np.array([3, 2, 4, 1])
    block = sample_block(np.array([2, 0]), start, count)
    assert block.idx.tolist() == [5, 6, 7, 8, 0, 1, 2]
    assert block.pos.tolist() == [0, 0, 0, 0, 1, 1, 1]


def test_residual_inputs_follow_gbm_group_order():
    assert RESIDUAL == GROUPS["residual"]
    block = sample_block(np.array([0, 1]), np.array([0, 2]), np.array([2, 1]))
    src = {"decayed_offset": np.array([1.0, 2.0]), "A_estimate": np.arange(3.0), "A_support": np.ones(3),
           "B_estimate": -np.arange(3.0), "B_support": np.zeros(3)}
    x = residual_inputs(src, block)
    assert x[:, 0].tolist() == [1.0, 1.0, 2.0]  # per-workout offset broadcast to its samples
    assert x[:, 1].tolist() == [0.0, 1.0, 2.0] and x.dtype == np.float32


def test_feature_prep_fills_missing_with_zero_and_adds_indicators():
    X = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]], dtype=np.float32)
    prep = FeaturePrep(X, np.ones(3))
    out = prep(X)
    assert out.shape == (3, 3)  # two standardized columns plus one indicator
    assert np.allclose(out[:, 0], [-1.2247, 0.0, 1.2247], atol=1e-4)
    assert out[0, 1] == 0.0 and out[:, 2].tolist() == [1.0, 0.0, 0.0]


def test_predict_rows_matches_predict_workouts():
    torch.manual_seed(0)
    cfg = TrainConfig(hidden=8, token_hidden=4, z_dim=3)
    n_tok, T = len(TOKEN_FIELDS), 5
    count = np.array([4, 2, 3])
    start = np.r_[0, np.cumsum(count)[:-1]]
    X = torch.randn(count.sum(), 7)
    tokens = torch.randn(3, T, n_tok)
    mask = torch.rand(3, T) > 0.4
    data = WorkoutData(X, torch.zeros(count.sum()), torch.ones(count.sum()), start, count, tokens, mask)
    model = HistoryConditioned(7, n_tok, cfg, 150.0, 15.0)
    rows = np.array([2, 0])
    expected, _ = predict_workouts(model, data, rows)
    idx = np.concatenate([np.arange(start[r], start[r] + count[r]) for r in rows])
    got = predict_rows(model, X.numpy()[idx], tokens[rows], mask[rows].numpy(), count[rows], chunk=1)
    assert np.allclose(got, expected, atol=1e-5)


def test_config_rejects_unknown_settings(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"experiment": {"seeds": [1]}}))
    with pytest.raises(ValueError):
        load_config(path)
    path.write_text(json.dumps({"experiment": {"nn_seeds": [1, 2, 3]}}))
    assert load_config(path).nn_seeds == (1, 2, 3)


def test_shipped_config_is_preregistered():
    cfg = load_config(__import__("pathlib").Path("configs/exp006.json"))
    assert len(cfg.nn_seeds) >= 3
    note = json.loads(open("configs/exp006.json").read())["_note"]
    assert "before any Exp 006 result" in note
