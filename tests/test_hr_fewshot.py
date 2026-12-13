import json

import numpy as np
import pytest
import torch

from fitrec.hr.exp005 import BINS, FewShot, bin_labels, capped_mask, load_config, matched_donors, select_cohort
from fitrec.hr.features import FEATURES
from fitrec.hr.history import TOKEN_FIELDS
from fitrec.hr.nets import TrainConfig, _batch_history, WorkoutData

CC = load_config(None).cohort


# Cohort ----------------------------------------------------------------------------

def test_cohort_keeps_only_genuine_earliest_runs_up_to_ten_priors():
    users = np.array([1, 1, 1, 2, 2])
    n_window = np.array([0, 1, 2, 1, 3])
    n_recorded = np.array([0, 1, 2, 4, 3])  # athlete 2's first target has older runs outside the window
    days = np.array([np.inf, 3.0, 70.0, 5.0, 5.0])  # athlete 1's third run: newest prior too old
    k = select_cohort(users, n_window, n_recorded, days, CC, seed=0)
    assert k.tolist() == [0, 1, 0, 0, 3]


def test_long_history_targets_are_sampled_per_athlete():
    users = np.repeat([1, 2], 30)
    n_window = np.tile(np.arange(11, 41), 2)
    k = select_cohort(users, n_window, n_window + 100, np.ones(60), CC, seed=0)  # recorded count is irrelevant above 10
    assert ((k > 0)[:30].sum(), (k > 0)[30:].sum()) == (10, 10)
    assert np.array_equal(k, select_cohort(users, n_window, n_window, np.ones(60), CC, seed=0))


def test_bins_cover_every_k_once():
    labels = bin_labels(np.array([1, 2, 3, 4, 5, 6, 10, 11, 200]))
    assert labels.tolist() == ["1", "2-3", "2-3", "4-5", "4-5", "6-10", "6-10", ">10", ">10"]
    assert [b[0] for b in BINS] == ["1", "2-3", "4-5", "6-10", ">10"]


def test_donors_come_from_another_athlete_with_the_same_k():
    rng = np.random.default_rng(0)
    users = rng.integers(0, 40, 500)
    k = rng.integers(1, 4, 500)
    donor = matched_donors(users, k, np.random.default_rng(1))
    assert (k[donor] == k).all() and (users[donor] != users).all()


# Augmentation ----------------------------------------------------------------------

def test_capped_mask_keeps_at_most_max_recent_priors_when_truncating():
    mask = np.ones((4000, 32), bool)
    out = capped_mask(mask, np.random.default_rng(0), 0.15, 0.6, 10)
    n = out.sum(axis=1)
    assert not (out & ~mask).any() and np.all(np.diff(out.astype(int), axis=1) <= 0)
    assert set(np.unique(n)) <= set(range(0, 11)) | {32}
    assert 0.1 < (n == 0).mean() < 0.2 and 0.5 < ((n >= 1) & (n <= 10)).mean() < 0.7


def test_default_truncation_is_unchanged_by_the_cap_setting():
    T, F = 8, len(TOKEN_FIELDS)
    data = WorkoutData(torch.zeros(1, 1), torch.zeros(1), torch.zeros(1), np.zeros(50, int), np.ones(50, int),
                       torch.zeros(50, T, F), torch.ones(50, T, dtype=torch.bool))
    rows = np.arange(50)
    _, m0 = _batch_history(data, rows, torch.Generator().manual_seed(3), TrainConfig())
    _, m1 = _batch_history(data, rows, torch.Generator().manual_seed(3), TrainConfig(history_truncate_max=0))
    _, m2 = _batch_history(data, rows, torch.Generator().manual_seed(3), TrainConfig(history_truncate_prob=1.0, history_drop_prob=0.0,
                                                                                     history_truncate_max=2))
    assert torch.equal(m0, m1) and int(m2.sum(dim=1).max()) <= 2


# Few-shot network --------------------------------------------------------------------

def make_fs():
    torch.manual_seed(0)
    basis = [FEATURES.index("speed_120s"), FEATURES.index("grade_60s")]
    return FewShot(len(FEATURES), len(TOKEN_FIELDS), basis, TrainConfig(), 150.0, 15.0)


def test_fewshot_correction_is_zero_without_history_and_ignores_masked_tokens():
    model = make_fs().eval()
    tokens = torch.randn(3, 5, len(TOKEN_FIELDS))
    mask = torch.tensor([[False] * 5, [True, True, False, False, False], [True] * 5])
    theta, attn = model.encode(tokens, mask)
    assert torch.all(theta[0] == 0) and theta.shape == (3, 3)
    garbage = tokens.clone()
    garbage[1, 2:] = 99.0
    assert torch.allclose(model.encode(garbage, mask)[0], theta)
    x = torch.randn(3, len(FEATURES))
    base = model.base(x).squeeze(-1) * 15.0 + 150.0
    assert torch.allclose(model.predict(x[:1], theta[:1]), base[:1])


def test_fewshot_shrinkage_grows_with_the_number_of_priors():
    model = make_fs().eval()
    token = torch.randn(1, 1, len(TOKEN_FIELDS))
    with torch.no_grad():  # identical pooled summary for any number of copies: only the evidence gate differs
        model.score.weight.zero_()
        model.score.bias.zero_()
        model.null.copy_(model.token(token)[0, 0])
    small = model.encode(token, torch.ones(1, 1, dtype=torch.bool))[0]
    many = model.encode(token.expand(1, 10, -1), torch.ones(1, 10, dtype=torch.bool))[0]
    assert (many.abs() > small.abs()).all()  # same evidence content, more of it: less shrinkage


def test_config_rejects_unknown_settings(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"experiment": {"use_test_set": True}}))
    with pytest.raises(ValueError):
        load_config(path)
    path.write_text(json.dumps({"experiment": {"nn_seeds": [1]}, "cohort": {"genuine_max_prior": 5}}))
    cfg = load_config(path)
    assert cfg.nn_seeds == (1,) and cfg.cohort.genuine_max_prior == 5
