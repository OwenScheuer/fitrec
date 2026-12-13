import numpy as np
import pandas as pd

from fitrec.config import LinkConfig, SplitConfig
from fitrec.splits import (
    account_links, active_links, assign_splits, athlete_splits, colocated_pairs, colocated_workout_pairs, link_groups,
)

T0 = 1_400_000_000


def workouts(rows):
    """rows: (userId, start offset s, lat, lon, fingerprint)."""
    frame = pd.DataFrame(rows, columns=["userId", "offset", "gps_lat_first", "gps_lon_first", "seq_fingerprint"])
    frame["id"] = range(len(frame))
    frame["start_ts_utc"] = T0 + frame.pop("offset")
    frame["is_usable_run"] = True
    frame["eligible"] = True
    return frame


def edges(*pairs):
    return pd.DataFrame(pairs, columns=["a", "b"])


def test_colocated_starts_link_accounts_within_both_limits():
    df = workouts([
        (1, 0, 50.0, 8.0, "a"), (2, 120, 50.001, 8.0, "b"),      # 2 min, ~110 m: linked
        (3, 0, 50.01, 8.0, "c"),                                  # ~1.1 km away: not linked
        (4, 1_000, 50.0, 8.0, "d"),                               # ~17 min later: not linked
        (1, 5_000, 50.0, 8.0, "e"), (1, 5_010, 50.0, 8.0, "f"),   # same account: never a link
    ])
    pairs = colocated_pairs(df)
    assert pairs[["a", "b"]].values.tolist() == [[1, 2]]


def test_identical_content_links_accounts_without_colocation():
    df = workouts([(1, 0, 50.0, 8.0, "same"), (5, 90_000, 10.0, 10.0, "same")])
    links = account_links(df)
    assert links[["a", "b", "n_identical_workouts"]].values.tolist() == [[1, 5, 1]]


def test_links_are_transitive():
    groups = link_groups([1, 2, 3, 4, 5], edges((1, 2), (2, 3))).set_index("userId")
    assert groups.loc[[1, 2, 3], "link_group"].nunique() == 1
    assert groups.loc[1, "group_size"] == 3
    assert groups.loc[4, "link_group"] != groups.loc[5, "link_group"] != groups.loc[1, "link_group"]


def test_min_shared_starts_threshold_but_content_always_links():
    links = pd.DataFrame({"a": [1, 3], "b": [2, 4], "n_colocated_starts": [1, 0], "n_identical_workouts": [0, 1]})
    assert active_links(links, LinkConfig(min_shared_starts=2)).values.tolist() == [[3, 4]]
    assert len(active_links(links, LinkConfig(min_shared_starts=1))) == 2


def random_groups(n_accounts=400, n_links=150, seed=0):
    rng = np.random.default_rng(seed)
    pairs = rng.integers(0, n_accounts, size=(n_links, 2))
    groups = link_groups(range(n_accounts), edges(*[tuple(p) for p in pairs if p[0] != p[1]]))
    weights = pd.Series(rng.integers(0, 2, size=n_accounts).astype(float), index=range(n_accounts))
    return groups, weights


def test_no_linked_group_crosses_test_or_folds():
    groups, weights = random_groups()
    groups[["split", "cv_fold"]] = assign_splits(groups, weights)
    assert groups.groupby("link_group")["split"].nunique().eq(1).all()
    assert groups.groupby("link_group")["cv_fold"].nunique().eq(1).all()
    assert (groups["group_size"] > 1).any()


def test_folds_exist_only_within_train():
    groups, weights = random_groups(seed=4)
    out = assign_splits(groups, weights)
    assert (out.loc[out["split"].eq("test"), "cv_fold"] == -1).all()
    assert set(out.loc[out["split"].eq("train"), "cv_fold"]) == set(range(SplitConfig().cv_folds))


def test_splits_are_deterministic_and_independent_of_row_order():
    groups, weights = random_groups(seed=1)
    first = assign_splits(groups, weights)
    shuffled = groups.sample(frac=1, random_state=7)
    again = assign_splits(shuffled, weights.sample(frac=1, random_state=8))
    pd.testing.assert_frame_equal(again.sort_index(), first.sort_index())


def test_test_share_and_folds_balance_the_weighted_accounts():
    groups, weights = random_groups(n_accounts=2_000, n_links=300, seed=2)
    out = groups.join(assign_splits(groups, weights)).assign(w=groups["userId"].map(weights))
    cfg = SplitConfig()
    assert abs(out.loc[out["split"].eq("test"), "w"].sum() / weights.sum() - cfg.test_fraction) < 0.02
    train_weight = out.loc[out["split"].eq("train"), "w"].sum()
    fold_shares = out[out["split"].eq("train")].groupby("cv_fold")["w"].sum() / train_weight
    assert (fold_shares - 1 / cfg.cv_folds).abs().max() < 0.02


def test_salt_changes_the_assignment():
    groups, weights = random_groups(seed=3)
    a = assign_splits(groups, weights, SplitConfig(salt="one"))
    b = assign_splits(groups, weights, SplitConfig(salt="two"))
    assert (a["split"] != b["split"]).any()


def test_workout_pairs_are_ordered_by_account():
    df = workouts([(7, 0, 50.0, 8.0, "a"), (3, 60, 50.0, 8.0, "b")])
    assert colocated_workout_pairs(df).values.tolist() == [[3, 1, 7, 0]]


def test_athlete_splits_keep_colocated_and_transitive_accounts_together():
    df = workouts([
        (1, 0, 50.0, 8.0, "a"), (2, 60, 50.0, 8.0, "b"),            # 1-2 linked by a shared start
        (2, 50_000, 40.0, 2.0, "x"), (3, 70_000, 30.0, 1.0, "x"),   # 2-3 linked by identical content
    ] + [(10 + k, 100_000 * (k + 1), 0.5 * k + 1, 1.0, f"s{k}") for k in range(30)])
    accounts, _ = athlete_splits(df, LinkConfig(min_shared_starts=1))
    linked = accounts.set_index("userId").loc[[1, 2, 3]]
    assert linked["link_group"].nunique() == 1 and linked["split"].nunique() == 1 and linked["cv_fold"].nunique() == 1
    assert accounts.groupby("link_group")["split"].nunique().eq(1).all()


def test_below_threshold_shared_starts_do_not_link():
    df = workouts([(1, 0, 50.0, 8.0, "a"), (2, 60, 50.0, 8.0, "b")])
    accounts, links = athlete_splits(df)
    assert links["n_colocated_starts"].tolist() == [1]
    assert accounts["link_group"].nunique() == 2
