"""Group linked athlete accounts; assign whole groups to a final test set or to CV folds.

Two accounts are linked if they share exact workout content, or if each has a
workout starting within a few minutes and metres of the other's. Such accounts
may be one person, a shared device, or people training together, and any of
these would let information cross a split. Links are transitive, so a split
never separates two accounts connected through a chain of links.

Linking uses every workout regardless of quality, since it is about identity,
not usability. It looks at whole histories, which is acceptable for designing
the split but means groups are not features.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .config import LinkConfig, SplitConfig
from .sequences import haversine_km


def colocated_workout_pairs(df: pd.DataFrame, cfg: LinkConfig | None = None) -> pd.DataFrame:
    """Workouts by different accounts starting close in time and place.

    One row per pair: (user_a, id_a, user_b, id_b), with user_a < user_b.
    """
    cfg = cfg or LinkConfig()
    w = df.dropna(subset=["start_ts_utc", "gps_lat_first", "gps_lon_first"])
    w = w[~(w["gps_lat_first"].eq(0) & w["gps_lon_first"].eq(0))].sort_values(["start_ts_utc", "userId", "id"])
    ts = w["start_ts_utc"].to_numpy(dtype=np.float64)
    users, ids = w["userId"].to_numpy(), w["id"].to_numpy()
    lat, lon = w["gps_lat_first"].to_numpy(dtype=np.float64), w["gps_lon_first"].to_numpy(dtype=np.float64)
    first, second = [], []
    offset = 1
    # Compare each workout with the next ones in time order until none is close enough.
    while offset < len(w):
        i = np.arange(len(w) - offset)
        j = i + offset
        near = ts[j] - ts[i] <= cfg.max_start_diff_s
        if not near.any():
            break
        i, j = i[near], j[near]
        close = (users[i] != users[j]) & (haversine_km(lat[i], lon[i], lat[j], lon[j]) <= cfg.max_start_distance_km)
        first.append(i[close])
        second.append(j[close])
        offset += 1
    i = np.concatenate(first) if first else np.empty(0, dtype=int)
    j = np.concatenate(second) if second else np.empty(0, dtype=int)
    swap = users[i] > users[j]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    return pd.DataFrame({"user_a": users[i], "id_a": ids[i], "user_b": users[j], "id_b": ids[j]})


def colocated_pairs(df: pd.DataFrame, cfg: LinkConfig | None = None) -> pd.DataFrame:
    """Account pairs with workouts starting close in time and place: (a, b, n_shared), a < b."""
    pairs = colocated_workout_pairs(df, cfg).rename(columns={"user_a": "a", "user_b": "b"})
    return pairs.groupby(["a", "b"]).size().rename("n_shared").reset_index()


def content_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Account pairs sharing identical workout content: (a, b, n_shared), a < b."""
    owners = df.groupby("seq_fingerprint")["userId"].unique()
    rows = [
        (min(x, y), max(x, y))
        for accounts in owners[owners.map(len) > 1]
        for k, x in enumerate(sorted(accounts))
        for y in sorted(accounts)[k + 1:]
    ]
    table = pd.DataFrame(rows, columns=["a", "b"])
    return table.groupby(["a", "b"]).size().rename("n_shared").reset_index()


def account_links(df: pd.DataFrame, cfg: LinkConfig | None = None) -> pd.DataFrame:
    """All candidate links with their evidence, before any threshold is applied."""
    colocated = colocated_pairs(df, cfg).rename(columns={"n_shared": "n_colocated_starts"})
    content = content_pairs(df).rename(columns={"n_shared": "n_identical_workouts"})
    links = colocated.merge(content, on=["a", "b"], how="outer").fillna(0)
    return links.astype({"n_colocated_starts": "int64", "n_identical_workouts": "int64"}).sort_values(["a", "b"], ignore_index=True)


def active_links(links: pd.DataFrame, cfg: LinkConfig | None = None) -> pd.DataFrame:
    cfg = cfg or LinkConfig()
    keep = (links["n_identical_workouts"] > 0) | (links["n_colocated_starts"] >= cfg.min_shared_starts)
    return links.loc[keep, ["a", "b"]]


def link_groups(accounts, edges: pd.DataFrame) -> pd.DataFrame:
    """Connected components: (userId, link_group, group_size). A group is named by its lowest userId."""
    parent = {a: a for a in accounts}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges[["a", "b"]].itertuples(index=False):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    out = pd.DataFrame({"userId": list(parent)})
    out["link_group"] = out["userId"].map(root)
    out["group_size"] = out.groupby("link_group")["userId"].transform("size")
    return out.sort_values("userId", ignore_index=True)


def _unit_hash(key, salt: str) -> float:
    digest = hashlib.blake2b(f"{salt}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def assign_groups(groups: pd.DataFrame, weights: pd.Series, fractions: tuple, salt: str) -> pd.Series:
    """Label per link group from `fractions` ((label, share), ...) and per-account `weights`.

    Groups with weight are placed largest first, each into the label furthest
    below its target share; ties and equal sizes are ordered by a salted hash,
    so the result doesn't depend on row order. Groups without weight are placed
    by hash alone. Returns the label per account, indexed like `groups`.
    """
    names = [name for name, _ in fractions]
    targets = np.array([share for _, share in fractions])
    per_group = groups.assign(w=groups["userId"].map(weights).fillna(0)).groupby("link_group")["w"].sum()
    order = pd.DataFrame({"w": per_group, "h": [_unit_hash(g, salt) for g in per_group.index]}, index=per_group.index)
    order = order.sort_values(["w", "h"], ascending=[False, True])
    assigned = np.zeros(len(names))
    choice = {}
    for group, (w, h) in order.iterrows():
        if w > 0:
            k = int(np.argmax(targets * (assigned.sum() + w) - assigned))
            assigned[k] += w
        else:
            k = min(int(np.searchsorted(np.cumsum(targets), h, side="right")), len(names) - 1)
        choice[group] = names[k]
    return groups["link_group"].map(choice)


def assign_splits(groups: pd.DataFrame, weights: pd.Series, cfg: SplitConfig | None = None) -> pd.DataFrame:
    """`split` (train or test) and `cv_fold` (0 to k-1 within train, -1 in test) per account.

    The test set is drawn first. Folds are then assigned among train groups only,
    with a separate salt, so a group's fold never depends on the test draw order.
    """
    cfg = cfg or SplitConfig()
    split = assign_groups(groups, weights, (("train", 1 - cfg.test_fraction), ("test", cfg.test_fraction)), cfg.salt)
    train = groups[split.eq("train")]
    folds = tuple((k, 1 / cfg.cv_folds) for k in range(cfg.cv_folds))
    cv_fold = assign_groups(train, weights, folds, f"{cfg.salt}:cv").reindex(groups.index).fillna(-1).astype("int64")
    return pd.DataFrame({"split": split, "cv_fold": cv_fold}, index=groups.index)


def athlete_splits(
    df: pd.DataFrame, link_cfg: LinkConfig | None = None, split_cfg: SplitConfig | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-account table with link group, split, and fold; candidate link table).

    Accounts are weighted by whether they have any eligible workout, so the test
    set and folds balance the athletes that prediction experiments can use.
    """
    links = account_links(df, link_cfg)
    groups = link_groups(sorted(df["userId"].unique()), active_links(links, link_cfg))
    weights = df.groupby("userId")["eligible"].any().astype(float)
    groups[["split", "cv_fold"]] = assign_splits(groups, weights, split_cfg)
    return groups, links
