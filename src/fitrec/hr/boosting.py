"""Experiment 004 Model C: gradient-boosted trees on handcrafted history features.

One row per target sample. The tree model predicts the residual of the population
ridge (fitted on the same three training folds as the neural network) from:

- sample:   the target sample's own inputs (Exp 001's 10 features) and the ridge
            prediction. No HR from the target workout.
- context:  workload in the athlete's prior workouts, without any HR: recency-weighted
            mean speed, grade, duration and speed-band time shares, the newest prior's
            speed, how many priors, how long since the newest, the share from the same
            start, the prior time spent in this sample's speed band, and this sample's
            speed relative to the athlete's usual speed.
- history_hr: measured HR in prior workouts: recency-weighted mean, early, late and
            speed-band HR, the newest prior's mean HR, the mean HR of same-start priors,
            and HR in this sample's speed band (the speed-specific lookup).
- residual: sample-level history through Models A and B: the time-decayed offset and
            the A and B estimates and their support at this sample's cell.

context and history_hr are functions of Model C's (Exp 003) history tokens only, so
`sample + context + history_hr` gets the same information as the neural network.
`residual` uses prior workouts' per-sample residuals, more detail than the tokens hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import FEATURES
from .history import SPEED_BANDS_KMH, TOKEN_FIELDS

N_BANDS = len(SPEED_BANDS_KMH) - 1
CONTEXT_TOKEN_FIELDS = ("speed_mean", "grade_mean", "duration_min", *(f"share_band{b}" for b in range(N_BANDS)))
HR_TOKEN_FIELDS = ("hr_mean", "hr_early", "hr_late", *(f"hr_band{b}" for b in range(N_BANDS)))

GROUPS = {
    "sample": (*FEATURES, "ridge_pred"),
    "context": (*(f"w_{f}" for f in CONTEXT_TOKEN_FIELDS), "newest_speed_mean", "log_n_prior", "log_age_newest",
                "share_same_start", "band_share_here", "speed_minus_usual"),
    "history_hr": (*(f"w_{f}" for f in HR_TOKEN_FIELDS), "newest_hr_mean", "same_start_hr_mean", "band_hr_here"),
    "residual": ("decayed_offset", "A_estimate", "A_support", "B_estimate", "B_support"),
}
VARIANTS = {
    "GBM_ctx": ("sample", "context"),
    "GBM_tok": ("sample", "context", "history_hr"),
    "GBM": ("sample", "context", "history_hr", "residual"),
}


def _col(name: str) -> int:
    return TOKEN_FIELDS.index(name)


def workout_features(tokens: np.ndarray, mask: np.ndarray, decay_days: float) -> dict[str, np.ndarray]:
    """Per-workout history summaries from raw (unstandardized) tokens (n, T, F) and mask (n, T).

    Weighted means use omega = exp(-age / decay_days) over unmasked tokens and are NaN
    without history (the tree model routes missing values itself). Also returns the
    weighted band shares and band HRs as (n, N_BANDS) arrays for the per-sample lookup.
    """
    age = np.expm1(np.where(mask, tokens[..., _col("log_age_days")], 0.0))
    same = (tokens[..., _col("same_start")] > 0.5) & mask
    omega = np.where(mask, np.exp(-age / decay_days), 0.0)
    total = omega.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        def wmean(values, weights=omega, den=total):
            return np.where(den > 0, (weights * values).sum(axis=1) / den, np.nan)

        out = {f"w_{f}": wmean(tokens[..., _col(f)]) for f in (*CONTEXT_TOKEN_FIELDS, *HR_TOKEN_FIELDS)}
        newest = mask[:, 0]
        out["newest_speed_mean"] = np.where(newest, tokens[:, 0, _col("speed_mean")], np.nan)
        out["newest_hr_mean"] = np.where(newest, tokens[:, 0, _col("hr_mean")], np.nan)
        out["log_n_prior"] = np.log1p(mask.sum(axis=1))
        out["log_age_newest"] = np.where(newest, tokens[:, 0, _col("log_age_days")], np.nan)
        out["share_same_start"] = np.where(mask.any(axis=1), same.sum(axis=1) / np.maximum(mask.sum(axis=1), 1), np.nan)
        w_same = omega * same
        out["same_start_hr_mean"] = wmean(tokens[..., _col("hr_mean")], w_same, w_same.sum(axis=1))
        share = np.stack([tokens[..., _col(f"share_band{b}")] for b in range(N_BANDS)], axis=-1)  # (n, T, B)
        band_hr = np.stack([tokens[..., _col(f"hr_band{b}")] for b in range(N_BANDS)], axis=-1)
        share = np.nan_to_num(share)
        time_b = (omega[..., None] * share).sum(axis=1)  # (n, B)
        out["_band_share"] = np.where(total[:, None] > 0, time_b / np.where(total > 0, total, 1.0)[:, None], np.nan)
        out["_band_hr"] = np.where(time_b > 0, (omega[..., None] * share * np.nan_to_num(band_hr)).sum(axis=1) / np.where(time_b > 0, time_b, 1.0), np.nan)
    return out


@dataclass
class SampleBlock:
    """Target samples to featurize: sample indices and the position of each one's workout in the history arrays."""

    idx: np.ndarray
    pos: np.ndarray


def assemble(block: SampleBlock, X: np.ndarray, ridge_pred: np.ndarray, wf: dict, residual: dict | None,
             groups: tuple) -> np.ndarray:
    """Feature matrix (n_samples, n_features) for `groups`, in GROUPS order.

    `wf` comes from `workout_features`; `residual` maps decayed_offset (per workout),
    and A/B estimate and support (per sample, aligned with `block.idx`).
    """
    x = X[block.idx]
    pos = block.pos
    speed = x[:, FEATURES.index("speed_120s")]
    band = np.clip(np.searchsorted(SPEED_BANDS_KMH, speed, side="right") - 1, 0, N_BANDS - 1)
    cols = []
    for g in groups:
        for name in GROUPS[g]:
            if g == "sample":
                cols.append(ridge_pred[block.idx] if name == "ridge_pred" else x[:, FEATURES.index(name)])
            elif name == "band_share_here":
                cols.append(wf["_band_share"][pos, band])
            elif name == "band_hr_here":
                cols.append(wf["_band_hr"][pos, band])
            elif name == "speed_minus_usual":
                cols.append(speed - wf["w_speed_mean"][pos])
            elif g == "residual":
                cols.append(residual[name][pos] if name == "decayed_offset" else residual[name])
            else:
                cols.append(wf[name][pos])
    return np.column_stack(cols).astype(np.float32)


def feature_names(groups: tuple) -> list[str]:
    return [name for g in groups for name in GROUPS[g]]


@dataclass(frozen=True)
class BoostConfig:
    learning_rate: float = 0.1
    max_leaf_nodes: tuple = (31, 127)
    min_samples_leaf: int = 100
    l2_regularization: float = 1.0
    max_iter: int = 1000
    eval_every: int = 20
    samples_per_workout: int = 64
    token_decay_days: float = 60.0


def fit_boosting(Xtr, ytr, wtr, Xval, score_val, cfg: BoostConfig, seed: int):
    """Fit one model per leaf setting on the training rows; choose leaves and iteration count by
    `score_val(residual_prediction)` (validation athlete-mean MAE). Returns (model, n_iter, table)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    rows, best = [], (np.inf, None, None)
    for leaves in cfg.max_leaf_nodes:
        model = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=cfg.learning_rate, max_iter=cfg.max_iter, max_leaf_nodes=leaves,
            min_samples_leaf=cfg.min_samples_leaf, l2_regularization=cfg.l2_regularization, early_stopping=False,
            random_state=seed,
        )
        model.fit(Xtr, ytr, sample_weight=wtr)
        for i, pred in enumerate(model.staged_predict(Xval), start=1):
            if i % cfg.eval_every == 0 or i == model.n_iter_:
                score = score_val(pred)
                rows.append({"max_leaf_nodes": leaves, "iterations": i, "val_athlete_mae": score})
                if score < best[0]:
                    best = (score, model, i)
    return best[1], best[2], pd.DataFrame(rows)


def predict_at(model, X: np.ndarray, n_iter: int) -> np.ndarray:
    """Prediction of the first `n_iter` trees (public staged API)."""
    for i, pred in enumerate(model.staged_predict(X), start=1):
        if i == n_iter:
            return pred
    raise ValueError("n_iter exceeds the fitted trees")
