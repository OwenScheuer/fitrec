"""Exp 012: Phase 1's population HR network (Exp 003 Model A) as a reference for Málaga breaths.

Model A predicts a typical FitRec runner's HR from a sample's own time and speed inputs, with
no history, so it is the one Phase 1 network whose inputs Málaga can supply (grade is 0 on a
level treadmill). Its input standardisers were not saved; they are recomputed from the same
Phase 1 training samples with Phase 1's code, and checked against Exp 003's recorded probe.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import SplitConfig
from ..hr.features import FEATURES, ewm_irregular
from ..hr.nets import SampleModel, Standardizer, predict_samples

log = logging.getLogger("fitrec.exp012")


def malaga_inputs(time: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """Phase 1's 10 per-sample inputs for one test's breaths, in FEATURES order. Speeds are
    lagged causally from the first breath, as Phase 1 lags GPS speed from the start of a run;
    grade is 0 (level treadmill, §13.2 of Exp 010)."""
    dt = np.r_[0.0, np.diff(time)][None, :]
    s = speed.astype(float)[None, :]
    v30, v120, v600 = (ewm_irregular(s, dt, tau)[0] for tau in (30.0, 120.0, 600.0))
    elapsed = (time - time[0]) / 60.0
    zero = np.zeros_like(elapsed)
    cols = {"elapsed_min": elapsed, "elapsed_min_sq": elapsed**2, "speed_30s": v30, "speed_120s": v120,
            "speed_600s": v600, "speed_120s_sq": v120**2, "grade_60s": zero, "grade_300s": zero,
            "grade_60s_x_speed_120s": zero, "speed_600s_x_elapsed_min": v600 * elapsed}
    return np.column_stack([cols[f] for f in FEATURES])


def phase1_model_a(processed: Path, sequence_dir: Path, exp003_dir: Path, fold_info: Path, hidden: int, dropout: float,
                   tol: float = 1e-3) -> list[tuple[Standardizer, SampleModel]]:
    """Exp 003's Model A for each of its five folds, with its input standardiser rebuilt exactly
    as Exp 003 did (weighted, NN training folds only). Stops if the recorded 10 km/h probe is
    not reproduced."""
    from ..hr.exp003 import EXTRA_COLUMNS, probe_inputs
    from ..hr.experiment import Exp001Config as Cfg1, build_samples, load_sequences, load_training_workouts
    from ..hr.features import FeatureConfig

    workouts = load_training_workouts(processed, EXTRA_COLUMNS)  # guards against any test-split athlete
    table = load_sequences(sequence_dir, workouts)
    samples, _ = build_samples(table, Cfg1(), FeatureConfig())
    del table
    cv = workouts["cv_fold"].to_numpy()
    recorded = pd.read_csv(fold_info).set_index("fold")["A_probe_10kmh"]
    out = []
    for fold in range(SplitConfig().cv_folds):
        val = (fold + 1) % SplitConfig().cv_folds
        train_row = (cv != fold) & (cv != val)
        train_s = train_row[samples.row] & (samples.w > 0)
        std = Standardizer.fit(samples.X[train_s], samples.w[train_s])
        state = torch.load(exp003_dir / f"models_fold{fold}.pt", weights_only=True)["A"]
        model = SampleModel(len(FEATURES), hidden, dropout, float(state["hr_mean"]), float(state["hr_std"]))
        model.load_state_dict(state)
        model.eval()
        probe = float(predict_samples(model, std(probe_inputs(30.0, 10.0, 0.0)))[0])
        if abs(probe - recorded[fold]) > tol:
            raise RuntimeError(f"Model A fold {fold}: probe {probe:.4f} does not reproduce Exp 003's {recorded[fold]:.4f}")
        out.append((std, model))
        log.info("Model A fold %d reproduced (probe %.4f bpm)", fold, probe)
    return out


def ensemble_predict(models: list[tuple[Standardizer, SampleModel]], X: np.ndarray) -> np.ndarray:
    return np.mean([predict_samples(m, s(X)) for s, m in models], axis=0)


def random_model(hidden: int, dropout: float, hr_mean: float, hr_std: float, seed: int) -> SampleModel:
    torch.manual_seed(seed)
    m = SampleModel(len(FEATURES), hidden, dropout, hr_mean, hr_std)
    m.eval()
    return m


def train_inhouse(X: np.ndarray, hr: np.ndarray, hidden: int, dropout: float, epochs: int, batch: int, lr: float,
                  weight_decay: float, seed: int) -> tuple[Standardizer, SampleModel]:
    """Model A's architecture trained on Málaga breaths (HR only, no label), with Phase 1's
    loss (L1) and optimiser settings, for a fixed number of epochs (no early stopping)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    std = Standardizer.fit(X)
    Xs = torch.from_numpy(std(X))
    y = torch.from_numpy(hr.astype(np.float32))
    model = SampleModel(X.shape[1], hidden, dropout, float(hr.mean()), float(hr.std()))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch)):
            opt.zero_grad()
            loss = nn.functional.l1_loss(model(Xs[idx]), y[idx])
            loss.backward()
            opt.step()
    model.eval()
    return std, model


def residual_features(hr: np.ndarray, speed: np.ndarray, expected: np.ndarray) -> dict:
    """Mean residual (observed - expected HR) and its least-squares slope on speed."""
    r = hr - expected
    ok = np.isfinite(r)
    if ok.sum() < 10 or len(np.unique(np.round(speed[ok], 1))) < 2:
        return {"res_mean": float(np.mean(r[ok])) if ok.any() else np.nan, "res_slope": np.nan}
    return {"res_mean": float(np.mean(r[ok])), "res_slope": float(np.polyfit(speed[ok], r[ok], 1)[0])}
