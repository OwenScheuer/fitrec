"""PyTorch models and training loops for Experiment 003.

Training runs on the CPU with deterministic algorithms and fixed seeds, so a rerun
on the same machine, library versions, and thread count reproduces the weights.
Every model predicts HR in bpm and is trained with time-weighted L1 loss (the
evaluation metric), with early stopping on a validation fold of other athletes.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 64
    token_hidden: int = 32
    z_dim: int = 16
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_samples: int = 8192
    samples_per_epoch: int = 4_000_000
    max_epochs: int = 30
    patience: int = 3
    batch_workouts: int = 128
    samples_per_workout: int = 64
    workout_epochs: int = 40
    workout_patience: int = 4
    history_drop_prob: float = 0.15
    history_truncate_prob: float = 0.3
    history_truncate_max: int = 0  # truncated histories keep 1..min(n, this) priors; 0: up to n (Exp 003)
    threads: int = 5


def set_determinism(seed: int, threads: int) -> None:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, weights: np.ndarray | None = None) -> "Standardizer":
        values = values.astype(np.float64)
        w = np.ones(len(values)) if weights is None else weights.astype(np.float64)
        ok = np.isfinite(values).all(axis=1) & (w > 0)
        mean = np.average(values[ok], axis=0, weights=w[ok])
        std = np.sqrt(np.average((values[ok] - mean) ** 2, axis=0, weights=w[ok]))
        return cls(mean, np.where(std > 1e-8, std, 1.0))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return np.nan_to_num((values - self.mean) / self.std).astype(np.float32)


def mlp(n_in: int, hidden: int, dropout: float, n_out: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, n_out),
    )


class SampleModel(nn.Module):
    """Per-sample HR from the target workout's own inputs (Model A, or linear when hidden=0)."""

    def __init__(self, n_in: int, hidden: int, dropout: float, hr_mean: float, hr_std: float):
        super().__init__()
        self.net = nn.Linear(n_in, 1) if hidden == 0 else mlp(n_in, hidden, dropout)
        self.register_buffer("hr_mean", torch.tensor(hr_mean, dtype=torch.float32))
        self.register_buffer("hr_std", torch.tensor(hr_std, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1) * self.hr_std + self.hr_mean


class HistoryConditioned(nn.Module):
    """Model C: HR from the sample's inputs and an encoding of prior workouts.

    Each prior workout's token passes through a small network; attention pooling over
    the tokens plus a learned null token gives the athlete representation z. With no
    history (or `use_history=False`, the C0 ablation) z comes from the null token alone.
    There is no athlete-ID embedding: z is a function of measured history only.
    """

    def __init__(self, n_in: int, n_token: int, cfg: TrainConfig, hr_mean: float, hr_std: float, use_history: bool = True):
        super().__init__()
        self.use_history = use_history
        h = cfg.token_hidden
        self.token = nn.Sequential(nn.Linear(n_token, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.null = nn.Parameter(torch.zeros(h))
        self.score = nn.Linear(h, 1)
        self.to_z = nn.Linear(h, cfg.z_dim)
        self.head = mlp(n_in + cfg.z_dim + 1, cfg.hidden, cfg.dropout)
        self.register_buffer("hr_mean", torch.tensor(hr_mean, dtype=torch.float32))
        self.register_buffer("hr_std", torch.tensor(hr_std, dtype=torch.float32))

    def encode(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(z, attention) for tokens (B, T, F) and mask (B, T); attention[:, 0] is the null token."""
        if not self.use_history:
            mask = torch.zeros_like(mask)
        b = tokens.shape[0]
        h = torch.cat([self.null.expand(b, 1, -1), self.token(tokens)], dim=1)
        full_mask = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        scores = self.score(h).squeeze(-1).masked_fill(~full_mask, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        z = self.to_z((attn.unsqueeze(-1) * h).sum(dim=1))
        n = torch.log1p(mask.sum(dim=1, keepdim=True).float())
        return torch.cat([z, n], dim=1), attn

    def predict(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """x (N, F) samples, z (N, Z) the representation of each sample's workout."""
        return self.head(torch.cat([x, z], dim=1)).squeeze(-1) * self.hr_std + self.hr_mean


def weighted_l1(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (w * (pred - target).abs()).sum() / w.sum()


@dataclass
class Curve:
    epochs: list = field(default_factory=list)

    def add(self, **row) -> None:
        self.epochs.append(row)


def train_sample_model(model, X, hr, w, train_idx, validate, cfg: TrainConfig, seed: int) -> tuple[nn.Module, Curve]:
    """Train on random samples from `train_idx` each epoch; `validate(model)` returns the
    validation athlete-mean MAE used for early stopping."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    Xt, yt, wt = torch.from_numpy(X), torch.from_numpy(hr), torch.from_numpy(w)
    idx_all = torch.from_numpy(train_idx)
    best, best_state, bad, curve = np.inf, None, 0, Curve()
    for epoch in range(cfg.max_epochs):
        started = time.time()
        model.train()
        pick = idx_all[torch.randint(len(idx_all), (cfg.samples_per_epoch,), generator=gen)]
        total, weight = 0.0, 0.0
        for s in range(0, len(pick), cfg.batch_samples):
            b = pick[s:s + cfg.batch_samples]
            loss = weighted_l1(model(Xt[b]), yt[b], wt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * wt[b].sum().item()
            weight += wt[b].sum().item()
        val = validate(model)
        curve.add(epoch=epoch + 1, train_mae=total / weight, val_mae=val, seconds=time.time() - started)
        if val < best - 1e-4:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, curve


def predict_samples(model, X: np.ndarray, chunk: int = 1 << 20) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[s:s + chunk])).numpy() for s in range(0, len(X), chunk)])


@dataclass
class WorkoutData:
    """Per-sample arrays plus per-workout sample ranges and history tokens."""

    X: torch.Tensor          # (n_samples, F) standardized
    hr: torch.Tensor
    w: torch.Tensor
    start: np.ndarray        # first sample of each workout
    count: np.ndarray        # samples per workout
    tokens: torch.Tensor     # (n_workouts, T, F_tok) standardized, already relative to each workout
    mask: torch.Tensor       # (n_workouts, T) bool


def _batch_history(data: WorkoutData, rows: np.ndarray, gen: torch.Generator | None, cfg: TrainConfig):
    tokens, mask = data.tokens[rows], data.mask[rows].clone()
    if gen is not None:  # history dropout and truncation, so the model handles any history length
        u = torch.rand(len(rows), generator=gen)
        drop = u < cfg.history_drop_prob
        trunc = (u >= cfg.history_drop_prob) & (u < cfg.history_drop_prob + cfg.history_truncate_prob)
        n = mask.sum(dim=1)
        if cfg.history_truncate_max > 0:
            n = n.clamp(max=cfg.history_truncate_max)
        keep = (torch.rand(len(rows), generator=gen) * n.float()).long() + 1
        positions = torch.arange(mask.shape[1]).expand(len(rows), -1)
        mask = mask & ~(drop[:, None]) & ~(trunc[:, None] & (positions >= keep[:, None]))
    return tokens, mask


def train_history_model(model, data: WorkoutData, train_rows: np.ndarray, validate, cfg: TrainConfig, seed: int):
    """Train Model C or C0 on batches of workouts, `samples_per_workout` random samples each."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_state, bad, curve = np.inf, None, 0, Curve()
    rows_all = torch.from_numpy(train_rows)
    for epoch in range(cfg.workout_epochs):
        started = time.time()
        model.train()
        order = rows_all[torch.randperm(len(rows_all), generator=gen)].numpy()
        total, weight = 0.0, 0.0
        for s in range(0, len(order), cfg.batch_workouts):
            rows = order[s:s + cfg.batch_workouts]
            tokens, mask = _batch_history(data, rows, gen, cfg)
            z, _ = model.encode(tokens, mask)
            u = torch.rand(len(rows), cfg.samples_per_workout, generator=gen)
            idx = torch.from_numpy(data.start[rows])[:, None] + (u * torch.from_numpy(data.count[rows])[:, None]).long()
            idx = idx.reshape(-1)
            zz = z.repeat_interleave(cfg.samples_per_workout, dim=0)
            loss = weighted_l1(model.predict(data.X[idx], zz), data.hr[idx], data.w[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * data.w[idx].sum().item()
            weight += data.w[idx].sum().item()
        val = validate(model)
        curve.add(epoch=epoch + 1, train_mae=total / weight, val_mae=val, seconds=time.time() - started)
        if val < best - 1e-4:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.workout_patience:
                break
    model.load_state_dict(best_state)
    return model, curve


def predict_workouts(model, data: WorkoutData, rows: np.ndarray, tokens=None, mask=None, chunk: int = 256):
    """Per-sample predictions for all samples of `rows` (in row order), and their attention.

    `tokens`/`mask` override the stored history (for controls); they are indexed like `rows`.
    """
    model.eval()
    preds, attns = [], []
    with torch.no_grad():
        for s in range(0, len(rows), chunk):
            r = rows[s:s + chunk]
            tok = data.tokens[r] if tokens is None else tokens[s:s + chunk]
            msk = data.mask[r] if mask is None else mask[s:s + chunk]
            z, attn = model.encode(tok, msk)
            counts = torch.from_numpy(data.count[r])
            idx = torch.cat([torch.arange(a, a + c) for a, c in zip(data.start[r], data.count[r])])
            preds.append(model.predict(data.X[idx], z.repeat_interleave(counts, dim=0)).numpy())
            attns.append(attn.numpy())
    return np.concatenate(preds), np.concatenate(attns)
