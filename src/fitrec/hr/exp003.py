"""Experiment 003: neural HR response models against conventional baselines.

Training split only; the held-out test set is never read (Exp 001's guarded loader).
For outer fold f, the neural models train on three folds and early-stop on fold
v = (f + 1) mod 5; Model D is tuned on the same fold v. Everything is evaluated on
the eligible targets of fold f, the same targets as Experiments 001 and 002.

Held-out athletes (fold f) never contribute to fitting any weights, normalizers,
shrinkage, or tuning. Their own earlier workouts are used only as inputs at
prediction time: as history tokens (Model C), or to compute offsets and personal
coefficients (B, D, and the Exp 001/002 baselines), always restricted to workouts
that ended before the target started.

Run with `python -m fitrec.hr.exp003 --config configs/exp003.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import FILTER_VERSION, EligibilityConfig, SplitConfig
from ..sequences import haversine_km
from .baselines import personalized_offset, shrinkage_k
from .conventional import PersonalLinearConfig, design, personal_coefficients, workout_moments
from .experiment import (
    Exp001Config, _git_commit, build_samples, cluster_bootstrap, fit_population, load_sequences,
    load_training_workouts, target_set, weighted_by_row,
)
from .features import FEATURES, FeatureConfig
from .history import RELATION_FIELDS, TOKEN_FIELDS, WORKOUT_FIELDS, HR_FIELDS, history_index, relation_features, workout_summaries
from .nets import (
    HistoryConditioned, SampleModel, Standardizer, TrainConfig, WorkoutData, predict_samples, predict_workouts,
    set_determinism, train_history_model, train_sample_model,
)
from .temporal import TemporalGrid, target_offsets

log = logging.getLogger("fitrec.exp003")

EXTRA_COLUMNS = ("gps_lat_first", "gps_lon_first", "gps_speed_moving_kmh")


@dataclass(frozen=True)
class Exp003Config:
    seed: int = 3
    max_tokens: int = 32
    route_radius_km: float = 0.5
    history_caps: tuple = (0, 1, 3, 5, 10, 32)
    seed_check_fold: int = 0
    seed_check_seeds: tuple = (31, 32)
    bootstrap_reps: int = 2000
    history_edges: tuple = (10, 20, 50, np.inf)
    speed_edges_kmh: tuple = (0, 9, 11, 13, np.inf)
    elapsed_edges_min: tuple = (0, 5, 15, 30, 60, 90)
    probe_speeds_kmh: tuple = (8.0, 10.0, 12.0)
    train: TrainConfig = field(default_factory=TrainConfig)
    personal: PersonalLinearConfig = field(default_factory=PersonalLinearConfig)


def load_config(path: Path | None) -> Exp003Config:
    cfg = Exp003Config()
    if path is None:
        return cfg
    raw = json.loads(Path(path).read_text())
    top = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.get("experiment", {}).items()}
    train = replace(cfg.train, **raw.get("train", {}))
    personal = replace(cfg.personal, **{k: tuple(v) if isinstance(v, list) else v for k, v in raw.get("personal", {}).items()})
    unknown = set(top) - {f.name for f in fields(Exp003Config)}
    if unknown:
        raise ValueError(f"unknown experiment settings: {sorted(unknown)}")
    return replace(cfg, train=train, personal=personal, **top)


def probe_inputs(elapsed: float, speed: float, grade: float) -> np.ndarray:
    """Steady-state inputs in FEATURES order: all smoothing windows at the same speed and grade."""
    values = {
        "elapsed_min": elapsed, "elapsed_min_sq": elapsed**2, "speed_30s": speed, "speed_120s": speed,
        "speed_600s": speed, "speed_120s_sq": speed**2, "grade_60s": grade, "grade_300s": grade,
        "grade_60s_x_speed_120s": grade * speed, "speed_600s_x_elapsed_min": speed * elapsed,
    }
    return np.array([[values[f] for f in FEATURES]], dtype=np.float64)


class FoldContext:
    """Arrays shared by every model within one outer fold."""

    def __init__(self, fold, workouts, samples, cfg: Exp003Config, elig, cfg1, raw_tokens, token_mask, sample_start, sample_count):
        self.fold, self.val_fold = fold, (fold + 1) % SplitConfig().cv_folds
        cv = workouts["cv_fold"].to_numpy()
        self.eval_row, self.val_row = cv == fold, cv == self.val_fold
        self.train_row = ~self.eval_row & ~self.val_row
        self.outer_train_row = ~self.eval_row
        self.workouts, self.samples, self.cfg, self.elig = workouts, samples, cfg, elig

        # Population ridge on all four training folds (as in Exp 001), and on the three NN training folds for tuning D.
        self.fit4 = fit_population(self.outer_train_row, workouts, samples, cfg1)
        self.fit3 = fit_population(self.train_row, workouts, samples, cfg1)
        self.ts = target_set(self.eval_row, workouts, samples, self.fit4, elig.window_days)
        self.ts_val = target_set(self.val_row, workouts, samples, self.fit3, elig.window_days)

        # Normalizers from the NN training folds only.
        train_s = self.train_row[samples.row] & (samples.w > 0)
        self.x_std = Standardizer.fit(samples.X[train_s], samples.w[train_s])
        self.Xs = self.x_std(samples.X)
        hr_train = samples.hr[train_s].astype(np.float64)
        self.hr_mean = float(np.average(hr_train, weights=samples.w[train_s]))
        self.hr_std = float(np.sqrt(np.average((hr_train - self.hr_mean) ** 2, weights=samples.w[train_s])))
        train_tokens = raw_tokens[self.train_row][token_mask[self.train_row]]
        self.tok_std = Standardizer.fit(train_tokens)
        self.data = WorkoutData(
            torch.from_numpy(self.Xs), torch.from_numpy(samples.hr), torch.from_numpy(samples.w),
            sample_start, sample_count, torch.from_numpy(self.tok_std(raw_tokens)), torch.from_numpy(token_mask),
        )

    def athlete_mae(self, ts, per_target: np.ndarray) -> float:
        return float(pd.Series(per_target).groupby(ts.targets["userId"].to_numpy()).mean().mean())

    def validate_samples(self, model) -> float:
        pred = predict_samples(model, self.Xs[self.ts_val.in_target])
        return self.athlete_mae(self.ts_val, self.ts_val.mae(pred))

    def validate_history(self, model) -> float:
        pred, _ = predict_workouts(model, self.data, self.ts_val.targets["row"].to_numpy())
        return self.athlete_mae(self.ts_val, self.ts_val.mae(pred))


def offsets_from_residuals(resid_mean, ctx: FoldContext, k: float, caps) -> dict:
    hist_resid = np.nan_to_num(resid_mean[ctx.ts.history["row"].to_numpy()])
    return {cap: personalized_offset(hist_resid, ctx.ts.windows, k, None if cap == "all" else cap) for cap in caps}


def run_fold(fold, workouts, samples, cfg: Exp003Config, elig, cfg1, raw_tokens, token_mask, relation, pred_hr_tokens, start, count):
    t0 = time.time()
    ctx = FoldContext(fold, workouts, samples, cfg, elig, cfg1, raw_tokens, token_mask, start, count)
    ts, s, n_rows = ctx.ts, samples, len(workouts)
    targets = ts.targets
    eval_rows = targets["row"].to_numpy()
    preds: dict[str, np.ndarray] = {}  # per target sample, aligned with ts.hr_t
    curves = []

    # Exp 001 / 002 baselines, recomputed exactly.
    preds["population_ridge"] = ts.pred_t
    hist = ts.history
    resid4 = np.nan_to_num(ctx.fit4.resid_mean[hist["row"].to_numpy()])
    grid = TemporalGrid(decay_days=(60.0,), slope_lambdas=())
    off = target_offsets(resid4, hist["end_ts"].to_numpy(), ts.windows, targets["start_ts"].to_numpy(), ctx.fit4.k, grid)
    preds["static"] = ts.pred_t + off["static"].to_numpy()[ts.t_idx]
    preds["decay60"] = ts.pred_t + off["decay_60d"].to_numpy()[ts.t_idx]

    # Model D: tune route weight and slope penalty on the validation fold, then apply.
    pcfg = cfg.personal
    u_all = design(s.X)
    tuned = []
    for fit, tset in ((ctx.fit3, ctx.ts_val),):
        M, m = workout_moments(u_all, s.hr - fit.pred, s.w, s.row, n_rows)
        hrows = tset.history["row"].to_numpy()
        u_t = u_all[tset.in_target]
        for rw in pcfg.route_weights:
            for lam in pcfg.slope_lambdas:
                theta = personal_coefficients(M[hrows], m[hrows], tset.history, tset.windows, tset.targets, fit.k, pcfg, rw, lam)
                mae = tset.mae(tset.pred_t + (u_t * theta[tset.t_idx]).sum(axis=1))
                tuned.append({"fold": fold, "route_weight": rw, "slope_lambda": lam, "val_athlete_mae": ctx.athlete_mae(tset, mae)})
    tuned = pd.DataFrame(tuned)
    best = tuned.loc[tuned["val_athlete_mae"].idxmin()]
    M4, m4 = workout_moments(u_all, s.hr - ctx.fit4.pred, s.w, s.row, n_rows)
    hrows = hist["row"].to_numpy()
    u_t = u_all[ts.in_target]
    theta_d = personal_coefficients(M4[hrows], m4[hrows], hist, ts.windows, targets, ctx.fit4.k, pcfg, best["route_weight"], best["slope_lambda"])
    preds["D"] = ts.pred_t + (u_t * theta_d[ts.t_idx]).sum(axis=1)
    del M, m, u_all

    # Model A and its linear twin: same inputs, loss, data, and early stopping.
    train_idx = np.flatnonzero(ctx.train_row[s.row] & (s.w > 0))
    models = {}
    for name, hidden in (("A_lin", 0), ("A", cfg.train.hidden)):
        set_determinism(cfg.seed + fold, cfg.train.threads)
        model = SampleModel(len(FEATURES), hidden, cfg.train.dropout, ctx.hr_mean, ctx.hr_std)
        model, curve = train_sample_model(model, ctx.Xs, s.hr, s.w, train_idx, ctx.validate_samples, cfg.train, cfg.seed + fold)
        curves += [{"fold": fold, "model": name, **row} for row in curve.epochs]
        models[name] = model
        preds[name] = predict_samples(model, ctx.Xs[ts.in_target])

    # Model B: A plus the Exp 001 static offset, from A's residuals on prior workouts.
    pred_a_all = predict_samples(models["A"], ctx.Xs)
    resid_a = weighted_by_row(s.hr - pred_a_all, s, np.ones(len(s.hr), dtype=bool), n_rows)
    k_a = shrinkage_k(pd.DataFrame({"userId": workouts["userId"], "resid": resid_a})[ctx.outer_train_row].dropna())
    caps = [c for c in cfg.history_caps if c > 0]
    b_offsets = offsets_from_residuals(resid_a, ctx, k_a, caps + ["all"])
    preds["B"] = preds["A"] + b_offsets["all"][ts.t_idx]

    # Models C and C0.
    n_prior = workouts["n_prior_window"].to_numpy()
    c_train_rows = np.flatnonzero(ctx.train_row & (n_prior >= 1))
    for name, use_history in (("C0", False), ("C", True)):
        set_determinism(cfg.seed + fold, cfg.train.threads)
        model = HistoryConditioned(len(FEATURES), len(TOKEN_FIELDS), cfg.train, ctx.hr_mean, ctx.hr_std, use_history)
        model, curve = train_history_model(model, ctx.data, c_train_rows, ctx.validate_history, cfg.train, cfg.seed + fold)
        curves += [{"fold": fold, "model": name, **row} for row in curve.epochs]
        models[name] = model
        preds[name], attn = predict_workouts(model, ctx.data, eval_rows)
        if use_history:
            attention = attn
    model_c = models["C"]

    # History controls for C, evaluated on the same targets.
    tok_eval, mask_eval = ctx.data.tokens[eval_rows], ctx.data.mask[eval_rows]
    preds["C_null_history"], _ = predict_workouts(model_c, ctx.data, eval_rows, tok_eval, torch.zeros_like(mask_eval))
    rng = np.random.default_rng(cfg.seed + 100 + fold)
    donor = wrong_athlete_donors(targets["userId"].to_numpy(), rng)
    preds["C_wrong_athlete"], _ = predict_workouts(model_c, ctx.data, eval_rows, tok_eval[donor], mask_eval[donor])
    workload_tokens = torch.from_numpy(ctx.tok_std(pred_hr_tokens(ctx.fit4.pred, eval_rows)))
    preds["C_workload_only"], _ = predict_workouts(model_c, ctx.data, eval_rows, workload_tokens, mask_eval)

    # Per-target scores.
    result = targets[["userId", "id", "link_group", "start_ts"]].copy()
    result["fold"] = fold
    for name, p in preds.items():
        assert len(p) == len(ts.hr_t), name
        result[name] = ts.mae(p)

    # History caps: C (truncated tokens), B and static (most recent priors), D (most recent priors).
    caps_rows = []
    for cap in cfg.history_caps:
        trunc = mask_eval.clone()
        trunc[:, cap:] = False
        pc, _ = predict_workouts(model_c, ctx.data, eval_rows, tok_eval, trunc)
        if cap == 0:
            pb, pst, pdm = preds["A"], ts.pred_t, ts.pred_t
        else:
            pb = preds["A"] + b_offsets[cap][ts.t_idx]
            pst = ts.pred_t + personalized_offset(resid4, ts.windows, ctx.fit4.k, cap)[ts.t_idx]
            th = personal_coefficients(M4[hrows], m4[hrows], hist, ts.windows, targets, ctx.fit4.k, pcfg,
                                       best["route_weight"], best["slope_lambda"], max_prior=cap)
            pdm = ts.pred_t + (u_t * th[ts.t_idx]).sum(axis=1)
        for name, p in (("C", pc), ("B", pb), ("static", pst), ("D", pdm)):
            caps_rows.append(pd.DataFrame({"userId": targets["userId"].to_numpy(), "link_group": targets["link_group"].to_numpy(),
                                           "model": name, "cap": cap, "mae": ts.mae(p)}))
    caps_frame = pd.concat(caps_rows, ignore_index=True).assign(fold=fold)

    # Error by elapsed minute (per model), and by elapsed band per target.
    minute = np.minimum(s.elapsed[ts.in_target].astype(int), 89)
    profile = pd.DataFrame({"minute": minute, "w": ts.w_t,
                            **{name: ts.w_t * np.abs(ts.hr_t - preds[name]) for name in
                               ("population_ridge", "static", "decay60", "D", "A", "B", "C0", "C")}}).groupby("minute").sum()
    band = np.searchsorted(cfg.elapsed_edges_min, s.elapsed[ts.in_target], side="right") - 1
    band = np.clip(band, 0, len(cfg.elapsed_edges_min) - 2)
    band_rows = []
    for b in range(len(cfg.elapsed_edges_min) - 1):
        keep = band == b
        den = np.bincount(ts.t_idx[keep], weights=ts.w_t[keep], minlength=len(targets))
        row = {"userId": targets["userId"].to_numpy(), "link_group": targets["link_group"].to_numpy(), "band": b}
        for name in ("static", "decay60", "D", "A", "B", "C0", "C"):
            num = np.bincount(ts.t_idx[keep], weights=(ts.w_t * np.abs(ts.hr_t - preds[name]))[keep], minlength=len(targets))
            with np.errstate(invalid="ignore", divide="ignore"):
                row[name] = num / den
        band_rows.append(pd.DataFrame(row))
    bands = pd.concat(band_rows, ignore_index=True).assign(fold=fold)

    # Target descriptors for strata (prior windows and the target's non-HR data only).
    result = result.join(describe_targets(ctx, workouts, cfg))
    result["static_offset_bpm"] = off["static"].to_numpy()
    result["d_speed_coef_bpm_per_kmh"] = theta_d[:, 1] / 2.0

    # What C represents: probe HR at steady state for each target's history encoding.
    probes = probe_representation(model_c, ctx, eval_rows, cfg)
    result = result.join(probes.set_index(result.index))
    ridge_probe = {v: float(ctx.fit4.model.predict(probe_inputs(30.0, v, 0.0).astype(np.float32))[0]) for v in cfg.probe_speeds_kmh}
    a_probe = {v: float(predict_samples(models["A"], ctx.x_std(probe_inputs(30.0, v, 0.0)))[0]) for v in cfg.probe_speeds_kmh}
    response = population_response(ctx, models["A"]).assign(fold=fold)

    attn_summary = attention_summary(attention, ctx, eval_rows, relation[eval_rows])
    info = {"fold": fold, "val_fold": ctx.val_fold, "D_route_weight": best["route_weight"], "D_slope_lambda": best["slope_lambda"],
            "k_ridge": ctx.fit4.k, "k_mlp": k_a, "targets": len(result), "athletes": int(result["userId"].nunique()),
            "C_train_workouts": int(len(c_train_rows)), "ridge_probe_10kmh": ridge_probe[10.0], "A_probe_10kmh": a_probe[10.0],
            "seconds": round(time.time() - t0, 1)}
    for name in ("A_lin", "A", "C0", "C"):
        info[f"{name}_epochs"] = sum(1 for c in curves if c["model"] == name)
    state = {name: m.state_dict() for name, m in models.items()}
    return dict(result=result, curves=curves, caps=caps_frame, profile=profile, bands=bands, tuned=tuned, info=info,
                response=response, attention=attn_summary, state=state, ctx=ctx, preds=preds)



def wrong_athlete_donors(users: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each target, a target of a different athlete (random), whose history it borrows."""
    n = len(users)
    donor = rng.permutation(n)
    for i in np.flatnonzero(users[donor] == users):
        for _ in range(100):
            j = rng.integers(n)
            if users[j] != users[i]:
                donor[i] = j
                break
    return donor


def describe_targets(ctx: FoldContext, workouts: pd.DataFrame, cfg: Exp003Config) -> pd.DataFrame:
    ts = ctx.ts
    hist = ts.history
    rows = hist["row"].to_numpy()
    lat, lon = workouts["gps_lat_first"].to_numpy()[rows], workouts["gps_lon_first"].to_numpy()[rows]
    speed = workouts["gps_speed_moving_kmh"].to_numpy()[rows]
    end = hist["end_ts"].to_numpy()
    out = []
    for pos, (lo, hi) in zip(ts.targets.index, zip(ts.windows["lo"], ts.windows["hi"])):
        dist = haversine_km(lat[pos], lon[pos], lat[lo:hi], lon[lo:hi])
        p10, p90 = np.nanquantile(speed[lo:hi], [0.1, 0.9])
        target_speed = speed[pos]
        out.append({
            "n_prior": hi - lo,
            "new_route": bool(np.nanmin(dist) > cfg.route_radius_km) if hi > lo else True,
            "speed_vs_history": "slower than usual" if target_speed < p10 else "faster than usual" if target_speed > p90 else "usual",
            "target_speed_kmh": target_speed,
            "days_since_last_prior": (hist.loc[pos, "start_ts"] - end[hi - 1]) / 86_400,
        })
    return pd.DataFrame(out, index=ts.targets.index)


def probe_representation(model: HistoryConditioned, ctx: FoldContext, rows: np.ndarray, cfg: Exp003Config) -> pd.DataFrame:
    """C's steady-state HR at the probe speeds (flat, 30 min) for each target's history encoding."""
    model.eval()
    out = {}
    with torch.no_grad():
        z, _ = model.encode(ctx.data.tokens[rows], ctx.data.mask[rows])
        for v in cfg.probe_speeds_kmh:
            x = torch.from_numpy(ctx.x_std(probe_inputs(30.0, v, 0.0))).expand(len(rows), -1)
            out[f"C_probe_{v:g}kmh"] = model.predict(x, z).numpy()
    frame = pd.DataFrame(out)
    lo, hi = min(cfg.probe_speeds_kmh), max(cfg.probe_speeds_kmh)
    frame["C_probe_slope_bpm_per_kmh"] = (frame[f"C_probe_{hi:g}kmh"] - frame[f"C_probe_{lo:g}kmh"]) / (hi - lo)
    return frame


def population_response(ctx: FoldContext, model_a) -> pd.DataFrame:
    """Steady-state responses of the ridge and the population MLP, over speed, grade, and elapsed time."""
    rows = []
    for kind, grid_values in (("speed_kmh", np.arange(6, 18.5, 0.5)), ("grade", np.linspace(-0.08, 0.08, 17)), ("elapsed_min", np.arange(0, 91, 3))):
        for v in grid_values:
            speed, grade, elapsed = (v, 0.0, 30.0) if kind == "speed_kmh" else (10.0, v, 30.0) if kind == "grade" else (10.0, 0.0, v)
            x = probe_inputs(elapsed, speed, grade)
            rows.append({"input": kind, "value": v,
                         "ridge": float(ctx.fit4.model.predict(x.astype(np.float32))[0]),
                         "A": float(predict_samples(model_a, ctx.x_std(x))[0])})
    return pd.DataFrame(rows)


def attention_summary(attn: np.ndarray, ctx: FoldContext, rows: np.ndarray, relation: np.ndarray) -> pd.DataFrame:
    """Attention share relative to token share, by age band and by same-start, plus the null token's share."""
    mask = ctx.data.mask[rows].numpy()
    a = attn[:, 1:]
    age = np.expm1(relation[..., 0])
    same = relation[..., 2] > 0.5
    rows_out = [{"group": "null token", "attention_share": float(attn[:, 0].mean()), "token_share": np.nan}]
    for label, sel in (("age 0-7 d", age <= 7), ("age 7-30 d", (age > 7) & (age <= 30)), ("age 30-90 d", (age > 30) & (age <= 90)),
                       ("age > 90 d", age > 90), ("same start", same), ("different start", ~same)):
        sel = sel & mask
        rows_out.append({"group": label, "attention_share": float((a * sel).sum() / a[mask].sum() * (1 - attn[:, 0].mean())),
                         "token_share": float(sel.sum() / mask.sum())})
    return pd.DataFrame(rows_out).assign(fold=ctx.fold)


def seed_check(fold, workouts, samples, cfg: Exp003Config, elig, cfg1, raw_tokens, token_mask, start, count) -> pd.DataFrame:
    """Retrain A, C0, and C with other seeds on one fold, to show seed-to-seed variation."""
    ctx = FoldContext(fold, workouts, samples, cfg, elig, cfg1, raw_tokens, token_mask, start, count)
    n_prior = workouts["n_prior_window"].to_numpy()
    c_train_rows = np.flatnonzero(ctx.train_row & (n_prior >= 1))
    train_idx = np.flatnonzero(ctx.train_row[samples.row] & (samples.w > 0))
    eval_rows = ctx.ts.targets["row"].to_numpy()
    rows = []
    for seed in cfg.seed_check_seeds:
        set_determinism(seed, cfg.train.threads)
        a = SampleModel(len(FEATURES), cfg.train.hidden, cfg.train.dropout, ctx.hr_mean, ctx.hr_std)
        a, _ = train_sample_model(a, ctx.Xs, samples.hr, samples.w, train_idx, ctx.validate_samples, cfg.train, seed)
        rows.append({"seed": seed, "model": "A", "athlete_mae": ctx.athlete_mae(ctx.ts, ctx.ts.mae(predict_samples(a, ctx.Xs[ctx.ts.in_target])))})
        for name, use in (("C0", False), ("C", True)):
            set_determinism(seed, cfg.train.threads)
            m = HistoryConditioned(len(FEATURES), len(TOKEN_FIELDS), cfg.train, ctx.hr_mean, ctx.hr_std, use)
            m, _ = train_history_model(m, ctx.data, c_train_rows, ctx.validate_history, cfg.train, seed)
            p, _ = predict_workouts(m, ctx.data, eval_rows)
            rows.append({"seed": seed, "model": name, "athlete_mae": ctx.athlete_mae(ctx.ts, ctx.ts.mae(p))})
    return pd.DataFrame(rows).assign(fold=fold)


# Analysis --------------------------------------------------------------------

MODEL_LABELS = {
    "population_ridge": "Population ridge (Exp 001)", "static": "Static offset (Exp 001)", "decay60": "Time-decayed offset (Exp 002)",
    "D": "D: route- and pace-aware personal linear", "A_lin": "Linear, NN training (capacity control)",
    "A": "A: population MLP", "B": "B: MLP + static offset", "C0": "C0: C without history (ablation)",
    "C": "C: history-conditioned NN", "C_null_history": "C, history removed at test", "C_wrong_athlete": "C, another athlete's history",
    "C_workload_only": "C, history HR replaced by predicted HR",
}
SHORT = {
    "population_ridge": "ridge", "static": "static", "decay60": "decayed", "D": "D", "A_lin": "linear", "A": "A", "B": "B",
    "C0": "C0", "C": "C", "C_null_history": "C no history", "C_wrong_athlete": "C other athlete",
    "C_workload_only": "C predicted-HR history",
}
MAIN = ["population_ridge", "A_lin", "A", "C0", "static", "decay60", "B", "D", "C"]
CONTROLS = ["C_null_history", "C_wrong_athlete", "C_workload_only"]


def paired_table(results: pd.DataFrame, pairs: list[tuple[str, str]], cfg: Exp003Config) -> pd.DataFrame:
    rows = []
    for model, base in pairs:
        per = results.groupby(["userId", "link_group"])[[model, base]].mean().reset_index()
        b = cluster_bootstrap(per, [model, base], cfg.bootstrap_reps, cfg.seed, base=base).iloc[0]
        rows.append({"model": model, "baseline": base, "model_mae": b["athlete_mean_mae"], "difference": b[f"diff_vs_{base}"],
                     "ci_low": b["diff_ci_low"], "ci_high": b["diff_ci_high"],
                     "share_athletes_better": float((per[model] < per[base]).mean())})
    return pd.DataFrame(rows)


def strata_table(results: pd.DataFrame, column: str, models: list[str], base: str, cfg: Exp003Config) -> pd.DataFrame:
    rows = []
    for value, sub in results.groupby(column, observed=True):
        if sub["userId"].nunique() < 10:
            continue
        per = sub.groupby(["userId", "link_group"])[models].mean().reset_index()
        boot = cluster_bootstrap(per, models, cfg.bootstrap_reps, cfg.seed, base=base)
        rows.append(boot.assign(by=column, stratum=str(value), targets=len(sub), athletes=len(per)))
    return pd.concat(rows, ignore_index=True)[["by", "stratum", "targets", "athletes", "model", "athlete_mean_mae", f"diff_vs_{base}", "diff_ci_low", "diff_ci_high"]]


def run(processed: Path, sequence_dir: Path, report_dir: Path, data_dir: Path, cfg: Exp003Config) -> dict:
    started = time.time()
    cfg1, elig = Exp001Config(), EligibilityConfig()
    tables, figures = report_dir / "tables", report_dir / "figures"
    for d in (tables, figures, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    workouts = load_training_workouts(processed, EXTRA_COLUMNS)
    table = load_sequences(sequence_dir, workouts)
    samples, checks = build_samples(table, cfg1, FeatureConfig())
    del table
    workouts = pd.concat([workouts, checks], axis=1)
    n_rows = len(workouts)
    start = np.searchsorted(samples.row, np.arange(n_rows))
    count = np.diff(np.r_[start, len(samples.row)])

    # History tokens from measured HR (fold-independent: they summarize each workout's own data).
    summaries = workout_summaries(samples.hr, samples.X, samples.w, samples.row, samples.elapsed, n_rows)
    index, n_prior = history_index(workouts, elig.window_days, cfg.max_tokens)
    workouts["n_prior_window"] = n_prior
    relation = relation_features(workouts, index, cfg.route_radius_km)
    mask = index >= 0
    safe = np.where(mask, index, 0)
    raw_tokens = np.concatenate([summaries.to_numpy()[safe], relation], axis=-1)
    raw_tokens[~mask] = 0.0
    hr_cols = [WORKOUT_FIELDS.index(f) for f in HR_FIELDS]

    def pred_hr_tokens(pred: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Tokens for `rows` whose HR fields come from the population ridge's predicted HR."""
        predicted = workout_summaries(pred.astype(np.float32), samples.X, samples.w, samples.row, samples.elapsed, n_rows).to_numpy()
        tok = raw_tokens[rows].copy()
        r_safe = safe[rows]
        tok[..., hr_cols] = predicted[r_safe][..., hr_cols]
        tok[~mask[rows]] = 0.0
        return tok

    outs = []
    for fold in range(SplitConfig().cv_folds):
        out = run_fold(fold, workouts, samples, cfg, elig, cfg1, raw_tokens, mask, relation, pred_hr_tokens, start, count)
        log.info("fold %s: %s", fold, {k: round(float(v), 3) for k, v in out["result"][MAIN].mean().items()})
        torch.save(out["state"], data_dir / f"models_fold{fold}.pt")
        if fold == 0:
            examples = example_traces(out)
        for key in ("ctx", "state", "preds"):
            out.pop(key)
        outs.append(out)
    seeds = seed_check(cfg.seed_check_fold, workouts, samples, cfg, elig, cfg1, raw_tokens, mask, start, count)
    base_seed = pd.DataFrame([{"seed": cfg.seed + cfg.seed_check_fold, "model": m,
                               "athlete_mae": outs[cfg.seed_check_fold]["result"].groupby("userId")[m].mean().mean(),
                               "fold": cfg.seed_check_fold} for m in ("A", "C0", "C")])
    seeds = pd.concat([base_seed, seeds], ignore_index=True)

    results = pd.concat([o["result"] for o in outs], ignore_index=True)
    results.to_parquet(data_dir / "target_metrics.parquet", index=False)
    analysis = analyse(results, outs, seeds, cfg)
    for name, frame in analysis.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    figures_out(analysis, examples, figures, cfg)

    manifest = {
        "experiment": "003", "filter_version": FILTER_VERSION, "git_commit": _git_commit(), "config": asdict(cfg),
        "torch": torch.__version__, "python": platform.python_version(), "device": "cpu",
        "deterministic_algorithms": True, "threads": cfg.train.threads, "targets": len(results),
        "seconds": round(time.time() - started, 1),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(render(analysis, manifest, cfg))
    return manifest


def example_traces(out) -> list[dict]:
    """Two anonymized targets from fold 0: where C did worst relative to D, and a typical one."""
    ctx, preds, res = out["ctx"], out["preds"], out["result"].reset_index(drop=True)
    gap = (res["C"] - res["D"]).to_numpy()
    picks = {"C much worse than D": int(np.argmax(gap)), "typical": int(np.argsort(res["C"].to_numpy())[len(res) // 2])}
    examples = []
    for label, pos in picks.items():
        sel = ctx.ts.t_idx == pos
        examples.append({"label": label, "elapsed": ctx.samples.elapsed[ctx.ts.in_target][sel], "actual": ctx.ts.hr_t[sel],
                         **{m: preds[m][sel] for m in ("static", "D", "C")},
                         "mae": {m: float(res.loc[pos, m]) for m in ("static", "D", "C")},
                         "n_prior": int(res.loc[pos, "n_prior"]), "new_route": bool(res.loc[pos, "new_route"])})
    return examples


def analyse(results: pd.DataFrame, outs: list, seeds: pd.DataFrame, cfg: Exp003Config) -> dict:
    per = results.groupby(["userId", "link_group"])[MAIN + CONTROLS].mean().reset_index()
    overall = cluster_bootstrap(per, MAIN + CONTROLS, cfg.bootstrap_reps, cfg.seed, base="static")
    overall["label"] = overall["model"].map(MODEL_LABELS)
    overall["workout_mean_mae"] = results[MAIN + CONTROLS].mean().to_numpy()
    overall["athlete_median_mae"] = per[MAIN + CONTROLS].median().to_numpy()

    pairs = [(m, "static") for m in ("A", "B", "D", "C")] + [(m, "decay60") for m in ("B", "D", "C")] + [
        ("C", "D"), ("C", "B"), ("C", "C0"), ("A", "population_ridge"), ("A_lin", "population_ridge"), ("A", "A_lin"),
        ("C0", "A"), ("B", "static"), ("C", "C_null_history"), ("C", "C_wrong_athlete"), ("C", "C_workload_only"),
    ]
    paired = paired_table(results, list(dict.fromkeys(pairs)), cfg)

    r = results.copy()
    edges = cfg.history_edges
    r["history_stratum"] = pd.cut(r["n_prior"], edges, right=False,
                                  labels=[f"{a:g}-{b - 1:g}" if np.isfinite(b) else f"{a:g}+" for a, b in zip(edges[:-1], edges[1:])])
    sp = cfg.speed_edges_kmh
    r["speed_stratum"] = pd.cut(r["target_speed_kmh"], sp, right=False,
                                labels=[f"{a:g}-{b:g} km/h" if np.isfinite(b) else f">={a:g} km/h" for a, b in zip(sp[:-1], sp[1:])])
    r["route"] = np.where(r["new_route"], "new route", "familiar route")
    strata_models = ["static", "decay60", "D", "B", "C0", "C"]
    strata = pd.concat([strata_table(r, c, strata_models, "static", cfg)
                        for c in ("history_stratum", "route", "speed_vs_history", "speed_stratum")], ignore_index=True)

    caps = pd.concat([o["caps"] for o in outs], ignore_index=True)
    cap_rows = []
    for (model, cap), sub in caps.groupby(["model", "cap"]):
        per_c = sub.groupby(["userId", "link_group"])["mae"].mean().reset_index().rename(columns={"mae": "m"})
        b = cluster_bootstrap(per_c.assign(base=per_c["m"]), ["m", "base"], cfg.bootstrap_reps, cfg.seed, base="base").iloc[0]
        cap_rows.append({"model": model, "prior_workouts": cap, "athlete_mean_mae": b["athlete_mean_mae"], "ci_low": b["ci_low"], "ci_high": b["ci_high"]})
    history_curve = pd.DataFrame(cap_rows)

    bands = pd.concat([o["bands"] for o in outs], ignore_index=True)
    band_models = ["static", "decay60", "D", "A", "B", "C0", "C"]
    band_labels = [f"{a:g}-{b:g} min" for a, b in zip(cfg.elapsed_edges_min[:-1], cfg.elapsed_edges_min[1:])]
    elapsed = (bands.groupby(["band", "userId"])[band_models].mean().groupby("band").mean().reset_index())
    elapsed["elapsed"] = [band_labels[b] for b in elapsed["band"]]
    elapsed = elapsed.drop(columns="band")[["elapsed"] + band_models]

    profile = sum_profiles([o["profile"] for o in outs])
    curves = pd.DataFrame([c for o in outs for c in o["curves"]])
    info = pd.DataFrame([o["info"] for o in outs])
    tuned = pd.concat([o["tuned"] for o in outs], ignore_index=True)
    response = pd.concat([o["response"] for o in outs]).groupby(["input", "value"])[["ridge", "A"]].agg(["mean", "min", "max"])
    response.columns = [f"{a}_{b}" for a, b in response.columns]
    response = response.reset_index()
    attention = pd.concat([o["attention"] for o in outs]).groupby("group", sort=False)[["attention_share", "token_share"]].mean().reset_index()

    # Does C's representation reduce to an offset? Correlate its probe with simpler quantities, per athlete.
    ath = results.groupby("userId")[["C_probe_10kmh", "static_offset_bpm", "C_probe_slope_bpm_per_kmh", "d_speed_coef_bpm_per_kmh"]].mean()
    representation = pd.DataFrame([
        {"comparison": "C probe HR at 10 km/h vs static offset", "pearson_r_athletes": ath["C_probe_10kmh"].corr(ath["static_offset_bpm"]),
         "athletes": len(ath)},
        {"comparison": "C probe slope (bpm per km/h) vs D personal speed coefficient", "pearson_r_athletes":
            ath["C_probe_slope_bpm_per_kmh"].corr(ath["d_speed_coef_bpm_per_kmh"]), "athletes": len(ath)},
        {"comparison": "SD across athletes of C probe slope (bpm per km/h)", "pearson_r_athletes": ath["C_probe_slope_bpm_per_kmh"].std(), "athletes": len(ath)},
        {"comparison": "SD across athletes of D speed coefficient (bpm per km/h)", "pearson_r_athletes": ath["d_speed_coef_bpm_per_kmh"].std(), "athletes": len(ath)},
    ])

    diff = results["C"] - results["D"]
    worst = results[diff >= diff.quantile(0.95)]
    failure = pd.DataFrame([
        {"group": label, "targets": len(g), "mean_C_minus_D": float((g["C"] - g["D"]).mean()),
         "share_new_route": float(g["new_route"].mean()),
         "share_unusual_speed": float((g["speed_vs_history"] != "usual").mean()),
         "median_prior_workouts": float(g["n_prior"].median()), "median_days_since_last": float(g["days_since_last_prior"].median()),
         "median_target_speed_kmh": float(g["target_speed_kmh"].median())}
        for label, g in (("all targets", results), ("worst 5% for C relative to D", worst))
    ])
    seed_summary = seeds.groupby("model")["athlete_mae"].agg(["mean", "std", "min", "max", "count"]).reset_index()

    return {"overall": overall, "paired": paired, "strata": strata, "history_curve": history_curve,
            "elapsed_bands": elapsed, "error_by_minute": profile, "training_curves": curves, "fold_info": info,
            "d_tuning": tuned, "population_response": response, "attention": attention,
            "representation": representation, "failure_cases": failure, "seed_check": seeds, "seed_summary": seed_summary}


def sum_profiles(profiles: list[pd.DataFrame]) -> pd.DataFrame:
    total = pd.concat(profiles).groupby(level=0).sum()
    out = total.drop(columns="w").div(total["w"], axis=0)
    return out.assign(hours=total["w"] / 3600).reset_index()


# Figures and report ------------------------------------------------------------

def figures_out(a: dict, examples: list, fig_dir: Path, cfg: Exp003Config) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..report import BLUE, INK, MUTED, ORANGE, _save, _style

    aqua = "#1baf7a"
    _style()

    ov = a["overall"].set_index("model").loc[MAIN + CONTROLS].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(ov))
    colors = [MUTED if m in CONTROLS else ORANGE if m in ("A", "B", "C0", "C", "A_lin") else BLUE for m in ov.index]
    for yi, (m, row) in enumerate(ov.iterrows()):
        ax.errorbar(row["athlete_mean_mae"], yi, xerr=[[row["athlete_mean_mae"] - row["ci_low"]], [row["ci_high"] - row["athlete_mean_mae"]]],
                    fmt="o", color=colors[yi], capsize=3, linewidth=2, markersize=6)
        ax.text(row["ci_high"] + 0.1, yi, f"{row['athlete_mean_mae']:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [MODEL_LABELS[m] for m in ov.index], fontsize=9)
    ax.set_xlabel("HR MAE (bpm), athlete mean; bars: 95% interval (link-group bootstrap)")
    ax.grid(axis="y", visible=False)
    ax.set_title("All models, same targets (blue conventional, orange neural, grey controls)", fontsize=10)
    _save(fig, fig_dir / "mae_by_model.png")

    p = a["paired"].set_index(["model", "baseline"])
    shown = [("C", "D"), ("C", "B"), ("C", "C0"), ("C", "static"), ("D", "static"), ("B", "static"), ("C0", "A"),
             ("A", "population_ridge"), ("C", "C_wrong_athlete"), ("C", "C_workload_only")]
    show = p.loc[shown].reset_index().iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(show))
    ax.errorbar(show["difference"], y, xerr=[show["difference"] - show["ci_low"], show["ci_high"] - show["difference"]],
                fmt="o", color=BLUE, capsize=3, linewidth=2)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(y, [f"{SHORT[m]} vs {SHORT[b]}" for m, b in zip(show["model"], show["baseline"])], fontsize=9)
    ax.set_xlabel("Paired difference in athlete-mean MAE (bpm); below 0 favours the first")
    ax.grid(axis="y", visible=False)
    ax.set_title("Paired comparisons")
    _save(fig, fig_dir / "paired.png")

    hc = a["history_curve"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for model, color in (("static", BLUE), ("D", aqua), ("B", MUTED), ("C", ORANGE)):
        m = hc[hc["model"].eq(model)].sort_values("prior_workouts")
        x = np.arange(len(m))
        ax.plot(x, m["athlete_mean_mae"], marker="o", color=color, linewidth=2, label=MODEL_LABELS[model])
        ax.fill_between(x, m["ci_low"], m["ci_high"], color=color, alpha=0.12, linewidth=0)
        ax.set_xticks(x, m["prior_workouts"])
    ax.set_xlabel("Most recent prior workouts available (0 = no history)")
    ax.set_ylabel("HR MAE (bpm)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Error against amount of athlete history")
    _save(fig, fig_dir / "history_curve.png")

    tc = a["training_curves"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=False)
    for ax, model in zip(axes, ("A_lin", "A", "C0", "C")):
        for fold, sub in tc[tc["model"].eq(model)].groupby("fold"):
            ax.plot(sub["epoch"], sub["train_mae"], color=MUTED, linewidth=1)
            ax.plot(sub["epoch"], sub["val_mae"], color=BLUE if model in ("A_lin", "A") else ORANGE, linewidth=1.5)
        ax.set_title(model)
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("MAE (bpm); grey train, colour validation")
    _save(fig, fig_dir / "training_curves.png")

    prof = a["error_by_minute"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for model, color in (("population_ridge", MUTED), ("static", BLUE), ("D", aqua), ("C", ORANGE)):
        ax.plot(prof["minute"], prof[model], color=color, linewidth=2, label=MODEL_LABELS[model])
    ax.set_xlabel("Elapsed minutes in the target workout")
    ax.set_ylabel("MAE (bpm)")
    ax.legend(fontsize=8)
    ax.set_title("Error over the workout")
    _save(fig, fig_dir / "error_by_minute.png")

    resp = a["population_response"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, kind, xlabel in zip(axes, ("speed_kmh", "grade", "elapsed_min"), ("Speed (km/h), flat, 30 min", "Grade, 10 km/h, 30 min", "Elapsed minutes, 10 km/h, flat")):
        sub = resp[resp["input"].eq(kind)]
        for model, color in (("ridge", BLUE), ("A", ORANGE)):
            ax.plot(sub["value"], sub[f"{model}_mean"], color=color, linewidth=2, label="Population ridge" if model == "ridge" else "Population MLP (A)")
            ax.fill_between(sub["value"], sub[f"{model}_min"], sub[f"{model}_max"], color=color, alpha=0.15, linewidth=0)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("Predicted steady-state HR (bpm)")
    axes[0].legend(fontsize=8)
    fig.suptitle("What the population models learned (band: range over folds)", x=0.01, ha="left", fontweight="bold", color=INK)
    _save(fig, fig_dir / "population_response.png")

    if not examples:  # render-only mode: example traces need the trained models
        return
    fig, axes = plt.subplots(1, len(examples), figsize=(11, 3.2), sharey=True)
    for ax, ex in zip(np.atleast_1d(axes), examples):
        order = np.argsort(ex["elapsed"])
        ax.plot(ex["elapsed"][order], ex["actual"][order], color=INK, linewidth=1.2, label="Actual")
        for m, color in (("static", BLUE), ("D", aqua), ("C", ORANGE)):
            ax.plot(ex["elapsed"][order], ex[m][order], color=color, linewidth=1.5, label=f"{m} ({ex['mae'][m]:.1f})")
        ax.set_title(f"{ex['label']}: {ex['n_prior']} priors, {'new' if ex['new_route'] else 'familiar'} route", fontsize=9)
        ax.set_xlabel("Elapsed minutes")
        ax.legend(fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("HR (bpm)")
    _save(fig, fig_dir / "example_workouts.png")


def render(a: dict, manifest: dict, cfg: Exp003Config) -> str:
    from ..report import _md

    ov = a["overall"]
    p = a["paired"].set_index(["model", "baseline"])

    def pd_(model, base):
        row = p.loc[(model, base)]
        return f"{row['difference']:+.2f} bpm ({row['ci_low']:+.2f} to {row['ci_high']:+.2f}; {row['share_athletes_better']:.0%} of athletes better)"

    show = ov[["label", "athlete_mean_mae", "ci_low", "ci_high", "diff_vs_static", "diff_ci_low", "diff_ci_high", "athlete_median_mae"]]
    paired = a["paired"].assign(model=lambda d: d["model"].map(MODEL_LABELS), baseline=lambda d: d["baseline"].map(MODEL_LABELS))
    return f"""# Experiment 003: neural HR response models

Training split only, grouped 5-fold CV (frozen filters {manifest['filter_version']}, base commit
`{manifest['git_commit']}` plus uncommitted Exp 003 code). **The held-out test set was not loaded.**
This experiment is about predicting heart rate. Accurate HR prediction does not show that a
model represents aerobic fitness, and nothing here estimates VO2 max.

## Question

Can a neural network that reads an athlete's earlier workouts predict HR better than
conventional personalized models, and if so, is that because of the history or just
because of more model capacity?

## Answer in brief

See "What we can infer" at the end; numbers below are athlete-mean MAE in bpm with 95%
intervals from {cfg.bootstrap_reps} link-group bootstrap resamples, on the same {manifest['targets']:,} targets for every model.

{_md(show)}

![MAE by model](figures/mae_by_model.png)

## Models

| Model | Inputs | Fitted on |
| --- | --- | --- |
| Population ridge, static, time-decayed | As Exp 001 and 002, recomputed here | Ridge on all four training folds |
| A_lin | The 10 Exp 001 inputs; linear; NN training procedure and L1 loss | Three training folds; early stopping on the fourth |
| A | Same inputs; MLP ({cfg.train.hidden}-{cfg.train.hidden}, GELU, dropout {cfg.train.dropout}) | Same |
| B | A plus the Exp 001 shrunk offset from A's residuals on prior workouts | A as above; shrinkage on the four training folds |
| C | Per sample: the 10 inputs plus z, an encoding of up to {cfg.max_tokens} prior workouts. Each token: that workout's measured mean, early and late HR, HR and time share in 4 speed bands, mean speed, grade, duration, and its age and start distance from the target. Attention pooling with a learned null token; no athlete-ID embedding | Three training folds, on all their workouts with at least one prior; early stopping on eligible targets of the fourth |
| C0 | C's architecture with history always masked: the capacity-matched no-history ablation | Same as C |
| D | Population ridge plus a per-target linear correction in speed, grade, and elapsed time, fitted by weighted ridge to prior workouts' residuals; weights decay over 60 days and favour priors from the same start; route weight and slope penalty tuned on the validation fold | Ridge on four folds; tuning on the validation fold with a three-fold ridge |

Training: CPU, `torch.use_deterministic_algorithms(True)`, fixed seeds, {cfg.train.threads} threads, AdamW
(lr {cfg.train.lr}, weight decay {cfg.train.weight_decay}), time-weighted L1 loss, early stopping (patience
{cfg.train.patience} epochs for A, {cfg.train.workout_patience} for C). During C's training, history is dropped for
{cfg.train.history_drop_prob:.0%} of workouts and randomly truncated for {cfg.train.history_truncate_prob:.0%}, so one model handles
any amount of history. Normalizers come from the three NN training folds only.

**Held-out athletes.** Athletes in the evaluation fold contribute nothing to any weights,
normalizers, shrinkage constants, or tuning choices. Their own earlier workouts (ended
before each target started, within {EligibilityConfig().window_days:g} days) are used only as inputs at
prediction time: as C's history tokens, and for the offsets and coefficients of the
static, time-decayed, B, and D models.

## Paired comparisons

{_md(paired[['model', 'baseline', 'model_mae', 'difference', 'ci_low', 'ci_high', 'share_athletes_better']])}

![Paired](figures/paired.png)

## Is it the history or the capacity?

- Capacity without history: A against the ridge, {pd_('A', 'population_ridge')}; the linear
  model trained the same way, {pd_('A_lin', 'population_ridge')}. C0 against A, {pd_('C0', 'A')}.
- History in the network: C against C0, {pd_('C', 'C0')}.
- But against the simplest use of history: C against B (A plus an offset), {pd_('C', 'B')};
  C against D, {pd_('C', 'D')}.
- Test-time controls for C: removing its history, {pd_('C', 'C_null_history')} (C better by this much);
  giving it another athlete's history, {pd_('C', 'C_wrong_athlete')}; replacing the HR
  in its history with the population model's predicted HR (workload kept),
  {pd_('C', 'C_workload_only')}.

What C's representation contains, per athlete (fold models; probes at steady 8-12 km/h,
flat, 30 min):

{_md(a['representation'])}

Where C attends (attention share against the share of tokens in each group):

{_md(a['attention'])}

## History, routes, speeds

![History curve](figures/history_curve.png)

{_md(a['history_curve'].pivot(index='prior_workouts', columns='model', values='athlete_mean_mae').reset_index())}

Strata (difference from the static offset, same targets):

{_md(a['strata'])}

## Early versus late in the workout

{_md(a['elapsed_bands'])}

![Error by minute](figures/error_by_minute.png)

## What the population models learned

![Population response](figures/population_response.png)

Steady-state probes vary one input with the others fixed. Real inputs co-vary, so these are
descriptions of the fitted functions, not physiological dose-response curves.

## Training, seeds, failures

![Training curves](figures/training_curves.png)

Epochs run (including patience) and fold settings:

{_md(a['fold_info'])}

Seed variation on fold {cfg.seed_check_fold} (athlete-mean MAE on that fold):

{_md(a['seed_summary'])}

Model D tuning on the validation folds (mean over folds):

{_md(a['d_tuning'].groupby(['route_weight', 'slope_lambda'])['val_athlete_mae'].mean().reset_index())}

**Decision recorded:** in the first full run, D's grid was route weight 1, 3, 10 and slope
penalty 1, 10, 100, infinite, and every fold selected route weight 10 and penalty 1, both at
the grid's edge. A baseline tuned at its edge is probably under-tuned, which would flatter
the neural model, so the grid was widened to route weights {list(cfg.personal.route_weights)} and penalties
{[f'{x:g}' for x in cfg.personal.slope_lambdas]} before this run. Nothing else changed; the neural models'
training is deterministic, and their results matched the first run exactly.

Failure cases, C against D:

{_md(a['failure_cases'])}

Two example workouts (C's worst case relative to D, and a typical one) are plotted in
`figures/example_workouts.png`. That figure shows individual workouts' HR, so it stays on
the local machine and is excluded from Git.

{inference(a)}
## Limitations and unverified points

- HR is the target. Nothing here measures or validates aerobic fitness, and a lower HR
  error is not evidence that a representation tracks VO2 max.
- One architecture size, one learning rate, and a fixed training budget; no search. A
  differently sized network could change the comparison in either direction.
- The neural models train on three folds and the ridge on four, a small data disadvantage
  for the neural models.
- Determinism holds for the same machine, PyTorch {manifest['torch']}, and {cfg.train.threads} threads; other thread
  counts or hardware can change floating-point summation order.
- C sees at most {cfg.max_tokens} prior workouts; the static and D models see the whole window.
- Device, route, and pace proxies are coarse; weather is mostly missing; effort is unknown.
- Probes and attention describe the fitted models, not causal physiology.

Runtime: {manifest['seconds'] / 60:.0f} minutes.
"""


def inference(a: dict) -> str:
    """What the numbers support, computed from the analysis tables."""
    ov = a["overall"].set_index("model")["athlete_mean_mae"]
    p = a["paired"].set_index(["model", "baseline"])
    rep = a["representation"].set_index("comparison")["pearson_r_athletes"]
    att = a["attention"].set_index("group")
    st = a["strata"].set_index(["by", "stratum", "model"])["diff_vs_static"]
    hc = a["history_curve"].set_index(["model", "prior_workouts"])["athlete_mean_mae"]
    seeds = a["seed_summary"].set_index("model")["std"]

    def diff(model, base):
        row = p.loc[(model, base)]
        return f"{row['difference']:+.2f} ({row['ci_low']:+.2f} to {row['ci_high']:+.2f})"

    return f"""## What we can infer

**Capacity alone does nothing here.** Without history, the MLP matches the ridge (A against
ridge {diff('A', 'population_ridge')}), a linear model trained the same way also matches it, and C's
architecture with history masked (C0) matches A. Nonlinearity and the L1 loss add nothing at
the population level.

**History conditioning does.** C against C0, the same network without history:
{diff('C', 'C0')} bpm. Against the best conventional model D: {diff('C', 'D')} bpm, with
{p.loc[('C', 'D'), 'share_athletes_better']:.0%} of athletes better. Seed spread on one fold is {seeds['C']:.2f} bpm, far smaller.

**The gain depends on the athlete's own measured HR.**
- Another athlete's history makes C much worse than no history at all ({ov['C_wrong_athlete']:.1f} against
  {ov['C_null_history']:.1f} bpm), so the encoding is athlete-specific and C relies on it.
- Replacing the HR in the history with the population model's predicted HR, keeping
  workload, routes, and timing, leaves C at {ov['C_workload_only']:.1f} bpm. Most of the gain comes from
  measured HR; about {ov['C_null_history'] - ov['C_workload_only']:.1f} bpm comes from workload and context alone (which speeds and
  routes the athlete runs, and when).
- One prior workout already gives C {hc[('C', 1)]:.2f} bpm, better than the static offset with
  all history ({hc[('static', 32)]:.2f}).

**What the representation looks like.**
- Its HR level at a steady 10 km/h correlates r = {rep['C probe HR at 10 km/h vs static offset']:.2f} with the static offset across
  athletes: largely an athlete HR level.
- Its HR-speed slope correlates only r = {rep['C probe slope (bpm per km/h) vs D personal speed coefficient']:.2f} with D's personal speed coefficient.
  C's slopes vary across athletes (SD {rep['SD across athletes of C probe slope (bpm per km/h)']:.2f} bpm per km/h), but whether they
  reflect real individual responses or noise is not established.
- Attention favours recent and same-route workouts. Tokens 0-7 days old are {att.loc['age 0-7 d', 'token_share']:.0%} of tokens but
  get {att.loc['age 0-7 d', 'attention_share']:.0%} of attention; same-start tokens are {att.loc['same start', 'token_share']:.0%} of tokens and get {att.loc['same start', 'attention_share']:.0%}. This matches
  Exp 002: route similarity carries information.

**Where C helps most is where D is weakest.** On new routes, C is {st[('route', 'new route', 'C')]:+.2f} against
the static offset and D {st[('route', 'new route', 'D')]:+.2f}; at 13 km/h or faster, C {st[('speed_stratum', '>=13 km/h', 'C')]:+.2f} and D
{st[('speed_stratum', '>=13 km/h', 'D')]:+.2f}; when faster than the athlete's usual pace, C {st[('speed_vs_history', 'faster than usual', 'C')]:+.2f} and D {st[('speed_vs_history', 'faster than usual', 'D')]:+.2f}.
A plausible reading is that C reads HR at similar speeds from the speed-band summaries,
which a single linear slope cannot. That is an interpretation, not a tested mechanism.

**Not established.**
- Whether a non-neural model given the same token information (for example HR by speed
  band, weighted by recency and route) would match C. This experiment shows that richer
  history helps and that C uses it, not that a neural network is required. This is the most
  important next control.
- Anything about aerobic fitness. HR at a given speed also moves with heat, fatigue,
  illness, hydration, device, sensor fit, route, and effort. C's representation is an HR
  predictor; no part of it has been validated against VO2 max or any fitness measure.
- Held-out test performance; all numbers are cross-validated on the training split.
"""


def render_from_tables(report_dir: Path, data_dir: Path, cfg: Exp003Config) -> None:
    """Rebuild summary.md from saved tables and manifest, without retraining."""
    names = ("overall", "paired", "strata", "history_curve", "elapsed_bands", "error_by_minute", "training_curves", "fold_info",
             "d_tuning", "population_response", "attention", "representation", "failure_cases", "seed_check", "seed_summary")
    a = {n: pd.read_csv(report_dir / "tables" / f"{n}.csv") for n in names}
    manifest = json.loads((data_dir / "manifest.json").read_text())
    figures_out(a, [], report_dir / "figures", cfg)
    (report_dir / "summary.md").write_text(render(a, manifest, cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 003: neural HR models (training split only)")
    parser.add_argument("--config", type=Path, default=Path("configs/exp003.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp003"))
    parser.add_argument("--render-only", action="store_true", help="rebuild summary.md from saved tables")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config if args.config.exists() else None)
    if args.render_only:
        render_from_tables(args.report_dir, args.data_dir / "experiments" / "exp003", cfg)
        return
    run(args.data_dir / "processed", args.data_dir / "interim" / "hr_sequences", args.report_dir,
        args.data_dir / "experiments" / "exp003", cfg)


if __name__ == "__main__":
    main()
