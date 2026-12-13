from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from fitrec.vo2 import exp010
from fitrec.vo2.exp014 import (PREREGISTERED, fit, fitness_weights, high_fit_split, load_config, outcome, paired,
                               preprocessor, solve)

CFG = load_config(Path("configs/exp014.json"))


def frame(n_people=120, seed=0):
    """Synthetic development-like table: some people have two tests."""
    rng = np.random.default_rng(seed)
    ids = np.r_[np.arange(n_people), np.arange(0, n_people, 4)]
    n = len(ids)
    fit_ = rng.normal(47, 8, n_people)[ids]
    df = pd.DataFrame({"ID": ids, "ID_test": [f"t{i}" for i in range(n)], "age": rng.uniform(18, 60, n),
                       "sex_female": (rng.random(n) < 0.3).astype(float), "weight": rng.normal(72, 10, n),
                       "height": rng.normal(174, 8, n), "hr_start": rng.normal(95, 10, n),
                       "hr_slope": 12 - 0.1 * fit_ + rng.normal(0, 1, n), "speed_at_cutoff": 0.2 * fit_ + rng.normal(0, 1, n),
                       "protocol_ramp": (rng.random(n) < 0.5).astype(float)})
    df.loc[::17, "hr_slope"] = np.nan
    df["vo2peak_rel"] = fit_ + rng.normal(0, 2, n)
    df["fold"] = df["ID"] % 5
    df["test_number"] = df.groupby("ID").cumcount()
    return df


def test_config_matches_preregistration():
    assert CFG.baseline == "ridge" and CFG.approaches == ("ridge_weighted", "ridge_poly2", "ridge_calib")
    assert CFG.noninferiority_margin == 0.25 and CFG.calib_lambda == 1.0 and CFG.high_fit_share == 0.2
    assert CFG.target == "vo2peak_rel" and CFG.dev_folds == (0, 1, 2, 3, 4)
    assert "tests/test_vo2_exp014.py" in PREREGISTERED and "docs/phase2/exp014_preregistration.md" in PREREGISTERED


def test_solve_without_penalty_is_ridge_and_penalty_moves_slope_to_one():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(300, 4))
    y = Z @ [1.0, 0.5, 0, 0] + rng.normal(0, 1.5, 300)
    b, b0 = solve(Z, y, 10.0)
    m = Ridge(alpha=10.0).fit(Z, y)
    np.testing.assert_allclose(b, m.coef_)
    assert b0 == pytest.approx(m.intercept_)
    # the closed form with a vanishing penalty is the same ridge
    b2, b02 = solve(Z, y, 10.0, lam=1e-12)
    np.testing.assert_allclose(b2, m.coef_, rtol=1e-8)
    assert b02 == pytest.approx(m.intercept_, rel=1e-8)

    def slope(lam):
        beta, c = solve(Z, y, 10.0, lam=lam)
        p = Z @ beta + c
        return np.cov(p, y)[0, 1] / np.var(y, ddof=1)

    assert slope(1e-12) < slope(1.0) < slope(1e6)
    assert slope(1e6) == pytest.approx(1.0, abs=1e-3)


def test_fitness_weights_upweight_rare_levels_with_cap():
    y = np.r_[np.full(50, 46.0), np.full(5, 62.0), [80.0]]
    w = fitness_weights(y, 5.0, 5.0)
    assert w[-2] > w[0] and w.max() <= 5.0
    assert fitness_weights(np.r_[np.full(10, 41.0), np.full(10, 47.0)], 5.0, 5.0) == pytest.approx(np.ones(20))


def test_high_fit_split_is_participant_disjoint_and_takes_the_fittest():
    df = frame()
    tr, te = high_fit_split(df, 0.2)
    assert not set(tr["ID"]) & set(te["ID"]) and len(tr) + len(te) == len(df)
    assert te["ID"].nunique() == round(0.2 * df["ID"].nunique())
    fitness = df.groupby("ID")["vo2peak_rel"].mean()
    assert fitness[list(set(te["ID"]))].min() >= fitness[list(set(tr["ID"]))].max()


def test_baseline_reproduces_exp010_ridge_ds():
    df = frame()
    cfg10 = exp010.load_config(Path("configs/exp010.json"))
    tr, te = df[df["fold"] != 0], df[df["fold"] == 0]
    ref, m10 = exp010.fit_predict("ridge_DS", tr, te, "vo2peak_rel", cfg10)
    m = fit("ridge", tr, CFG)
    assert m.alpha == m10.best_params_["ridge__alpha"]
    np.testing.assert_allclose(m.predict(te[list(CFG.features)]), ref, rtol=1e-10)


def test_every_approach_fits_and_poly_expands_features():
    df = frame()
    for name in ("ridge_weighted", "ridge_poly2", "ridge_calib"):
        p = fit(name, df, CFG).predict(df[list(CFG.features)])
        assert np.isfinite(p).all()
    assert preprocessor(2).fit(df[list(CFG.features)]).transform(df[list(CFG.features)]).shape[1] > 30


def test_outcome_rules():
    assert outcome({"lo": -1.0, "hi": -0.1}, {"hi": 0.2}, 0.25) == "success"
    assert outcome({"lo": -1.0, "hi": -0.1}, {"hi": 0.3}, 0.25) == "tradeoff"
    assert outcome({"lo": -0.5, "hi": 0.1}, {"hi": -0.1}, 0.25) == "no high-fitness gain"
    assert outcome({"lo": 0.1, "hi": 0.5}, {"hi": -0.1}, 0.25) == "worse for the high fit"


def test_paired_difference_matches_participant_means():
    pr = pd.DataFrame({"ID": [1, 1, 2, 1, 1, 2], "target": "vo2peak_rel", "model": ["a"] * 3 + ["b"] * 3,
                       "pred": [50.0, 52.0, 40.0, 50.0, 50.0, 40.0], "label": [50.0, 50.0, 44.0, 50.0, 50.0, 40.0]})
    r = paired(pr, "a", "b", "ae", CFG)
    assert r["diff"] == pytest.approx(((1.0 + 4.0) - 0.0) / 2)
    assert paired(pr, "a", "b", "sb", CFG)["diff"] == pytest.approx(((1.0 - 4.0) - 0.0) / 2)


def test_run_end_to_end_on_synthetic_development_data(tmp_path):
    """The whole run, including the Exp 010 reproduction check, on a synthetic stand-in."""
    import json

    from fitrec.vo2.data import sha256
    from fitrec.vo2.exp014 import run

    df = frame().assign(sex=lambda d: np.where(d["sex_female"] == 1, "F", "M"))
    cfg10 = exp010.load_config(Path("configs/exp010.json"))
    ref = []
    for fold in range(5):
        tr, te = df[df["fold"] != fold], df[df["fold"] == fold]
        p, _ = exp010.fit_predict("ridge_DS", tr, te, "vo2peak_rel", cfg10)
        ref.append(pd.DataFrame({"ID_test": te["ID_test"], "model": "ridge_DS", "target": "vo2peak_rel", "pred": p}))
    e10, e09 = tmp_path / "exp010", tmp_path / "exp009"
    e10.mkdir(), e09.mkdir()
    df.to_parquet(e10 / "features.parquet", index=False)
    pd.concat(ref).to_parquet(e10 / "predictions.parquet", index=False)
    (e10 / "manifest.json").write_text(json.dumps({"outputs_sha256": {"features.parquet": sha256(e10 / "features.parquet")}}))
    pd.DataFrame({"ID": df["ID"].unique(), "split": (df["ID"].unique() % 5).astype(str)}).to_parquet(e09 / "malaga_splits.parquet")
    run(Path("configs/exp014.json"), e09, e10, tmp_path / "out", tmp_path / "report")
    text = (tmp_path / "report" / "summary.md").read_text()
    assert "ridge_calib" in text and "not an independent" in text
    comp = pd.read_csv(tmp_path / "report" / "tables" / "comparisons.csv")
    assert set(comp["outcome"]) <= {"success", "tradeoff", "no high-fitness gain", "worse for the high fit"}
    assert len(pd.read_csv(tmp_path / "report" / "tables" / "lambda_sweep.csv")) == 7
