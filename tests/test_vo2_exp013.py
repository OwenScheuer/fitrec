import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fitrec.vo2 import exp013
from fitrec.vo2.exp013 import (PREREGISTERED, export, gate, load_frozen, predict_frozen, statement, tcd_labels,
                               tcd_unit_rule)


def test_external_model_drops_hr_start_and_config_is_complete():
    raw = json.loads(Path("configs/exp013.json").read_text())
    ext = raw["external_model"]
    assert "hr_start" not in ext["features"] and ext["features"] == ["hr_slope_stage", "speed_at_cutoff_stage", "protocol_ramp"]
    assert raw["experiment"]["primary_comparison"] == ["ridge_DS", "ridge_D"]
    assert "configs/exp013_frozen_models.json" in PREREGISTERED and "tests/test_vo2_exp013.py" in PREREGISTERED


def test_frozen_export_reproduces_the_fitted_pipeline_with_missing_values():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    X.loc[::7, "b"] = np.nan
    y = 2 * X["a"].to_numpy() + rng.normal(size=200)
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge())
    m = GridSearchCV(pipe, {"ridge__alpha": [0.1, 10.0]}, cv=3).fit(X, y)
    p = export(m, ["a", "b", "c"])
    assert p["indicator_features"] == ["b"]
    test = X.copy()
    test.loc[:5, ["a", "c"]] = np.nan  # missing where training had none: imputed, no indicator
    np.testing.assert_allclose(predict_frozen(p, test), m.predict(test), rtol=1e-10)
    json.dumps(p)  # plain numbers only


def test_frozen_file_hash_is_checked(tmp_path):
    f, h = tmp_path / "m.json", tmp_path / "m.sha256"
    f.write_text(json.dumps({"models": {}}))
    h.write_text(hashlib.sha256(f.read_bytes()).hexdigest() + "  m.json\n")
    assert load_frozen(f, h) == {"models": {}}
    f.write_text(json.dumps({"models": {"x": 1}}))
    with pytest.raises(SystemExit):
        load_frozen(f, h)


def test_gate_refuses_without_confirmation_and_in_the_wrong_order(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="confirm-open"):
        gate("malaga", False)
    monkeypatch.setattr(exp013, "committed", lambda paths: True)
    monkeypatch.setattr(exp013, "SEALED_MALAGA", tmp_path / "opened_malaga.json")
    monkeypatch.setattr(exp013, "SEALED_TCD", tmp_path / "opened_tcd.json")
    with pytest.raises(SystemExit, match="Málaga first"):
        gate("tcd", True)
    (tmp_path / "opened_malaga.json").write_text("{}")
    with pytest.raises(SystemExit, match="already been opened"):
        gate("malaga", True)
    gate("tcd", True)
    monkeypatch.setattr(exp013, "committed", lambda paths: False)
    with pytest.raises(SystemExit, match="commit"):
        gate("tcd", True)


def test_unit_rule():
    w = pd.Series([70.0, 80.0])
    rel, unit = tcd_unit_rule(pd.Series([55.0, 60.0]), w)
    assert unit == "mL/kg/min" and rel.tolist() == [55.0, 60.0]
    rel, unit = tcd_unit_rule(pd.Series([3.5, 4.0]), w)
    assert unit.startswith("L/min") and rel.tolist() == pytest.approx([50.0, 50.0])
    with pytest.raises(SystemExit):
        tcd_unit_rule(pd.Series([300.0, 400.0]), w)


def test_non_numeric_labels_become_missing_not_errors():
    frame = pd.DataFrame({"vo2max": [61.0, ">40.8", None, 55.0]}).astype(object)
    numeric = pd.to_numeric(frame["vo2max"], errors="coerce")
    assert numeric.isna().tolist() == [False, True, True, False]
    assert int((numeric.isna() & frame["vo2max"].notna()).sum()) == 1
    rel, unit = tcd_unit_rule(numeric.dropna(), pd.Series([70.0, 70.0]))
    assert unit == "mL/kg/min"


def _xlsx(rows) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_tcd_labels_reads_only_requested_files(tmp_path):
    (tmp_path / "tcd").mkdir()
    with zipfile.ZipFile(tmp_path / "tcd" / "data_v2.zip", "w") as zf:
        zf.writestr("data/Data_Summary.xlsx", _xlsx([["file", "vo2max", "weight"], ["a.xlsx", 61.0, 70], ["b.xlsx", 55.0, 60]]))
        for name, v in [("a.xlsx", 61.0), ("b.xlsx", 55.0)]:
            wb = openpyxl.Workbook()
            wb.active.title = "Sheet1"
            wb.create_sheet("Sheet3").append(["VO2max", v])
            buf = io.BytesIO()
            wb.save(buf)
            zf.writestr(f"data/{name}", buf.getvalue())
    lab = tcd_labels(tmp_path, ["a.xlsx"])
    assert lab["file"].tolist() == ["a.xlsx"] and lab["vo2max"].tolist() == [61.0] and lab["sheet3_vo2max"].tolist() == [61.0]


def test_statement_distinguishes_the_two_conclusions():
    assert "second lab" in statement("supported", "supported")
    assert "not shown" in statement("supported", "not supported")
    assert "Unexpected" in statement("not supported", "supported")
    assert "did not replicate" in statement("reversed", "not supported")


def test_tcd_post_label_path_runs_end_to_end_with_the_frozen_models(tmp_path, monkeypatch):
    """Everything open_tcd does after reading labels, on a synthetic TCD-like frame."""
    from types import SimpleNamespace

    from fitrec.vo2.exp013 import TCD_MODELS, predictions, write_report

    frozen = load_frozen()["models"]
    rng = np.random.default_rng(0)
    n = 60
    frame = pd.DataFrame({"ID": np.repeat(np.arange(40), [2] * 20 + [1] * 20), "age": rng.uniform(18, 50, n),
                          "sex_female": (rng.random(n) < 0.3).astype(float), "weight": rng.normal(70, 8, n),
                          "height": rng.normal(175, 8, n), "hr_slope_stage": rng.normal(9, 3, n),
                          "speed_at_cutoff_stage": rng.normal(12, 2, n), "protocol_ramp": 0.0})
    frame.loc[3, "hr_slope_stage"] = np.nan  # a missing stage feature must be imputed, not fail
    frame["ID_test"] = [f"f{i}.xlsx" for i in range(n)]
    frame["test_number"] = frame.groupby("ID").cumcount()
    frame["sex"] = np.where(frame["sex_female"] == 1, "F", "M")
    frame["vo2peak_rel"] = rng.normal(55, 8, n)
    frame["vo2peak_abs"] = frame["vo2peak_rel"] * frame["weight"] / 1000
    raw = json.loads(Path("configs/exp013.json").read_text())["experiment"]
    cfg = SimpleNamespace(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    pr = predictions(frame, frozen, list(TCD_MODELS), cfg)
    assert pr["pred"].notna().all() and set(pr["model"]) == set(TCD_MODELS)
    monkeypatch.setattr(exp013, "REPORT", tmp_path)
    by_sex = pr.assign(sex=pr["ID_test"].map(frame.set_index("ID_test")["sex"]), ae=(pr["pred"] - pr["label"]).abs(),
                       e=pr["pred"] - pr["label"]).groupby(["target", "model", "sex"]).agg(
        tests=("ae", "size"), mae_tests=("ae", "mean"), mean_error=("e", "mean")).reset_index()
    r = write_report("tcd", pr, cfg, [("ridge_DS_stage_ext", "ridge_D_stage")],
                     {"tcd_label_check": pd.DataFrame([{"unit_rule": "mL/kg/min"}]), "tcd_by_sex": by_sex}, "# test")
    assert r["verdict"] in {"supported", "not supported", "reversed"} and (tmp_path / "summary_tcd.md").exists()


def test_height_conversion_and_unit_check():
    from fitrec.vo2.exp013 import check_units, height_cm

    assert height_cm(pd.Series([1.76, 1.6])).tolist() == pytest.approx([176.0, 160.0])
    assert height_cm(pd.Series([176.0, 160.0])).tolist() == [176.0, 160.0]
    model = {"impute_median": {"age": 29.0, "height": 176.0, "sex_female": 0.0, "protocol_ramp": 1.0}}
    good = pd.DataFrame({"age": [30.0, 31.0], "height": [175.0, 180.0], "sex_female": [0.0, 1.0], "protocol_ramp": [0.0, 0.0]})
    assert check_units(good, model)["ok"].all()
    with pytest.raises(SystemExit, match="height"):
        check_units(good.assign(height=[1.75, 1.8]), model)


def test_corrected_rerun_gate(tmp_path, monkeypatch):
    from fitrec.vo2.exp013 import corrected_gate

    monkeypatch.setattr(exp013, "committed", lambda paths: True)
    for name in ("SEALED_MALAGA", "SEALED_TCD", "SEALED_TCD_CORRECTED"):
        monkeypatch.setattr(exp013, name, tmp_path / f"{name}.json")
    with pytest.raises(SystemExit, match="follows"):
        corrected_gate("tcd", True)
    (tmp_path / "SEALED_MALAGA.json").write_text("{}")
    (tmp_path / "SEALED_TCD.json").write_text("{}")
    corrected_gate("tcd", True)
    with pytest.raises(SystemExit):
        corrected_gate("malaga", True)
    (tmp_path / "SEALED_TCD_CORRECTED.json").write_text("{}")
    with pytest.raises(SystemExit, match="already"):
        corrected_gate("tcd", True)
