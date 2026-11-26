"""Inspect model behaviour screen (task 5.5; PDF pp.17 §3, 18 §2, 19 §2, 21 §1-2).

What these checks establish, on the committed real artifacts (and on the dummy files where noted):
  * Interval coverage: every overall and grouped number is the saved value in metrics_coverage.csv, for both
    interval models and both levels; an empty group is marked unavailable, not shown as 0;
  * Regularisation: the penalty table is the lasso_path rows of validation_results.csv, the selected penalty is
    the frozen choice, the intercept is kept out of the coefficient table, and the zero pattern of the
    comparison table is exactly the saved `nonzero` column (so the counts agree with n_nonzero_coef);
  * History experiment: two rows, the selected penalty of each input set, the saved difference;
  * Largest errors: the default model chosen on validation, the ten largest absolute test errors with a
    deterministic tie rule, and a detail table that equals inputs.csv for each of the ten hours;
  * Residuals by hour: the 24 saved rows, with empty hours marked unavailable;
  * the screen renders without an exception or warning, and a missing file gives a message, not a crash.

Owner: Doron (B), with Ariel (C) as owner of app.py.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402

APP = str(ROOT / "app.py")
REAL = ROOT / "artifacts"


def read(directory: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(directory / name, float_precision="round_trip")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def frozen_config(directory: Path) -> dict:
    return json.loads((directory / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dummy_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("artifacts") / "dummy"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py"), "--out", str(out)],
                   check=True, capture_output=True)
    return out


def open_inspect(monkeypatch, directory: Path) -> AppTest:
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(directory))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Inspect model behaviour").run()
    assert not at.exception, at.exception
    return at


def shown_table(at: AppTest, first: str, second: str) -> pd.DataFrame:
    for df in at.dataframe:
        if list(df.value.columns)[:2] == [first, second]:
            return df.value
    raise AssertionError(f"no table starting with {first!r}, {second!r}")


@pytest.fixture(scope="module")
def real_screen() -> AppTest:
    mp = pytest.MonkeyPatch()
    try:
        yield open_inspect(mp, REAL)
    finally:
        mp.undo()


# ------------------------------------------------------------------ the screen as a whole


def test_five_panels_render_on_real_artifacts(real_screen):
    assert [t.label for t in real_screen.tabs] == list(app.INSPECT_TABS)
    assert not real_screen.warning, [w.value for w in real_screen.warning]


def test_screen_renders_on_dummy_artifacts(monkeypatch, dummy_dir):
    at = open_inspect(monkeypatch, dummy_dir)
    assert [t.label for t in at.tabs] == list(app.INSPECT_TABS)


def test_missing_files_give_messages_not_a_crash(monkeypatch, dummy_dir, tmp_path):
    partial = tmp_path / "partial"
    shutil.copytree(dummy_dir, partial)
    for name in ("lasso_path.csv", "inputs.csv", "metrics_coverage.csv", "metrics_residuals_by_hour.csv"):
        (partial / name).unlink(missing_ok=True)
    at = open_inspect(monkeypatch, partial)
    text = " ".join(w.value for w in at.warning)
    for name in ("lasso_path.csv", "inputs.csv", "metrics_coverage.csv", "metrics_residuals_by_hour.csv"):
        assert name in text


# ------------------------------------------------------------------ interval coverage (PDF p.17)


@pytest.mark.parametrize("model", ["poisson", "bayesian"])
@pytest.mark.parametrize("level", [0.8, 0.95])
@pytest.mark.parametrize("group_type", ["hour", "workingday"])
def test_coverage_tables_equal_saved_values(model, level, group_type):
    cov = read(REAL, "metrics_coverage.csv")
    shown = app.coverage_table(cov, model, level, group_type)
    saved = cov[(cov["model"] == model) & np.isclose(cov["level"], level) & (cov["group_type"] == group_type)]
    saved = saved.assign(g=pd.to_numeric(saved["group"])).sort_values("g")
    assert len(shown) == (24 if group_type == "hour" else 2)
    np.testing.assert_array_equal(shown["Hours (n)"], saved["n"].to_numpy())
    np.testing.assert_array_equal(shown["Observed coverage (%)"], saved["coverage"].to_numpy() * 100)
    np.testing.assert_array_equal(shown["Nominal (%)"], saved["nominal"].to_numpy() * 100)
    np.testing.assert_array_equal(shown["Mean width (rentals)"], saved["mean_width"].to_numpy())


def test_coverage_overall_metrics_on_screen(real_screen):
    cov = read(REAL, "metrics_coverage.csv")
    o = cov[(cov["model"] == "poisson") & np.isclose(cov["level"], 0.8) & (cov["group_type"] == "all")].iloc[0]
    shown = {m.label: m.value for m in real_screen.metric}
    assert shown["Observed coverage"] == f"{o['coverage'] * 100:.1f}%"
    assert shown["Mean interval width"] == f"{o['mean_width']:.2f} rentals"
    assert shown["Test hours"] == f"{int(o['n']):,}"
    assert shown["Nominal level"] == "80%"


def test_coverage_selectors_offer_only_interval_models_and_two_levels(real_screen):
    model, level = real_screen.selectbox(key="cov_model"), real_screen.selectbox(key="cov_level")
    assert list(model.options) == ["Poisson count forecast", "Bayesian linear regression"]
    assert list(level.options) == ["80%", "95%"]


def test_switching_model_and_level_shows_their_saved_rows(monkeypatch):
    real_screen = open_inspect(monkeypatch, REAL)
    real_screen.selectbox(key="cov_model").set_value("bayesian")
    real_screen.selectbox(key="cov_level").set_value(0.95).run()
    cov = read(REAL, "metrics_coverage.csv")
    o = cov[(cov["model"] == "bayesian") & np.isclose(cov["level"], 0.95) & (cov["group_type"] == "all")].iloc[0]
    assert {m.label: m.value for m in real_screen.metric}["Observed coverage"] == f"{o['coverage'] * 100:.1f}%"
    shown = shown_table(real_screen, "Hour of day", "Hours (n)")
    np.testing.assert_array_equal(shown["Observed coverage (%)"],
                                  app.coverage_table(cov, "bayesian", 0.95, "hour")["Observed coverage (%)"])


def test_empty_coverage_group_is_marked_unavailable():
    cov = read(REAL, "metrics_coverage.csv")
    hit = (cov["model"] == "poisson") & np.isclose(cov["level"], 0.8) & (cov["group_type"] == "hour") & (cov["group"] == "3")
    cov.loc[hit, ["n", "coverage", "mean_width"]] = [0, np.nan, np.nan]
    row = app.coverage_table(cov, "poisson", 0.8, "hour").iloc[3]
    assert row["Hours (n)"] == 0 and np.isnan(row["Observed coverage (%)"])
    assert row["Status"] == app.UNAVAILABLE


# ------------------------------------------------------------------ regularisation (PDF p.18)


def test_penalty_table_equals_lasso_path_rows():
    v = read(REAL, "validation_results.csv")
    rows = v[v["experiment"] == "lasso_path"].assign(a=lambda d: d["params"].map(lambda p: json.loads(p)["alpha"]))
    rows = rows.sort_values("a")
    shown = app.lasso_penalty_table(v)
    assert len(shown) >= 5                                        # PDF p.18: at least five penalties
    np.testing.assert_array_equal(shown["Penalty α"], rows["a"].to_numpy(dtype=float))
    np.testing.assert_array_equal(shown["Validation MAE"], rows["val_mae"].to_numpy())
    np.testing.assert_array_equal(shown["Non-zero coefficients"], rows["n_nonzero_coef"].to_numpy(dtype=int))
    selected = shown.loc[shown["Selected"] != "", "Penalty α"]
    assert selected.tolist() == [frozen_config(REAL)["selected"]["lasso"]["alpha"]]


def test_coefficient_table_keeps_the_intercept_separate():
    path = read(REAL, "lasso_path.csv")
    for alpha in sorted(path["alpha"].unique()):
        intercept, coefs = app.lasso_coefficients(path, alpha)
        rows = path[np.isclose(path["alpha"], alpha)]
        assert intercept == rows.loc[rows["term"] == "intercept", "coefficient"].item()
        assert "(intercept)" not in set(coefs["Feature"])
        np.testing.assert_array_equal(coefs["Coefficient"], rows.loc[rows["term"] == "coefficient", "coefficient"])


def test_comparison_zero_pattern_matches_saved_counts():
    path, v = read(REAL, "lasso_path.csv"), read(REAL, "validation_results.csv")
    values, zero = app.lasso_comparison(path)
    counts = v[v["experiment"] == "lasso_path"].set_index(
        v.loc[v["experiment"] == "lasso_path", "params"].map(lambda p: f"α={json.loads(p)['alpha']:g}"))["n_nonzero_coef"]
    for column in values.columns:
        assert int((~zero[column]).sum()) == int(counts[column])
    tol = frozen_config(REAL)["lasso_experiment"]["zero_tolerance"]
    assert ((values.abs() <= tol) == zero).all().all()           # one tolerance, applied consistently
    shown = app.comparison_display(values, zero)
    assert (shown[values.columns].to_numpy()[zero.to_numpy()] == "0").all()


def test_regularisation_panel_defaults_to_the_selected_penalty(real_screen):
    alpha = frozen_config(REAL)["selected"]["lasso"]["alpha"]
    assert real_screen.selectbox(key="lasso_alpha").value == alpha


# ------------------------------------------------------------------ history experiment (PDF p.19)


def test_history_table_has_both_selected_input_sets():
    v, config = read(REAL, "validation_results.csv"), frozen_config(REAL)
    shown = app.history_table(v).set_index("Input set")
    summary = config["history_experiment"]
    assert list(shown.index) == ["Calendar only", "Full required input set"]
    assert shown.loc["Calendar only", "Validation MAE"] == summary["calendar_only"]["val_mae"]
    assert shown.loc["Full required input set", "Validation MAE"] == summary["full"]["val_mae"]
    for key, label in (("calendar_only", "Calendar only"), ("full", "Full required input set")):
        assert shown.loc[label, "Selected Ridge penalty"] == app.format_params(json.dumps(summary[key]["params"]))
        assert (v[(v["experiment"] == "history") & (v["input_set"] == key)].shape[0]) >= 3   # PDF p.19: ≥ 3 penalties
    assert shown["Validation hours"].nunique() == 1                 # the same validation hours for both


def test_history_difference_is_the_saved_value(real_screen):
    diff = frozen_config(REAL)["history_experiment"]["mae_calendar_only_minus_full"]
    assert {m.label: m.value for m in real_screen.metric}["Calendar-only MAE − full-input MAE"] == f"{diff:+.4f} rentals/hour"


# ------------------------------------------------------------------ largest errors (PDF p.21 §1)


def test_largest_errors_use_the_validation_default_and_saved_errors():
    pred, config = read(REAL, "predictions.csv"), frozen_config(REAL)
    model = config["default_model"]
    top = app.largest_errors(pred, model)
    test = pred[(pred["period"] == "test") & (pred["model"] == model)]
    assert len(top) == 10
    assert set(top["Model"]) == {app.MODEL_LABELS[model]}
    np.testing.assert_array_equal(top["Absolute error"], np.sort(test["abs_error"].to_numpy())[::-1][:10])
    saved = test.set_index(test["timestamp"].dt.strftime("%Y-%m-%d %H:%M")).loc[top["Timestamp"]]
    np.testing.assert_array_equal(top["Signed residual (actual − forecast)"], saved["signed_error"])
    np.testing.assert_array_equal(top["Point forecast"], saved["point"])
    np.testing.assert_array_equal(top["Actual count"], saved["actual"])


def test_tied_absolute_errors_are_ordered_by_timestamp():
    t = pd.to_datetime(["2012-09-03 10:00", "2012-09-01 10:00", "2012-09-02 10:00"])
    pred = pd.DataFrame({"timestamp": t, "period": "test", "model": "ridge", "actual": [10.0, 30.0, 10.0],
                         "point": [20.0, 20.0, 15.0], "signed_error": [-10.0, 10.0, -5.0], "abs_error": [10.0, 10.0, 5.0]})
    assert list(app.largest_errors(pred, "ridge")["Timestamp"]) == ["2012-09-01 10:00", "2012-09-03 10:00",
                                                                   "2012-09-02 10:00"]


def test_clicked_row_selects_the_detail():
    assert app.picked_rank([], 10) == 0              # nothing clicked: the largest error
    assert app.picked_rank(None, 10) == 0
    assert app.picked_rank([4], 10) == 4
    assert app.picked_rank([12], 10) == 0            # stale selection from a longer table


def test_detail_of_every_listed_hour_equals_inputs_csv():
    pred, inputs, config = read(REAL, "predictions.csv"), read(REAL, "inputs.csv"), frozen_config(REAL)
    for stamp in app.largest_errors(pred, config["default_model"])["Timestamp"]:
        t = pd.Timestamp(stamp)
        detail = app.saved_input_rows(inputs, t, config["default_model"]).set_index("Name")
        row = inputs[inputs["timestamp"] == t].iloc[0]
        assert detail.loc["hour", "Value"] == f"{t.hour:02d}"
        for name in app.HISTORY_LABELS:
            assert detail.loc[name, "Source"] == str(row[f"{name}__source"]).replace("..", " to ")
            assert detail.loc[name, "Missing"] == ("Yes" if row[f"{name}__missing"] else "No")
            assert float(detail.loc[name, "Value given to the model (before scaling)"]) == pytest.approx(
                row[f"{name}__used"], abs=5e-5)


def test_detail_shows_missing_input_and_its_median():
    inputs = read(REAL, "inputs.csv")
    row = inputs[inputs["previous_hour_count__missing"].astype(bool)].iloc[0]
    detail = app.saved_input_rows(inputs, row["timestamp"], "ridge").set_index("Name").loc["previous_hour_count"]
    assert detail["Missing"] == "Yes" and detail["Value"] == ""
    assert float(detail["Training-median replacement"]) == pytest.approx(row["previous_hour_count__used"])


def test_largest_errors_panel_shows_the_selected_timestamp(real_screen):
    pred, config = read(REAL, "predictions.csv"), frozen_config(REAL)
    first = app.largest_errors(pred, config["default_model"]).iloc[0]
    headings = " ".join(m.value for m in real_screen.markdown)
    assert f"Selected hour: {first['Timestamp']}" in headings
    shown = shown_table(real_screen, "Rank", "Timestamp")
    assert shown["Timestamp"].tolist() == app.largest_errors(pred, config["default_model"])["Timestamp"].tolist()


# ------------------------------------------------------------------ residuals by hour (PDF p.21 §2)


def test_residual_table_equals_saved_rows():
    res, config = read(REAL, "metrics_residuals_by_hour.csv"), frozen_config(REAL)
    shown = app.residuals_table(res, config["default_model"])
    saved = res[res["model"] == config["default_model"]].sort_values("hour")
    assert len(shown) == 24
    np.testing.assert_array_equal(shown["Mean signed residual"], saved["mean_residual"].to_numpy())
    np.testing.assert_array_equal(shown["Hours (n)"], saved["n"].to_numpy())


def test_empty_residual_hour_is_marked_unavailable():
    res = read(REAL, "metrics_residuals_by_hour.csv")
    res = res[res["hour"] != 4]                                      # no test hour at 04:00
    row = app.residuals_table(res, "ridge").iloc[4]
    assert row["Hours (n)"] == 0 and np.isnan(row["Mean signed residual"]) and row["Status"] == app.UNAVAILABLE
