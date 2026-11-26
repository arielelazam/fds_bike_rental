"""Forecast one hour from the saved models (tasks 5.3.4, 5.3.5, 5.6; PDF pp.2, 7, 15, 23 §4).

What these checks establish, on the real data and the committed artifacts/:
  * the app's runtime path (inputs built from completed hours + the loaded model) reproduces every field of
    predictions.csv for EVERY test hour and EVERY model, within prediction_tolerance (5.6);
  * the data handed to the input builder holds only hours t-168h .. t-1h and the target's calendar fields;
    changing the target's count/weather or any later hour leaves the forecast bit-identical;
  * the Inputs used table shows the PDF p.15 values and sources, the training-median replacement for a
    missing input, and marks what the baseline does not use;
  * on screen: the forecast, the Inputs used table and the agreement with predictions.csv.

Owner: Ariel (C)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
import data
import features
import train_evaluate as te

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
ART = ROOT / CONFIG["output_dir"]
EXAMPLE = pd.Timestamp("2012-08-01 08:00")
pytestmark = pytest.mark.skipif(
    not (ROOT / CONFIG["data_path"]).is_file() or not (ART / "models" / "manifest.json").is_file(),
    reason="needs hour.csv and the committed artifacts/")


@pytest.fixture(scope="module")
def frozen():
    prep, fitted, manifest = te.load_frozen_models(ART / "models", features.Preprocessor.load)
    return {"prep": prep, "fitted": fitted, "config": json.loads((ART / "config.json").read_text(encoding="utf-8"))}


@pytest.fixture(scope="module")
def hourly():
    return data.load_hourly(ROOT / CONFIG["data_path"])


@pytest.fixture(scope="module")
def saved():
    return pd.read_csv(ART / "predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")


def test_runtime_forecast_equals_predictions_csv_for_every_test_hour_and_model(frozen, hourly, saved):
    """Task 5.6. One input build per hour, shared by the five models (as on screen, one model at a time)."""
    tol = float(frozen["config"]["prediction_tolerance"])
    test = saved[saved["period"] == "test"].set_index(["timestamp", "model"]).sort_index()
    hours = test.index.get_level_values("timestamp").unique()
    assert len(hours) == 3632
    worst = 0.0
    fields = ("raw_mean", "point", *te.FORECAST_FIELDS)
    for t in hours:
        raw = app.runtime_raw_inputs(hourly, t)
        X, _ = frozen["prep"].transform(raw)
        for model in te.MODEL_ORDER:
            fc = frozen["fitted"][model].predict(X, calendar=raw[["hour", "workingday"]])
            row = test.loc[(t, model)]
            for f in fields:
                value = getattr(fc, f)
                if value is None:
                    assert pd.isna(row[f]), (t, model, f)
                else:
                    gap = abs(float(np.asarray(value)[0]) - float(row[f]))
                    worst = max(worst, gap)
                    assert gap <= tol, (t, model, f, gap)
    assert worst <= tol


def test_input_builder_sees_only_completed_hours_and_the_target_calendar(hourly):
    known = app.known_at_issue_time(hourly, EXAMPLE)
    before = known.index[known.index < EXAMPLE]
    assert before.min() >= EXAMPLE - pd.Timedelta(hours=168) and before.max() == EXAMPLE - pd.Timedelta(hours=1)
    assert (known.index <= EXAMPLE).all()
    target = known.loc[EXAMPLE]
    assert target[["holiday", "workingday"]].notna().all()
    assert target.drop(["holiday", "workingday"]).isna().all()            # no count, no weather of t
    with pytest.raises(KeyError):
        app.known_at_issue_time(hourly, pd.Timestamp("2012-10-30 00:00"))  # a missing hour is not forecast


@pytest.mark.parametrize("model", te.MODEL_ORDER)
def test_changing_the_target_hour_or_later_hours_does_not_change_the_runtime_forecast(frozen, hourly, model):
    fc0, raw0 = app.runtime_forecast(frozen["prep"], frozen["fitted"], hourly, model, EXAMPLE)
    tampered = hourly.copy()
    later = tampered.index >= EXAMPLE
    tampered.loc[later, "cnt"] = 99_999
    for col in ("temp", "hum", "windspeed"):
        tampered.loc[later, col] = 0.987
    fc1, raw1 = app.runtime_forecast(frozen["prep"], frozen["fitted"], tampered, model, EXAMPLE)
    pd.testing.assert_frame_equal(raw0, raw1)
    assert fc0 == fc1
    earlier = hourly.copy()
    earlier.loc[EXAMPLE - pd.Timedelta(hours=1), "cnt"] += 300           # an eligible earlier count moves it
    fc2, _ = app.runtime_forecast(frozen["prep"], frozen["fitted"], earlier, model, EXAMPLE)
    assert (fc2.raw_mean == fc0.raw_mean) == (model == "baseline")


def test_inputs_used_table_shows_the_pdf_example(frozen, hourly):
    raw = app.runtime_raw_inputs(hourly, EXAMPLE)
    table = app.inputs_used_table(raw, frozen["prep"], "ridge").set_index("Name")
    expected = {"previous_hour_count": ("487", "2012-08-01 07:00"), "previous_day_count": ("760", "2012-07-31 08:00"),
                "previous_week_count": ("788", "2012-07-25 08:00"),
                "previous_24_hour_mean": ("300.4167", "2012-07-31 08:00 to 2012-08-01 07:00"),
                "previous_hour_temp": ("0.64", "2012-08-01 07:00"), "previous_hour_hum": ("0.83", "2012-08-01 07:00"),
                "previous_hour_windspeed": ("0.1343", "2012-08-01 07:00")}
    for name, (value, source) in expected.items():
        assert (table.at[name, "Value"], table.at[name, "Source"], table.at[name, "Missing"]) == (value, source, "No")
    assert table.at["weekday", "Value"] == "3 (Wednesday)" and table.at["hour", "Value"] == "08"
    assert table.at["month", "Value"] == "8" and table.at["holiday", "Value"] == "0"
    assert table.at["workingday", "Value"] == "1"
    assert (table["Use"] == "Used").all()


def test_missing_input_shows_flag_and_training_median(frozen, hourly):
    """The first recorded hour after the 2012-10-29/30 gap: its previous hour has no row."""
    t = hourly.index[hourly.index > pd.Timestamp("2012-10-30 12:00")][0]
    assert t - pd.Timedelta(hours=1) not in hourly.index
    raw = app.runtime_raw_inputs(hourly, t)
    row = app.inputs_used_table(raw, frozen["prep"], "ridge").set_index("Name").loc["previous_hour_count"]
    median = frozen["prep"].medians_["previous_hour_count"]
    assert row["Missing"] == "Yes" and row["Value"] == ""
    assert float(row["Training-median replacement"]) == pytest.approx(median)
    assert float(row["Value given to the model (before scaling)"]) == pytest.approx(median)
    assert row["Source"] == f"{t - pd.Timedelta(hours=1):%Y-%m-%d %H:%M}"


def test_baseline_marks_inputs_it_does_not_use(frozen, hourly):
    raw = app.runtime_raw_inputs(hourly, EXAMPLE)
    table = app.inputs_used_table(raw, frozen["prep"], "baseline").set_index("Name")
    assert set(table.index[table["Use"] == "Used (lookup key)"]) == {"hour", "workingday"}
    unused = table[table["Use"] == "Unused by this model"]
    assert len(unused) == len(table) - 2 and (unused["Value given to the model (before scaling)"] == "").all()


def test_screen_forecasts_with_the_saved_model_and_agrees_with_predictions_csv(monkeypatch, saved):
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(ART))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Forecast one hour").run()
    at.selectbox(key="fc_model").set_value("ridge").run()
    at.button(key="fc_go").click().run()
    assert not at.exception, at.exception
    shown = {m.label: m.value for m in at.metric}
    point = saved[(saved["model"] == "ridge") & (saved["timestamp"] == EXAMPLE)]["point"].iloc[0]
    assert shown["Point forecast (rentals in this hour)"] == f"{point:.2f}"
    assert "Recorded count" not in shown                                   # not before Reveal
    inputs = next(d.value for d in at.dataframe if "Training-median replacement" in d.value.columns)
    assert inputs.set_index("Name").at["previous_hour_count", "Value"] == "487"
    assert any("Agrees with the saved forecast" in c.value for c in at.caption)
    assert any("models/ridge.joblib" in m.value for m in at.markdown)
    at.button(key="fc_reveal").click().run()
    assert {m.label: m.value for m in at.metric}["Recorded count"] == "681"
