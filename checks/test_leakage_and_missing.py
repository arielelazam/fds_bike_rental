"""Anti-leakage, missing-hour and frozen-transformation checks (spec §7.1–7.3).

Owner: Member A (leakage + missing hours), Member C (frozen artifacts).
Remove the skip marker from each test as it is implemented.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data
import features

TODO = pytest.mark.skip(reason="TODO — see PROJECT_PLAN.md, milestone M6")
ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def hours_frame(timestamps, cnts):
    """Minimal load_hourly-shaped frame: timestamp index + the columns build_raw_features reads."""
    idx = pd.DatetimeIndex(timestamps, name="timestamp")
    n = len(idx)
    return pd.DataFrame({"cnt": cnts, "temp": np.linspace(0.1, 0.9, n), "hum": 0.5, "windspeed": 0.2,
                         "holiday": 0, "workingday": 1}, index=idx)


@TODO
def test_changing_target_hour_and_future_rows_does_not_change_inputs_or_forecast():
    """Mutate cnt + weather at t and all rows > t -> features and forecast at t identical."""


@TODO
def test_changing_earlier_hour_updates_matching_history_feature():
    """Mutate cnt at t-24h -> previous_day_count changes."""


def test_missing_previous_hour_is_flagged_not_shifted():
    """2011-01-02: 04:00 exists (cnt=3), 05:00 missing, 06:00 exists.
    For t=06:00, previous_hour_count is missing (flag True), NOT 3."""
    hourly = hours_frame(["2011-01-02 04:00", "2011-01-02 06:00"], [3, 2])
    t = pd.Timestamp("2011-01-02 06:00")
    row = features.build_raw_features(hourly, pd.DatetimeIndex([t])).loc[t]
    assert np.isnan(row["previous_hour_count"])
    assert row["previous_hour_count__missing"]
    assert row["previous_hour_count__source"] == "2011-01-02 05:00"
    for name in ("previous_hour_temp", "previous_hour_hum", "previous_hour_windspeed"):
        assert row[f"{name}__missing"] and np.isnan(row[name])


def test_recorded_zero_is_kept_with_flag_false():
    """A real cnt=0 at t-1h -> previous_hour_count == 0 and missing flag False."""
    hourly = hours_frame(["2011-01-02 04:00", "2011-01-02 05:00"], [0, 7])
    t = pd.Timestamp("2011-01-02 05:00")
    row = features.build_raw_features(hourly, pd.DatetimeIndex([t])).loc[t]
    assert row["previous_hour_count"] == 0
    assert not row["previous_hour_count__missing"]


def test_24h_mean_complete_and_incomplete_window():
    """Counts 1..24 -> mean 12.5; delete one timestamp -> mean flagged missing."""
    window = pd.date_range("2011-01-03 00:00", periods=24, freq="h")
    t = window[-1] + pd.Timedelta(hours=1)
    # t itself has a huge count: it must never enter its own window
    hourly = hours_frame(window.append(pd.DatetimeIndex([t])), list(range(1, 25)) + [10_000])
    row = features.build_raw_features(hourly, pd.DatetimeIndex([t])).loc[t]
    assert row["previous_24_hour_mean"] == pytest.approx(12.5)
    assert not row["previous_24_hour_mean__missing"]
    assert row["previous_24_hour_mean__source"] == "2011-01-03 00:00..2011-01-03 23:00"

    gappy = hourly.drop(window[10])
    row = features.build_raw_features(gappy, pd.DatetimeIndex([t])).loc[t]
    assert np.isnan(row["previous_24_hour_mean"]) and row["previous_24_hour_mean__missing"]


def test_lags_use_exact_timestamps_not_rows():
    """Day and week lags read t-24h and t-168h, even when rows in between are missing."""
    idx = pd.date_range("2011-01-01", periods=24 * 9, freq="h")
    hourly = hours_frame(idx, np.arange(len(idx)))
    hourly = hourly.drop(idx[100:130])                       # a gap of 30 rows inside the week
    t = idx[-1]
    row = features.build_raw_features(hourly, pd.DatetimeIndex([t])).loc[t]
    assert row["previous_day_count"] == len(idx) - 1 - 24
    assert row["previous_week_count"] == len(idx) - 1 - 168
    assert row["previous_day_count__source"] == (t - pd.Timedelta(hours=24)).strftime("%Y-%m-%d %H:%M")


def test_weekday_follows_sunday_zero_and_matches_source_column():
    hourly = data.clean_hourly(pd.DataFrame({
        "dteday": ["2011-01-02", "2011-01-03", "2011-01-08"], "hr": 0, "weekday": [0, 1, 6],
        "holiday": 0, "workingday": [0, 1, 0], "temp": 0.2, "hum": 0.5, "windspeed": 0.1, "cnt": 5}))
    raw = features.build_raw_features(hourly, hourly.index)
    assert raw["weekday"].tolist() == hourly["weekday"].tolist() == [0, 1, 6]


def test_pdf_worked_example_2012_08_01_0800():
    """PDF p.15: the inputs of 2012-08-01 08:00 from the real file."""
    path = ROOT / CONFIG["data_path"]
    if not path.is_file():
        pytest.skip("hour.csv not downloaded (run scripts/download_data.py)")
    hourly = data.load_hourly(path)
    t = pd.Timestamp("2012-08-01 08:00")
    row = features.build_raw_features(hourly, pd.DatetimeIndex([t])).loc[t]
    expected = {
        "previous_hour_count": (487, "2012-08-01 07:00"),
        "previous_day_count": (760, "2012-07-31 08:00"),
        "previous_week_count": (788, "2012-07-25 08:00"),
        "previous_24_hour_mean": (300.4167, "2012-07-31 08:00..2012-08-01 07:00"),
        "previous_hour_temp": (0.64, "2012-08-01 07:00"),
        "previous_hour_hum": (0.83, "2012-08-01 07:00"),
        "previous_hour_windspeed": (0.1343, "2012-08-01 07:00"),
    }
    for name, (value, source) in expected.items():
        assert row[name] == pytest.approx(value, abs=5e-5), name
        assert row[f"{name}__source"] == source, name
        assert not row[f"{name}__missing"], name
    assert row["weekday"] == 3 and row["hour"] == 8 and row["month"] == 8
    assert (features.build_raw_features(hourly, hourly.index)["weekday"].to_numpy()
            == hourly["weekday"].to_numpy()).all()


@TODO
def test_test_period_changes_do_not_alter_frozen_parameters():
    """Mutate test rows -> medians, encoder, scaler, weights, default model unchanged."""


@TODO
def test_reloaded_models_reproduce_saved_predictions():
    """Load artifacts/models -> predictions match predictions.csv within tolerance."""
