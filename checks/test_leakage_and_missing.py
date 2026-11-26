"""Anti-leakage, missing-hour and frozen-transformation checks (spec §7.1–7.3).

Owner: Member A (leakage + missing hours), Member C (frozen artifacts).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data
import features
import models

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def hours_frame(timestamps, cnts):
    """Minimal load_hourly-shaped frame: timestamp index + the columns build_raw_features reads."""
    idx = pd.DatetimeIndex(timestamps, name="timestamp")
    n = len(idx)
    return pd.DataFrame({"cnt": cnts, "temp": np.linspace(0.1, 0.9, n), "hum": 0.5, "windspeed": 0.2,
                         "holiday": 0, "workingday": 1}, index=idx)


# ---- prediction boundary (task 6.1, spec §7.1) -------------------------------------------------
#
# A forecast for hour t may read calendar facts of t and observations from hours that ENDED before t.
# The checks run the real chain build_raw_features -> Preprocessor -> model. Preprocessing and models
# are fitted on hours before the boundary, as in the pipeline, so only the lookup itself is under test.
# The models are models.RidgeModel and models.PoissonModel (3.2, 3.3): the forecast at t is the one the
# pipeline would produce, so an identical input row must give an identical forecast.

FIT_END = pd.Timestamp("2011-01-15 23:00")           # preprocessing + models fitted up to here
BOUNDARY_TARGETS = [
    pd.Timestamp("2011-01-18 08:00"),                 # ordinary hour
    pd.Timestamp("2011-01-19 00:00"),                 # right after the gap below
    pd.Timestamp("2011-01-21 23:00"),                 # last hour of the data: no future rows at all
]
GAP = pd.date_range("2011-01-18 20:00", "2011-01-18 23:00", freq="h")
WEATHER = ("temp", "hum", "windspeed")


def synthetic_hourly():
    """Three weeks of hours with a daily cycle, weather, one 4-hour gap and a recorded zero."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2011-01-01", "2011-01-21 23:00", freq="h", name="timestamp")
    hourly = pd.DataFrame({
        "cnt": rng.poisson(40 + 150 * np.exp(-((idx.hour - 8) ** 2) / 4) + 120 * np.exp(-((idx.hour - 17) ** 2) / 6)),
        "temp": rng.uniform(0.1, 0.6, len(idx)), "hum": rng.uniform(0.3, 0.9, len(idx)),
        "windspeed": rng.uniform(0.0, 0.4, len(idx)),
        "holiday": 0, "workingday": (idx.dayofweek < 5).astype(int),
    }, index=idx)
    hourly.loc["2011-01-17 03:00", "cnt"] = 0
    return hourly.drop(GAP)


def forecast_chain(hourly, t):
    """(raw feature row at t, transformed X row at t, {model: forecast at t}) via the real feature code."""
    targets = hourly.index[hourly.index <= FIT_END].append(pd.DatetimeIndex([t]))
    raw = features.build_raw_features(hourly, targets)
    train = raw.index <= FIT_END
    prep = features.Preprocessor().fit(raw.loc[train])
    X, _ = prep.transform(raw)
    y = hourly.loc[raw.index[train], "cnt"].to_numpy(dtype=float)
    fitted = {"ridge": models.RidgeModel(alpha=1.0).fit(X[train], y),
              "poisson": models.PoissonModel(alpha=0.01).fit(X[train], y)}
    return raw.loc[t], X[-1], {name: float(m.predict(X[-1:]).point[0]) for name, m in fitted.items()}


def scramble_from(hourly, t, seed=0):
    """Change cnt + weather at t, change every column of all later hours, and delete some later hours."""
    rng = np.random.default_rng(seed)
    out = hourly.copy()
    at_or_after = out.index >= t
    after = out.index > t
    n = int(at_or_after.sum())
    out.loc[at_or_after, "cnt"] = rng.integers(500, 5000, n)
    for c in WEATHER:
        out.loc[at_or_after, c] = rng.uniform(0, 1, n)
    out.loc[after, "holiday"] = 1 - out.loc[after, "holiday"]
    out.loc[after, "workingday"] = 1 - out.loc[after, "workingday"]
    later = out.index[after]
    return out.drop(later[::3])                       # some future hours vanish too


def assert_rows_equal(a, b):
    pd.testing.assert_series_equal(a, b, check_names=False)


@pytest.mark.parametrize("t", BOUNDARY_TARGETS, ids=lambda t: t.strftime("%m-%d_%H"))
def test_changing_target_hour_and_future_rows_does_not_change_inputs_or_forecast(t):
    """Mutate cnt + weather at t and all rows > t -> features and forecast at t identical."""
    hourly = synthetic_hourly()
    raw0, x0, f0 = forecast_chain(hourly, t)
    if t - pd.Timedelta(hours=1) in GAP:              # right after the gap: t-1h is absent, not the row before
        assert raw0["previous_hour_count__missing"] and np.isnan(raw0["previous_hour_count"])
        assert raw0["previous_hour_count__source"] == (t - pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
    raw1, x1, f1 = forecast_chain(scramble_from(hourly, t), t)
    assert_rows_equal(raw0, raw1)
    np.testing.assert_array_equal(x0, x1)
    assert f0 == f1
    # cutting the data off right after t (as at replay time) gives the same answer as well
    raw2, x2, f2 = forecast_chain(hourly.loc[hourly.index <= t], t)
    assert_rows_equal(raw0, raw2)
    np.testing.assert_array_equal(x0, x2)
    assert f0 == f2


def test_every_hour_reads_only_earlier_hours():
    """For every target hour: features built from all data equal features built from hours <= t only."""
    hourly = synthetic_hourly()
    full = features.build_raw_features(hourly, hourly.index)
    for t in hourly.index[::7]:
        past_only = features.build_raw_features(hourly.loc[hourly.index <= t], pd.DatetimeIndex([t]))
        assert_rows_equal(full.loc[t], past_only.loc[t])


# hour moved -> history inputs that must change (all others must not)
EARLIER_HOUR_EFFECTS = {
    ("cnt", 24): {"previous_day_count", "previous_24_hour_mean"},
    ("cnt", 1): {"previous_hour_count", "previous_24_hour_mean"},
    ("cnt", 168): {"previous_week_count"},
    ("cnt", 5): {"previous_24_hour_mean"},
    ("temp", 1): {"previous_hour_temp"},
    ("hum", 1): {"previous_hour_hum"},
    ("windspeed", 1): {"previous_hour_windspeed"},
}


@pytest.mark.parametrize(("column", "lag"), list(EARLIER_HOUR_EFFECTS), ids=lambda v: str(v))
def test_changing_earlier_hour_updates_matching_history_feature(column, lag):
    """Mutate cnt at t-24h -> previous_day_count changes (and the same for every other source hour)."""
    hourly = synthetic_hourly()
    t = BOUNDARY_TARGETS[0]
    source = t - pd.Timedelta(hours=lag)
    changed = hourly.copy()
    changed.loc[source, column] = changed.loc[source, column] + (300 if column == "cnt" else 0.25)

    raw0, x0, f0 = forecast_chain(hourly, t)
    raw1, x1, f1 = forecast_chain(changed, t)
    moved = {n for n in features.HISTORY_FEATURES if raw0[n] != raw1[n]}
    assert moved == EARLIER_HOUR_EFFECTS[(column, lag)]
    for n in features.HISTORY_FEATURES:
        assert raw0[f"{n}__source"] == raw1[f"{n}__source"]
        assert not raw1[f"{n}__missing"]
    calendar = list(features.CALENDAR_CATEGORICAL + features.CALENDAR_BINARY)
    assert_rows_equal(raw0[calendar], raw1[calendar])
    assert not np.array_equal(x0, x1)
    assert f0 != f1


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


# ---- frozen choices (task 6.2, PDF p.23 §2), on the real data with the real modules ------------------

FROZEN_FILES = ("validation_results.csv", "lasso_path.csv", "count_distribution.csv",
                "models/preprocessing.json", "models/baseline_table.csv", "models/coefficients.csv",
                "models/bayesian_posterior_mean.csv", "models/bayesian_posterior_cov.csv")


def _real_run(csv_path, out_dir):
    import train_evaluate as te

    config = {**CONFIG, "data_path": str(csv_path), "output_dir": str(out_dir)}
    frozen = te.run_pipeline(config, out_dir)
    return frozen


@pytest.fixture(scope="module")
def tampered_runs(tmp_path_factory):
    """The real pipeline twice: on hour.csv, and on a copy whose TEST rows (cnt and weather) are changed."""
    path = ROOT / CONFIG["data_path"]
    if not path.is_file():
        pytest.skip("hour.csv not downloaded (run scripts/download_data.py)")
    base = tmp_path_factory.mktemp("frozen")
    raw = pd.read_csv(path)
    when = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    test = (when >= pd.Timestamp(CONFIG["periods"]["test"]["start"])).to_numpy()
    tampered = raw.copy()
    rng = np.random.default_rng(0)
    tampered.loc[test, "cnt"] = rng.integers(0, 2000, int(test.sum()))
    tampered.loc[test, "casual"] = 0
    tampered.loc[test, "registered"] = tampered.loc[test, "cnt"]
    for col in ("temp", "hum", "windspeed"):
        tampered.loc[test, col] = rng.uniform(0, 1, int(test.sum())).round(4)
    tampered.to_csv(base / "hour_tampered.csv", index=False)
    return {"original": (_real_run(path, base / "original"), base / "original"),
            "tampered": (_real_run(base / "hour_tampered.csv", base / "tampered"), base / "tampered")}


def test_test_period_changes_do_not_alter_frozen_parameters(tampered_runs):
    """Mutate test rows -> medians, encoder, scaler, weights, default model unchanged."""
    (f0, d0), (f1, d1) = tampered_runs["original"], tampered_runs["tampered"]
    for name in FROZEN_FILES:                                   # byte for byte
        assert (d0 / name).read_bytes() == (d1 / name).read_bytes(), name
    for key in ("selected", "selected_validation_mae", "default_model", "history_experiment",
                "bayesian_sigma2_estimate"):
        assert f0[key] == f1[key], key
    # the tampering did reach the test replay: test outcomes and history inputs changed
    p0, p1 = (pd.read_csv(d / "predictions.csv") for d in (d0, d1))
    t0, t1 = p0[p0["period"] == "test"], p1[p1["period"] == "test"]
    assert not np.array_equal(t0["actual"], t1["actual"]) and not np.array_equal(t0["raw_mean"], t1["raw_mean"])
    v0, v1 = p0[p0["period"] == "validation"], p1[p1["period"] == "validation"]
    pd.testing.assert_frame_equal(v0, v1, check_exact=True)    # validation forecasts untouched


def test_reloaded_models_reproduce_saved_predictions():
    """Load artifacts/models -> predictions match predictions.csv within tolerance."""
    import train_evaluate as te

    path, art = ROOT / CONFIG["data_path"], ROOT / CONFIG["output_dir"]
    if not path.is_file() or not (art / "models" / "manifest.json").is_file():
        pytest.skip("needs hour.csv and the committed artifacts/")
    frozen = json.loads((art / "config.json").read_text(encoding="utf-8"))
    prep, loaded, manifest = te.load_frozen_models(art / "models", features.Preprocessor.load)
    hourly = data.load_hourly(path)
    raw = features.build_raw_features(hourly, hourly.index)
    X, names = prep.transform(raw)
    assert names == manifest["feature_names"]
    saved = pd.read_csv(art / "predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")
    tol = float(frozen["prediction_tolerance"])
    position = pd.Series(np.arange(len(raw)), index=raw.index)
    for model in te.MODEL_ORDER:
        rows = saved[saved["model"] == model]
        idx = position.loc[pd.DatetimeIndex(rows["timestamp"])].to_numpy()
        fc = loaded[model].predict(X[idx], calendar=raw.iloc[idx][["hour", "workingday"]])
        for field in ("raw_mean", "point", *te.FORECAST_FIELDS):
            value = getattr(fc, field)
            if value is None:
                assert rows[field].isna().all(), (model, field)
            else:
                np.testing.assert_allclose(value, rows[field], rtol=0, atol=tol, err_msg=f"{model}.{field}")
