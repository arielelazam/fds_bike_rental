"""Checks for features.Preprocessor (tasks 2.4, 2.5): train-only fit, imputation, encoding, scaling, freezing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import features
from features import HISTORY_FEATURES, Preprocessor


def raw_rows(n=48, seed=0):
    """build_raw_features-shaped frame: calendar + 7 history values and flags."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2011-01-01", periods=n, freq="h", name="timestamp")
    raw = pd.DataFrame({"hour": idx.hour, "weekday": (idx.dayofweek + 1) % 7, "month": idx.month,
                        "holiday": 0, "workingday": (idx.dayofweek < 5).astype(int)}, index=idx)
    for name in HISTORY_FEATURES:
        raw[name] = rng.normal(100, 20, n)
        raw[f"{name}__missing"] = False
    return raw


def test_column_order_is_fixed_and_readable():
    X, names = Preprocessor().fit(raw_rows()).transform(raw_rows())
    assert names[:3] == ["hour=00", "hour=01", "hour=02"]
    assert names[24:27] == ["weekday=0", "weekday=6", "month=01"]   # 2011-01-01/02 = Sat, Sun
    assert names.index("holiday") < names.index("previous_hour_count") < names.index("previous_hour_count__missing")
    assert names[-7:] == [f"{n}__missing" for n in HISTORY_FEATURES]
    assert X.shape == (48, len(names))
    assert not np.isnan(X).any()


def test_medians_means_and_stds_come_from_training_rows_only():
    train, other = raw_rows(seed=1), raw_rows(seed=2)
    other[list(HISTORY_FEATURES)] = 1e6                       # wild values outside training
    p = Preprocessor().fit(train)
    before = (dict(p.medians_), dict(p.means_), dict(p.stds_))
    X_other, _ = p.transform(other)
    assert (p.medians_, p.means_, p.stds_) == before
    assert p.medians_["previous_day_count"] == pytest.approx(train["previous_day_count"].median())
    X_train, names = p.transform(train)
    cols = [names.index(n) for n in HISTORY_FEATURES]
    np.testing.assert_allclose(X_train[:, cols].mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(X_train[:, cols].std(axis=0), 1, atol=1e-12)


def test_missing_value_gets_training_median_and_flag():
    train = raw_rows()
    train.iloc[:5, train.columns.get_loc("previous_week_count")] = np.nan
    p = Preprocessor().fit(train)
    median = train["previous_week_count"].median()           # median of the observed values
    assert p.medians_["previous_week_count"] == pytest.approx(median)

    row = raw_rows(n=1)
    row["previous_week_count"] = np.nan
    row["previous_week_count__missing"] = True
    filled, flags = p.impute(row)
    assert filled["previous_week_count"].iloc[0] == pytest.approx(median)
    assert flags["previous_week_count__missing"].iloc[0]
    X, names = p.transform(row)
    assert X[0, names.index("previous_week_count__missing")] == 1.0
    expected = (median - p.means_["previous_week_count"]) / p.stds_["previous_week_count"]
    assert X[0, names.index("previous_week_count")] == pytest.approx(expected)


def test_recorded_zero_is_not_imputed():
    p = Preprocessor().fit(raw_rows())
    row = raw_rows(n=1)
    row["previous_hour_count"] = 0.0
    filled, flags = p.impute(row)
    assert filled["previous_hour_count"].iloc[0] == 0.0
    assert not flags["previous_hour_count__missing"].iloc[0]


def test_standardization_is_fitted_after_imputation():
    train = raw_rows()
    train.iloc[:10, train.columns.get_loc("previous_hour_temp")] = np.nan
    p = Preprocessor().fit(train)
    filled = train["previous_hour_temp"].fillna(train["previous_hour_temp"].median())
    assert p.means_["previous_hour_temp"] == pytest.approx(filled.mean())
    assert p.stds_["previous_hour_temp"] == pytest.approx(filled.std(ddof=0))


def test_zero_std_column_is_centred_only():
    train = raw_rows()
    train["previous_hour_hum"] = 0.5
    p = Preprocessor().fit(train)
    assert p.stds_["previous_hour_hum"] == 1.0
    row = raw_rows(n=1)
    row["previous_hour_hum"] = 0.7
    X, names = p.transform(row)
    assert X[0, names.index("previous_hour_hum")] == pytest.approx(0.2)


def test_unknown_category_gets_all_zero_one_hot():
    train = raw_rows()                                        # January only
    p = Preprocessor().fit(train)
    month_cols = [n for n in p.feature_names_ if n.startswith("month=")]
    assert month_cols == ["month=01"]
    row = raw_rows(n=1)
    row["month"] = 7
    X, names = p.transform(row)
    assert X[0, names.index("month=01")] == 0.0
    assert X.shape[1] == len(p.feature_names_)


def test_calendar_only_variant_has_no_history_or_flags():
    X, names = Preprocessor(use_history=False).fit(raw_rows()).transform(raw_rows())
    assert not any(n in names for n in HISTORY_FEATURES)
    assert not any(n.endswith("__missing") for n in names)
    assert names[-2:] == ["holiday", "workingday"]
    assert X.shape[1] == 24 + 2 + 1 + 2                       # 48 hours from Jan 1: Sat+Sun, January


def test_transform_after_load_gives_the_same_matrix(tmp_path):
    p = Preprocessor().fit(raw_rows())
    X, names = p.transform(raw_rows(seed=5))
    p.save(tmp_path / "preprocessor.joblib")
    q = Preprocessor.load(tmp_path / "preprocessor.joblib")
    X2, names2 = q.transform(raw_rows(seed=5))
    assert names2 == names
    np.testing.assert_array_equal(X, X2)


def test_transform_before_fit_and_unknown_target_row_fail_clearly():
    with pytest.raises(RuntimeError, match="before fit"):
        Preprocessor().transform(raw_rows())
    p = Preprocessor().fit(raw_rows())
    row = raw_rows(n=1)
    row["workingday"] = np.nan
    with pytest.raises(ValueError, match="workingday"):
        p.transform(row)


def test_works_on_build_raw_features_output():
    idx = pd.date_range("2011-01-01", periods=24 * 10, freq="h", name="timestamp")
    hourly = pd.DataFrame({"cnt": np.arange(len(idx)), "temp": 0.3, "hum": 0.6, "windspeed": 0.1,
                           "holiday": 0, "workingday": 1}, index=idx).drop(idx[50:55])
    raw = features.build_raw_features(hourly, hourly.index)
    X, names = Preprocessor().fit(raw).transform(raw)
    assert not np.isnan(X).any()
    flags = pd.Series(X[:, names.index("previous_week_count__missing")], index=raw.index)
    first_week = raw.index < idx[0] + pd.Timedelta(hours=168)
    assert flags[first_week].all()                            # no history a week back
    assert not flags[~first_week & ~(raw.index - pd.Timedelta(hours=168)).isin(idx[50:55])].any()
