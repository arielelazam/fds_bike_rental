"""Checks for data.py (tasks 1.1–1.3): loading, cleaning rules, missing hours, periods, audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PERIODS = {
    "train": {"start": "2011-01-01 00:00", "end": "2011-01-01 05:00"},
    "validation": {"start": "2011-01-01 06:00", "end": "2011-01-01 07:00"},
    "test": {"start": "2011-01-01 08:00", "end": "2011-01-01 09:00"},
}


def raw_frame(hours, cnts):
    """Minimal hour.csv-shaped frame for 2011-01-01 at the given hours, in the given (file) order."""
    n = len(hours)
    return pd.DataFrame({
        "instant": range(1, n + 1), "dteday": "2011-01-01", "hr": hours, "weekday": 6, "workingday": 0,
        "temp": 0.2, "casual": 1, "registered": 2, "cnt": cnts,
    })


def test_timestamp_index_sorted_unique_and_leaking_columns_removed():
    df = data.clean_hourly(raw_frame([3, 1, 2, 0], [30, 10, 20, 0]))
    assert df.index.name == "timestamp"
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert list(df["cnt"]) == [0, 10, 20, 30]          # cnt = 0 is a valid count, not missing
    assert df["cnt"].dtype == np.int64
    assert not set(data.EXCLUDED_COLUMNS) & set(df.columns)
    assert df.index[1] == pd.Timestamp("2011-01-01 01:00")


def test_duplicate_keeps_first_occurrence_in_file_order():
    df = data.clean_hourly(raw_frame([0, 1, 1, 2], [5, 111, 222, 7]))
    assert len(df) == 3
    assert df.loc[pd.Timestamp("2011-01-01 01:00"), "cnt"] == 111
    reasons = data.dropped_rows(df)["reason"].tolist()
    assert reasons == [data.REASON_DUPLICATE]


@pytest.mark.parametrize("bad", [-1, 2.5, np.nan, "x", np.inf, "inf", "1e400"])
def test_invalid_target_rows_are_dropped(bad):
    df = data.clean_hourly(raw_frame([0, 1, 2], [5, bad, 7]))
    assert pd.Timestamp("2011-01-01 01:00") not in df.index
    assert data.dropped_rows(df)["reason"].tolist() == [data.REASON_INVALID]


def test_invalid_row_does_not_shadow_a_valid_duplicate():
    df = data.clean_hourly(raw_frame([0, 1, 1], [5, -3, 9]))
    assert df.loc[pd.Timestamp("2011-01-01 01:00"), "cnt"] == 9
    assert data.dropped_rows(df)["reason"].tolist() == [data.REASON_INVALID]


def test_missing_hours_are_not_invented():
    df = data.clean_hourly(raw_frame([0, 1, 4], [1, 2, 3]))
    full = data.expected_hours(pd.Timestamp("2011-01-01 00:00"), pd.Timestamp("2011-01-01 04:00"))
    assert len(full) == 5 and full.name == "timestamp"
    assert list(full.difference(df.index).hour) == [2, 3]
    assert len(df) == 3


def test_assign_period_inclusive_bounds_and_outside():
    idx = pd.DatetimeIndex(["2011-01-01 00:00", "2011-01-01 05:00", "2011-01-01 06:00",
                            "2011-01-01 09:00", "2011-01-01 10:00"])
    assert data.assign_period(idx, PERIODS).tolist() == ["train", "train", "validation", "test", "outside"]


def test_audit_counts_by_period():
    # hours 0..9 with: 3 missing (train), 7 duplicated (validation), 8 invalid (test)
    hours = [0, 1, 2, 4, 5, 6, 7, 7, 8, 9]
    cnts = [1, 1, 1, 1, 1, 1, 1, 1, -5, 1]
    table = data.audit(data.clean_hourly(raw_frame(hours, cnts)), PERIODS).set_index("period")
    assert list(table.index) == ["train", "validation", "test", "all"]
    assert table.loc["train", ["expected_hours", "observed_hours", "missing_hours"]].tolist() == [6, 5, 1]
    assert table.loc["validation", ["duplicate_rows", "excluded_rows"]].tolist() == [1, 0]
    assert table.loc["test", ["observed_hours", "missing_hours", "excluded_rows"]].tolist() == [1, 1, 1]
    assert table.loc["all", ["expected_hours", "observed_hours", "missing_hours",
                             "duplicate_rows", "excluded_rows"]].tolist() == [10, 8, 2, 1, 1]
    assert data.REASON_INVALID in table.loc["test", "exclusion_reasons"]
    assert table.loc["train", "exclusion_reasons"] == ""


def test_dropped_rows_survive_copies_and_serialize_to_json():
    """attrs travel with derived frames, and pyarrow/Streamlit serialize them as JSON."""
    import json

    df = data.clean_hourly(raw_frame([0, 1, 1], [5, 6, 7]))
    json.dumps(df.head(2).reset_index().attrs)               # must not raise
    assert data.dropped_rows(df.copy())["timestamp"].tolist() == [pd.Timestamp("2011-01-01 01:00")]


def test_real_hour_csv():
    path = ROOT / CONFIG["data_path"]
    if not path.is_file():
        pytest.skip("hour.csv not downloaded (run scripts/download_data.py)")
    hourly = data.load_hourly(path)
    assert len(hourly) == 17_379
    assert hourly.index.is_unique and hourly.index.is_monotonic_increasing
    table = data.audit(hourly, CONFIG["periods"]).set_index("period")
    assert table.loc["all", ["expected_hours", "missing_hours"]].tolist() == [17_544, 165]
    assert table["missing_hours"].drop("all").sum() == 165
