"""Loading, time-indexing and quality audit of hour.csv (spec §3).

Owner: Member A

Contract (other modules rely on this — change only via PR + team approval):
    load_hourly(path) -> pd.DataFrame
        * index: DatetimeIndex named "timestamp" (dteday + hr), sorted ascending,
          unique (duplicates resolved by the documented rule in `audit`).
        * columns: everything in hour.csv EXCEPT instant / casual / registered.
        * NO rows are invented for missing hours (never fill cnt with 0).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EXCLUDED_COLUMNS = ("instant", "casual", "registered")


def load_hourly(path: str | Path) -> pd.DataFrame:
    """Read hour.csv, build the timestamp index, sort, drop leaking columns."""
    raise NotImplementedError


def expected_hours(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Full continuous hourly calendar between start and end (inclusive)."""
    raise NotImplementedError


def assign_period(index: pd.DatetimeIndex, periods: dict) -> pd.Series:
    """Map each target timestamp to 'train' / 'validation' / 'test' (config['periods'])."""
    raise NotImplementedError


def audit(raw: pd.DataFrame, periods: dict) -> pd.DataFrame:
    """Build data_audit.csv: observed / expected / missing hours, duplicates and
    excluded rows (with reasons), broken down by period."""
    raise NotImplementedError
