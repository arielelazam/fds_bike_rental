"""Loading, time-indexing and quality audit of hour.csv (spec §3).

Owner: Member A

Contract (other modules rely on this — change only via PR + team approval):
    load_hourly(path) -> pd.DataFrame
        * index: DatetimeIndex named "timestamp" (dteday + hr), sorted ascending,
          unique (duplicates resolved by the documented rule in `audit`).
        * columns: everything in hour.csv EXCEPT instant / casual / registered.
        * NO rows are invented for missing hours (never fill cnt with 0).
        * df.attrs["dropped"]: list of ["YYYY-MM-DD HH:MM", reason] for every row removed while
          loading, so `audit` can count duplicates and excluded rows after the fact. Kept as plain
          JSON-serializable lists because pandas copies attrs onto every derived frame and pyarrow
          (Streamlit tables) serializes them. Read it with `dropped_rows(df)`.

Cleaning rules (config.json -> data_quality):
    * invalid target: cnt missing, non-finite, negative or non-integer -> row dropped
    * duplicate timestamp: keep the first occurrence in file order, drop the rest
      (applied after the invalid-target filter, so a valid row is never shadowed by an invalid one)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED_COLUMNS = ("instant", "casual", "registered")
TARGET = "cnt"

REASON_INVALID = "invalid target (cnt missing, non-finite, negative or non-integer)"
REASON_DUPLICATE = "duplicate timestamp (kept first occurrence in file order)"
OUTSIDE = "outside"
TIME_FORMAT = "%Y-%m-%d %H:%M"


def load_hourly(path: str | Path) -> pd.DataFrame:
    """Read hour.csv, build the timestamp index, sort, drop leaking columns."""
    raw = pd.read_csv(path)
    return clean_hourly(raw)


def clean_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """The cleaning part of `load_hourly`, separated so checks can feed synthetic frames."""
    df = raw.copy()
    timestamp = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"].astype(int), unit="h")
    df.index = pd.DatetimeIndex(timestamp, name="timestamp")

    cnt = pd.to_numeric(df[TARGET], errors="coerce")
    invalid = ~np.isfinite(cnt) | (cnt < 0) | (cnt != np.floor(cnt))   # isfinite: NaN and ±inf
    dropped = [[ts, REASON_INVALID] for ts in df.index[invalid.to_numpy()].strftime(TIME_FORMAT)]
    df = df.loc[~invalid.to_numpy()].copy()
    df[TARGET] = cnt[~invalid].astype("int64").to_numpy()

    duplicate = df.index.duplicated(keep="first")
    dropped += [[ts, REASON_DUPLICATE] for ts in df.index[duplicate].strftime(TIME_FORMAT)]
    df = df.loc[~duplicate]

    df = df.drop(columns=[c for c in EXCLUDED_COLUMNS if c in df.columns]).sort_index(kind="stable")
    df.attrs["dropped"] = dropped
    return df


def dropped_rows(hourly: pd.DataFrame) -> pd.DataFrame:
    """The rows `load_hourly` removed, as a (timestamp, reason) frame (empty if none)."""
    pairs = hourly.attrs.get("dropped", [])
    return pd.DataFrame({"timestamp": pd.to_datetime([ts for ts, _ in pairs]),
                         "reason": [reason for _, reason in pairs]})


def expected_hours(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Full continuous hourly calendar between start and end (inclusive)."""
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="h", name="timestamp")


def assign_period(index: pd.DatetimeIndex, periods: dict) -> pd.Series:
    """Map each target timestamp to 'train' / 'validation' / 'test' (config['periods']).

    Bounds are inclusive. A timestamp in no period gets 'outside'.
    """
    index = pd.DatetimeIndex(index)
    out = np.full(len(index), OUTSIDE, dtype=object)
    for name, bounds in periods.items():
        inside = (index >= pd.Timestamp(bounds["start"])) & (index <= pd.Timestamp(bounds["end"]))
        out[inside] = name
    return pd.Series(out, index=index, name="period")


def audit(raw: pd.DataFrame, periods: dict) -> pd.DataFrame:
    """Build data_audit.csv: observed / expected / missing hours, duplicates and
    excluded rows (with reasons), broken down by period.

    `raw` is the output of `load_hourly` (its attrs["dropped"] carries the removed rows).
    One row per period plus an "all" row spanning the earliest start to the latest end.
    """
    dropped = dropped_rows(raw)
    dropped_ts = pd.DatetimeIndex(dropped["timestamp"])
    windows = dict(periods)
    windows["all"] = {"start": min(pd.Timestamp(p["start"]) for p in periods.values()),
                      "end": max(pd.Timestamp(p["end"]) for p in periods.values())}

    rows = []
    for name, bounds in windows.items():
        start, end = pd.Timestamp(bounds["start"]), pd.Timestamp(bounds["end"])
        expected = expected_hours(start, end)
        observed = raw.index[(raw.index >= start) & (raw.index <= end)]
        in_window = ((dropped_ts >= start) & (dropped_ts <= end))
        reasons = dropped.loc[in_window, "reason"]
        n_dup = int((reasons == REASON_DUPLICATE).sum())
        n_invalid = int((reasons == REASON_INVALID).sum())
        rows.append({
            "period": name,
            "start": start.strftime("%Y-%m-%d %H:%M"),
            "end": end.strftime("%Y-%m-%d %H:%M"),
            "expected_hours": len(expected),
            "observed_hours": len(observed),
            "missing_hours": len(expected.difference(observed)),
            "duplicate_rows": n_dup,
            "excluded_rows": n_invalid,
            "exclusion_reasons": "; ".join(f"{r}: {k}" for r, k in reasons.value_counts().sort_index().items()),
        })
    return pd.DataFrame(rows)
