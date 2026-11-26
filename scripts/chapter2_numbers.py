"""Print the report chapter 2 numbers that are not stored in artifacts/ (sections 2.1 and 2.3).

Usage (from the repo root):
    python scripts/chapter2_numbers.py

Uses only the project code (data.load_hourly, features.build_raw_features) on data/raw/hour.csv,
so every number comes from the same logic as the pipeline. It reads nothing from the test period
that a model could use: it describes the data, it does not score anything.

Numbers that ARE saved (audit counts by period, training medians) are read from artifacts/ by the
report directly: artifacts/data_audit.csv and artifacts/models/preprocessing.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import data  # noqa: E402
import features  # noqa: E402


def gap_runs(missing: pd.DatetimeIndex) -> pd.DataFrame:
    """Consecutive missing hours grouped into gaps: first, last, length in hours."""
    s = missing.to_series()
    run = (s.diff() != pd.Timedelta(hours=1)).cumsum().to_numpy()
    return (pd.DataFrame({"t": missing, "run": run}).groupby("run")["t"]
            .agg(first="min", last="max", hours="size").reset_index(drop=True))


def main() -> None:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    hourly = data.load_hourly(ROOT / config["data_path"])
    calendar = data.expected_hours(hourly.index.min(), hourly.index.max())
    missing = calendar.difference(hourly.index)
    runs = gap_runs(missing)
    runs["period"] = data.assign_period(pd.DatetimeIndex(runs["first"]), config["periods"]).to_numpy()

    print("== 2.1 Missing hours and gaps")
    print(f"recorded rows: {len(hourly):,}; calendar hours: {len(calendar):,}; missing hours: {len(missing)}")
    print(f"gaps (runs of consecutive missing hours): {len(runs)}")
    print("gap length (hours) -> number of gaps:", runs["hours"].value_counts().sort_index().to_dict())
    print("five longest gaps:")
    print(runs.sort_values(["hours", "first"], ascending=[False, True]).head(5).to_string(index=False))
    hours = missing.hour
    print(f"missing hours at 03:00 or 04:00: {int(((hours == 3) | (hours == 4)).sum())}")
    print(f"missing hours from 07:00 to 23:00: {int((hours >= 7).sum())}")
    print(f"smallest recorded cnt: {int(hourly['cnt'].min())}; hours recorded with cnt = 0: "
          f"{int((hourly['cnt'] == 0).sum())}")

    print("\n== 2.3 History inputs missing, by period (every recorded target hour)")
    raw = features.build_raw_features(hourly, hourly.index)
    period = data.assign_period(hourly.index, config["periods"]).to_numpy()
    flags = raw[[f"{n}__missing" for n in features.HISTORY_FEATURES]]
    flags.columns = list(features.HISTORY_FEATURES)
    count = flags.groupby(period).sum().T[["train", "validation", "test"]]
    share = flags.groupby(period).mean().T[["train", "validation", "test"]]
    table = count.astype(int).astype(str) + " (" + (share * 100).round(2).astype(str) + "%)"
    print("target hours per period:", pd.Series(period).value_counts()[["train", "validation", "test"]].to_dict())
    print(table.to_string())
    agree = (raw["weekday"].to_numpy() == hourly["weekday"].to_numpy()).mean()
    print(f"\nderived weekday (Sunday = 0) equals the source column on {agree:.2%} of {len(hourly):,} rows")


if __name__ == "__main__":
    main()
