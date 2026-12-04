"""Data overview screen (task 5.2; PDF pp.3, 4 §3, 5, 20 §3).

What these checks establish:
  * observed / calendar / missing hour counts follow the date-range selector (incl. the 36-hour
    gap of 2012-10-29/30) and agree with notebook 02 for the full range (17,379 / 17,544 / 165);
  * the time series keeps missing hours as gaps (null points), never zeros;
  * the hour x workingday table matches a direct groupby, and its n adds up to the observed hours;
  * the count-distribution panel shows exactly count_distribution.csv and is not affected by the
    date filter; the audit download is data_audit.csv byte for byte;
  * leaking columns never appear in the source rows; a missing file affects only its own section.

Owner: Ariel (C)
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit.testing.v1.app_test as app_test_module
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
HOUR_CSV = ROOT / "data" / "raw" / "hour.csv"
pytestmark = pytest.mark.skipif(not HOUR_CSV.is_file(), reason="needs the real hour.csv")


class RecordingMediaStorage(MemoryMediaFileStorage):
    instances: list[MemoryMediaFileStorage] = []

    def __init__(self, endpoint: str):
        super().__init__(endpoint)
        RecordingMediaStorage.instances.append(self)


@pytest.fixture(scope="module")
def dummy_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("artifacts") / "dummy"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py"), "--out", str(out)],
                   check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def hourly() -> pd.DataFrame:
    raw = pd.read_csv(HOUR_CSV)
    raw.index = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    return raw


def open_overview(monkeypatch, folder: Path) -> AppTest:
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(folder))
    monkeypatch.setattr(app_test_module, "MemoryMediaFileStorage", RecordingMediaStorage)
    RecordingMediaStorage.instances.clear()
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()                                             # Data overview is the first screen
    assert not at.exception, at.exception
    return at


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def table(at: AppTest, *leading: str) -> pd.DataFrame:
    for d in at.dataframe:
        if tuple(d.value.columns[:len(leading)]) == leading:
            return d.value
    raise AssertionError(f"no table starting with {leading}")


def series_points(at: AppTest) -> list:
    for chart in at.get("plotly_chart"):
        spec = json.loads(chart.proto.spec)
        if spec["layout"]["title"]["text"].startswith("Hourly rentals"):
            return spec["data"][0]["y"]
    raise AssertionError("no hourly series chart")


# ------------------------------------------------------------------ audit follows the selector


def test_full_range_counts_match_notebook(monkeypatch, dummy_dir):
    shown = metrics(open_overview(monkeypatch, dummy_dir))
    assert (shown["Observed hours"], shown["Calendar hours"], shown["Missing hours"]) == ("17,379", "17,544", "165")


def test_range_counts_and_gaps_follow_the_selector(monkeypatch, dummy_dir):
    at = open_overview(monkeypatch, dummy_dir)
    at.date_input(key="overview_range").set_value((dt.date(2012, 10, 29), dt.date(2012, 10, 30))).run()
    shown = metrics(at)
    assert (shown["Observed hours"], shown["Calendar hours"], shown["Missing hours"]) == ("12", "48", "36")
    y = series_points(at)
    assert len(y) == 48
    assert sum(v is None for v in y) == 36                                  # gaps, not zeros
    runs = table(at, "first", "last", "hours")
    assert runs["hours"].tolist() == [36]


def test_duplicate_and_excluded_counts_follow_the_selector(monkeypatch, dummy_dir, tmp_path):
    """hour.csv has neither, so plant one duplicate (2011-01-02) and one invalid cnt (2011-01-05) in a copy."""
    raw = pd.read_csv(HOUR_CSV)
    raw = raw[raw["dteday"] <= "2011-01-10"].copy()
    raw = pd.concat([raw, raw[(raw["dteday"] == "2011-01-02") & (raw["hr"] == 7)]], ignore_index=True)
    raw.loc[(raw["dteday"] == "2011-01-05") & (raw["hr"] == 9), "cnt"] = -4
    csv = tmp_path / "hour_planted.csv"
    raw.to_csv(csv, index=False)
    folder = tmp_path / "planted"
    shutil.copytree(dummy_dir, folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["data_path"] = str(csv)                                          # absolute: wins over ROOT / ...
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")

    at = open_overview(monkeypatch, folder)
    shown = metrics(at)
    assert (shown["Duplicate rows"], shown["Excluded rows"]) == ("1", "1")
    removed = table(at, "timestamp", "reason")
    assert removed["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist() == ["2011-01-02 07:00", "2011-01-05 09:00"]

    at.date_input(key="overview_range").set_value((dt.date(2011, 1, 4), dt.date(2011, 1, 6))).run()
    shown = metrics(at)
    # 3 hours are already missing from hour.csv in this range; the invalid row makes it 4
    assert (shown["Duplicate rows"], shown["Excluded rows"], shown["Missing hours"]) == ("0", "1", "4")


def test_hour_workingday_table_matches_groupby(monkeypatch, dummy_dir, hourly):
    at = open_overview(monkeypatch, dummy_dir)
    at.date_input(key="overview_range").set_value((dt.date(2012, 1, 1), dt.date(2012, 3, 31))).run()
    shown = table(at, "Hour", "Mean cnt, working day")
    part = hourly.loc["2012-01-01":"2012-03-31 23:00"]
    for wd, label in ((1, "working day"), (0, "weekend/holiday")):
        g = part[part["workingday"] == wd].groupby("hr")["cnt"].agg(["mean", "size"]).reindex(range(24))
        np.testing.assert_allclose(shown[f"Mean cnt, {label}"], g["mean"], rtol=1e-12)
        np.testing.assert_array_equal(shown[f"n, {label}"], g["size"].fillna(0).astype(int))
    assert shown["n, working day"].sum() + shown["n, weekend/holiday"].sum() == len(part)


# ------------------------------------------------------------------ fixed panels and downloads


def test_distribution_panel_equals_file_and_ignores_the_date_filter(monkeypatch, dummy_dir):
    at = open_overview(monkeypatch, dummy_dir)
    saved = pd.read_csv(dummy_dir / "count_distribution.csv", float_precision="round_trip")
    before = table(at, "label", "lower", "upper").copy()
    np.testing.assert_array_equal(before["train_proportion"], saved["train_proportion"])
    np.testing.assert_array_equal(before["validation_count"], saved["validation_count"])
    assert metrics(at)["Total variation distance"] == f"{saved['tv'].iloc[0]:.4f}"
    at.date_input(key="overview_range").set_value((dt.date(2011, 6, 1), dt.date(2011, 6, 7))).run()
    pd.testing.assert_frame_equal(table(at, "label", "lower", "upper"), before)


def test_audit_download_is_data_audit_csv(monkeypatch, dummy_dir):
    at = open_overview(monkeypatch, dummy_dir)
    button = next(b for b in at.get("download_button") if b.proto.label == "Download data_audit.csv")
    name = button.proto.url.rsplit("/", 1)[-1]
    content = next(s.get_file(name).content for s in reversed(RecordingMediaStorage.instances)
                   if name.split(".")[0] in s._files_by_id)
    assert content == (dummy_dir / "data_audit.csv").read_bytes()


def test_source_rows_follow_the_selector(monkeypatch, dummy_dir, hourly):
    """PDF p.1 "Browse observed hours", p.3 "Data overview shows source rows": the rows table lists the recorded
    hours of the chosen range (not a fixed first few rows), with the values of hour.csv."""
    at = open_overview(monkeypatch, dummy_dir)
    assert len(table(at, "timestamp")) == 17_379                            # default: the full range
    at.date_input(key="overview_range").set_value((dt.date(2012, 10, 29), dt.date(2012, 10, 30))).run()
    rows = table(at, "timestamp")
    expected = hourly.loc["2012-10-29":"2012-10-30 23:00"]                   # 12 recorded hours, 36 missing
    assert len(rows) == len(expected) == 12
    assert rows["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist() == expected.index.strftime("%Y-%m-%d %H:%M").tolist()
    assert rows["cnt"].tolist() == expected["cnt"].tolist()


def test_source_rows_never_show_leaking_columns(monkeypatch, dummy_dir):
    rows = table(open_overview(monkeypatch, dummy_dir), "timestamp")
    assert not {"casual", "registered", "instant"} & set(rows.columns)
    fields = table(open_overview(monkeypatch, dummy_dir), "Field", "Meaning")
    excluded = fields[fields["Use in this project"].str.startswith("EXCLUDED")]["Field"].tolist()
    assert excluded == ["casual, registered", "instant"]


def test_missing_distribution_file_only_affects_its_section(monkeypatch, dummy_dir, tmp_path):
    partial = tmp_path / "partial"
    shutil.copytree(dummy_dir, partial)
    (partial / "count_distribution.csv").unlink()
    at = open_overview(monkeypatch, partial)
    assert any("count_distribution.csv" in w.value for w in at.warning)
    assert "Total variation distance" not in metrics(at)
    assert metrics(at)["Observed hours"] == "17,379"                        # other sections still work
