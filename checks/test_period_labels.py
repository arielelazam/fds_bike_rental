"""Period, date-range and model labels on the screens, plots and downloads.

PDF p.5: "label every result with its period and date range." PDF p.16: "Label the chosen date range." PDF p.21:
"Label the plotted model and test period." PDF p.23 §4: "Check that filtered plots/exports retain their model and
date-range labels." Until now these labels were only seen in the manual check (docs/checks_record.md, 6.5).

What these checks establish, on the committed artifacts/ and the real hour.csv:
  * every screen, and every result panel inside it, shows the label of the period its numbers come from, with the
    dates of PDF p.5 (written out here, not read from config.json, so a wrong config would fail too);
  * a forecast keeps the test-period label next to its target hour;
  * the actual-vs-predicted plot title and the downloaded file name follow the model and date range selected;
  * the coverage and residual plots name their model and the test period, also after switching model.

Owner: Ariel (C)
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
import streamlit.testing.v1.app_test as app_test_module
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "artifacts"
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "raw" / "hour.csv").is_file(), reason="needs the real hour.csv")

# PDF p.5, "Dates, inclusive"
TRAIN = "Train period: 2011-01-01 – 2012-04-30"
VALIDATION = "Validation period: 2012-05-01 – 2012-07-31"
TEST = "Test period: 2012-08-01 – 2012-12-31"


class RecordingMediaStorage(MemoryMediaFileStorage):
    """Keeps every in-memory media store, so a test can read the file name a download button serves."""

    instances: list[MemoryMediaFileStorage] = []

    def __init__(self, endpoint: str):
        super().__init__(endpoint)
        RecordingMediaStorage.instances.append(self)


def open_screen(monkeypatch, screen: str) -> AppTest:
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(REAL))
    monkeypatch.setattr(app_test_module, "MemoryMediaFileStorage", RecordingMediaStorage)
    RecordingMediaStorage.instances.clear()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(screen).run()
    assert not at.exception, at.exception
    return at


def texts(block) -> list[str]:
    return [c.value for c in block.caption] + [m.value for m in block.markdown]


def labelled(block, *labels: str) -> bool:
    """One caption or heading carries all of these period labels together."""
    return any(all(label in text for label in labels) for text in texts(block))


def plot_titles(block) -> list[str]:
    titles = []
    for chart in block.get("plotly_chart"):
        title = json.loads(chart.proto.spec)["layout"].get("title", {}).get("text")
        if title:
            titles.append(title)
    return titles


def download_name(at: AppTest, label: str) -> str:
    button = next(b for b in at.get("download_button") if b.proto.label == label)
    stored = button.proto.url.rsplit("/", 1)[-1]
    for storage in reversed(RecordingMediaStorage.instances):
        if stored.split(".")[0] in storage._files_by_id:
            return storage.get_file(stored).filename
    raise AssertionError(f"{stored} is in no recorded media store")


# ------------------------------------------------------------------ period and dates (PDF p.5)


def test_data_overview_labels_both_periods_of_the_distribution_panel(monkeypatch):
    at = open_screen(monkeypatch, "Data overview")
    assert labelled(at, TRAIN, VALIDATION)


def test_data_overview_series_title_follows_the_selected_dates(monkeypatch):
    at = open_screen(monkeypatch, "Data overview")
    at.date_input(key="overview_range").set_value((dt.date(2012, 10, 29), dt.date(2012, 10, 30))).run()
    series = [t for t in plot_titles(at) if t.startswith("Hourly rentals")]
    assert len(series) == 1 and "2012-10-29" in series[0] and "2012-10-30" in series[0]


def test_forecast_keeps_the_test_period_label_next_to_its_target_hour(monkeypatch):
    at = open_screen(monkeypatch, "Forecast one hour")
    assert labelled(at, TEST)                                         # before Forecast
    at.button(key="fc_go").click().run()
    assert labelled(at, "2012-08-01 08:00–08:59", TEST)               # the result itself


def test_compare_models_labels_the_validation_and_test_tables(monkeypatch):
    at = open_screen(monkeypatch, "Compare models")
    assert labelled(at, "Validation selection", VALIDATION)
    assert labelled(at, "Full test period scores", TEST)
    assert TEST in [c.value for c in at.caption]                      # the Poisson panel's own caption


def test_every_inspect_panel_is_labelled_with_its_periods(monkeypatch):
    at = open_screen(monkeypatch, "Inspect model behaviour")
    expected = {"Interval coverage": (TEST,), "Regularisation": (TRAIN, VALIDATION),
                "History experiment": (TRAIN, VALIDATION), "Largest errors": (TEST,), "Residuals by hour": (TEST,)}
    tabs = {tab.label: tab for tab in at.tabs}
    assert set(tabs) == set(expected)
    for name, labels in expected.items():
        assert labelled(tabs[name], *labels), name


# ------------------------------------------------------------------ plots and exports (PDF pp.16, 21, 23 §4)


@pytest.mark.parametrize(("model", "label", "start", "end"), [
    ("ridge", "Ridge regression", dt.date(2012, 8, 1), dt.date(2012, 8, 7)),
    ("poisson", "Poisson count forecast", dt.date(2012, 10, 27), dt.date(2012, 11, 1)),
])
def test_plot_title_and_download_name_carry_the_selected_model_and_dates(monkeypatch, model, label, start, end):
    at = open_screen(monkeypatch, "Compare models")
    at.selectbox(key="compare_model").set_value(model).run()
    at.date_input(key="compare_range").set_value((start, end)).run()
    assert not at.exception, at.exception
    assert f"{label} · test period, {start} – {end}" in plot_titles(at)
    assert download_name(at, "Download displayed forecasts (CSV)") == f"forecasts_test_{model}_{start}_{end}.csv"


@pytest.mark.parametrize(("model", "label"), [("poisson", "Poisson count forecast"),
                                              ("bayesian", "Bayesian linear regression")])
def test_coverage_plot_names_its_model_and_the_test_period(monkeypatch, model, label):
    at = open_screen(monkeypatch, "Inspect model behaviour")
    at.selectbox(key="cov_model").set_value(model).run()
    titles = [t for t in plot_titles(at) if "coverage by hour" in t]
    assert len(titles) == 1 and label in titles[0] and "test period" in titles[0]


def test_residual_plot_names_the_default_model_and_the_test_period(monkeypatch):
    at = open_screen(monkeypatch, "Inspect model behaviour")
    default = json.loads((REAL / "config.json").read_text(encoding="utf-8"))["default_model"]
    assert default == "ridge"
    titles = [t for t in plot_titles(at) if t.startswith("Mean signed residual")]
    assert len(titles) == 1 and "Ridge regression" in titles[0] and "test period" in titles[0]
