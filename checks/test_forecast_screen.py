"""Forecast one hour screen (task 5.3, parts 5.3.1–5.3.3 and 5.3.6; PDF pp.12 §3, 14 §2, 15, 23 §4).

What these checks establish:
  * nothing is shown before Forecast, and the recorded count only appears after Reveal;
  * changing the hour or the model clears both the forecast and the revealed outcome;
  * shown numbers equal the saved row for that model/hour; models without a distribution
    show intervals as Unavailable; the Bayesian screen shows all three variance components;
  * only recorded test hours can be selected (missing hours are not offered);
  * a folder without saved models gives a clear message, never a fabricated forecast;
  * the placeholder forecast path cannot see the outcome columns.

Owner: Ariel (C)
"""
from __future__ import annotations

import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
HAS_REAL_DATA = (ROOT / "data" / "raw" / "hour.csv").is_file()
EXAMPLE = pd.Timestamp("2012-08-01 08:00")
needs_real_data = pytest.mark.skipif(not HAS_REAL_DATA, reason="needs the real hour.csv")


@pytest.fixture(scope="module")
def dummy_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("artifacts") / "dummy"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py"), "--out", str(out)],
                   check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def saved(dummy_dir) -> pd.DataFrame:
    return pd.read_csv(dummy_dir / "predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")


def open_forecast(monkeypatch, folder: Path) -> AppTest:
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(folder))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Forecast one hour").run()
    assert not at.exception, at.exception
    return at


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def row(saved: pd.DataFrame, model: str, t: pd.Timestamp) -> pd.Series:
    r = saved[(saved["period"] == "test") & (saved["model"] == model) & (saved["timestamp"] == t)]
    assert len(r) == 1
    return r.iloc[0]


# ------------------------------------------------------------------ forecast / reveal lifecycle


@needs_real_data
def test_nothing_shown_before_forecast(monkeypatch, dummy_dir):
    at = open_forecast(monkeypatch, dummy_dir)
    assert at.date_input(key="fc_day").value == EXAMPLE.date()
    assert at.selectbox(key="fc_hour").value == EXAMPLE.hour
    assert metrics(at) == {}
    assert at.button(key="fc_reveal").disabled


@needs_real_data
def test_reveal_only_after_click_and_matches_pdf_example(monkeypatch, dummy_dir, saved):
    at = open_forecast(monkeypatch, dummy_dir)
    at.selectbox(key="fc_model").set_value("ridge").run()
    at.button(key="fc_go").click().run()
    assert "Recorded count" not in metrics(at)            # forecast shown, outcome still hidden
    assert not at.button(key="fc_reveal").disabled

    at.button(key="fc_reveal").click().run()
    shown = metrics(at)
    point = row(saved, "ridge", EXAMPLE)["point"]
    assert shown["Recorded count"] == "681"                # PDF p.15
    assert shown["Signed error (actual − forecast)"] == f"{681 - point:+.2f}"
    assert shown["Absolute error"] == f"{abs(681 - point):.2f}"


@needs_real_data
@pytest.mark.parametrize("change", ["model", "hour"])
def test_changing_selection_clears_forecast_and_reveal(monkeypatch, dummy_dir, change):
    at = open_forecast(monkeypatch, dummy_dir)
    at.button(key="fc_go").click().run()
    at.button(key="fc_reveal").click().run()
    assert "Recorded count" in metrics(at)
    if change == "model":
        current = at.selectbox(key="fc_model").value
        at.selectbox(key="fc_model").set_value("lasso" if current != "lasso" else "ridge").run()
    else:
        at.selectbox(key="fc_hour").set_value(9).run()
    assert metrics(at) == {}                               # forecast AND revealed outcome are gone
    assert at.button(key="fc_reveal").disabled


# ------------------------------------------------------------------ what is displayed


@needs_real_data
@pytest.mark.parametrize("model", ["baseline", "ridge", "lasso", "poisson", "bayesian"])
def test_forecast_values_equal_saved_row(monkeypatch, dummy_dir, saved, model):
    at = open_forecast(monkeypatch, dummy_dir)
    at.selectbox(key="fc_model").set_value(model).run()
    at.button(key="fc_go").click().run()
    r = row(saved, model, EXAMPLE)
    shown = metrics(at)
    assert shown["Point forecast (rentals in this hour)"] == f"{r['point']:.2f}"
    assert shown["Raw model mean"] == f"{r['raw_mean']:.4f}"

    if model in ("poisson", "bayesian"):
        table = next(d.value for d in at.dataframe if list(d.value.columns) == ["Nominal level", "Lower", "Upper"])
        np.testing.assert_array_equal(table["Lower"].to_numpy(), [r["lower80"], r["lower95"]])
        np.testing.assert_array_equal(table["Upper"].to_numpy(), [r["upper80"], r["upper95"]])
    else:
        assert any("Unavailable" in i.value for i in at.info)
        assert not any(list(d.value.columns) == ["Nominal level", "Lower", "Upper"] for d in at.dataframe)

    variance_labels = ("Observation-noise variance σ²", "Coefficient-uncertainty variance φᵀSφ",
                       "Total predictive variance v*")
    if model == "bayesian":
        for label, col in zip(variance_labels, ("var_noise", "var_coef", "var_total")):
            assert shown[label] == f"{r[col]:.2f}"
    else:
        assert not any(label in shown for label in variance_labels)


@needs_real_data
def test_missing_hours_are_not_selectable(monkeypatch, dummy_dir):
    """2012-10-29 01:00 onwards is absent from hour.csv: only 00:00 may be offered."""
    at = open_forecast(monkeypatch, dummy_dir)
    at.date_input(key="fc_day").set_value(dt.date(2012, 10, 29)).run()
    assert at.selectbox(key="fc_hour").options == ["00:00–00:59"]
    assert any("Not selectable" in c.value for c in at.caption)


# ------------------------------------------------------------------ no fabricated forecasts


def test_real_folder_without_models_gives_message_not_number(monkeypatch, dummy_dir, tmp_path):
    folder = tmp_path / "not_dummy"
    shutil.copytree(dummy_dir, folder)
    (folder / "DUMMY").unlink()           # now it looks like real artifacts, but models/ is empty
    at = open_forecast(monkeypatch, folder)
    at.button(key="fc_go").click().run()
    assert metrics(at) == {}
    assert any("Saved models were not found" in w.value for w in at.warning)


def test_placeholder_forecast_cannot_see_the_outcome(saved):
    """Changing the recorded count and errors of the target hour must not change the forecast."""
    import app

    t = saved.loc[saved["period"] == "test", "timestamp"].iloc[100]
    tampered = saved.copy()
    hit = tampered["timestamp"] == t
    tampered.loc[hit, "actual"] = 999_999
    tampered.loc[hit, ["signed_error", "abs_error"]] = -1.0
    for model in app.MODEL_IDS:
        assert app.forecast_from_placeholder_file(saved, model, t) == app.forecast_from_placeholder_file(tampered, model, t)
