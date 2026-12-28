"""Compare models screen (task 5.4; PDF pp.13 §4, 16 §3, 17 §1).

What these checks establish:
  * every number in the two summary tables and the Poisson panel is the saved value from
    metrics.csv / validation_results.csv (the screen computes no metric of its own);
  * the downloaded "displayed forecasts" CSV contains exactly the rows shown, i.e. the test rows
    of the selected model in the selected date range, and nothing else;
  * the default is marked from the frozen config (validation choice), and the test table keeps
    the fixed model order instead of being ranked by test score;
  * missing files produce a message per section, never a crash or a fabricated number;
  * metrics.csv agrees with predictions.csv (applies to dummy files now, real artifacts later).

Owner: Ariel (C)
"""
from __future__ import annotations

import datetime as dt
import io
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
MODEL_IDS = ("baseline", "ridge", "lasso", "poisson", "bayesian")


@pytest.fixture(scope="module")
def dummy_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("artifacts") / "dummy"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py"), "--out", str(out)],
                   check=True, capture_output=True)
    return out


class RecordingMediaStorage(MemoryMediaFileStorage):
    """AppTest builds a fresh in-memory media store per run and drops it afterwards.
    Keeping a reference lets a test read the exact bytes a download button serves."""

    instances: list[MemoryMediaFileStorage] = []

    def __init__(self, endpoint: str):
        super().__init__(endpoint)
        RecordingMediaStorage.instances.append(self)


def open_compare(monkeypatch, artifacts_dir: Path) -> AppTest:
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setattr(app_test_module, "MemoryMediaFileStorage", RecordingMediaStorage)
    RecordingMediaStorage.instances.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Compare models").run()
    assert not at.exception, at.exception
    return at


def table(at: AppTest, first_column: str, second_column: str) -> pd.DataFrame:
    """Find a displayed dataframe by its leading columns (robust to element order)."""
    for df in at.dataframe:
        cols = list(df.value.columns)
        if cols[:2] == [first_column, second_column]:
            return df.value
    raise AssertionError(f"no table starting with {first_column!r}, {second_column!r}")


def downloaded(at: AppTest, label: str) -> bytes:
    """Bytes the browser would receive for the download button with this label."""
    for el in at.get("download_button"):
        if el.proto.label == label:
            name = el.proto.url.rsplit("/", 1)[-1]
            for storage in reversed(RecordingMediaStorage.instances):  # latest run first
                try:
                    return storage.get_file(name).content
                except Exception:  # noqa: BLE001 — not in this run's store
                    continue
            raise AssertionError(f"download {name} not found in any recorded media store")
    raise AssertionError(f"no download button labelled {label!r}")


# ------------------------------------------------------------------ numbers come from the files


def test_test_table_equals_metrics_csv(monkeypatch, dummy_dir):
    at = open_compare(monkeypatch, dummy_dir)
    shown = table(at, "Model", "MAE")
    saved = pd.read_csv(dummy_dir / "metrics.csv", float_precision="round_trip").set_index("model").loc[list(MODEL_IDS)]

    # Fixed model order, not sorted by test score.
    assert list(shown["Model"]) == ["Seasonal baseline", "Ridge regression", "Lasso regression",
                                    "Poisson count forecast", "Bayesian linear regression"]
    # Exact equality: displayed values are the saved values (formatting is display-only).
    np.testing.assert_array_equal(shown["MAE"].to_numpy(), saved["mae"].to_numpy())
    np.testing.assert_array_equal(shown["RMSE"].to_numpy(), saved["rmse"].to_numpy())
    np.testing.assert_array_equal(shown["Test hours"].to_numpy(), saved["n_hours"].to_numpy())
    np.testing.assert_array_equal(shown["Training time (s)"].to_numpy(), saved["train_seconds"].to_numpy())


def test_default_marked_from_frozen_config_in_both_tables(monkeypatch, dummy_dir):
    at = open_compare(monkeypatch, dummy_dir)
    default = json.loads((dummy_dir / "config.json").read_text(encoding="utf-8"))["default_model"]
    expected = ["★ default" if m == default else "" for m in MODEL_IDS]
    assert list(table(at, "Model", "MAE")["Default"]) == expected
    assert list(table(at, "Model", "Selected setting")["Default"]) == expected


def test_validation_table_equals_selected_rows(monkeypatch, dummy_dir):
    at = open_compare(monkeypatch, dummy_dir)
    shown = table(at, "Model", "Selected setting")
    v = pd.read_csv(dummy_dir / "validation_results.csv", float_precision="round_trip")
    sel = v[(v["experiment"] == "model_selection") & v["selected"]].set_index("model").loc[list(MODEL_IDS)]
    np.testing.assert_array_equal(shown["Validation MAE"].to_numpy(), sel["val_mae"].to_numpy())
    np.testing.assert_array_equal(shown["Validation hours"].to_numpy(), sel["n_hours"].to_numpy())
    # Rank 1 is the default: the default is the lowest validation MAE (tie rule: model order).
    default = json.loads((dummy_dir / "config.json").read_text(encoding="utf-8"))["default_model"]
    assert shown.loc[shown["Rank"] == 1, "Default"].item() == "★ default"
    assert shown["Default"].tolist().index("★ default") == MODEL_IDS.index(default)


def test_poisson_panel_equals_metrics_csv(monkeypatch, dummy_dir):
    at = open_compare(monkeypatch, dummy_dir)
    row = pd.read_csv(dummy_dir / "metrics.csv", float_precision="round_trip").set_index("model").loc["poisson"]
    shown = {m.label: m.value for m in at.metric}
    assert shown["Mean −log P(Y = y | μ)"] == f"{row['poisson_nll']:.4f}"
    assert shown["Evaluated test hours"] == f"{int(row['n_hours']):,}"


def test_complete_score_download_is_metrics_csv(monkeypatch, dummy_dir):
    at = open_compare(monkeypatch, dummy_dir)
    assert downloaded(at, "Download complete score table (metrics.csv)") == (dummy_dir / "metrics.csv").read_bytes()


# ------------------------------------------------------------------ displayed rows == downloaded rows


@pytest.mark.parametrize("model, start, end", [
    ("ridge", dt.date(2012, 10, 27), dt.date(2012, 11, 1)),   # spans the 36-hour gap in the test period
    ("poisson", dt.date(2012, 8, 1), dt.date(2012, 8, 1)),     # single day, includes the 2012-08-01 08:00 example
])
def test_downloaded_rows_are_exactly_the_displayed_rows(monkeypatch, dummy_dir, model, start, end):
    at = open_compare(monkeypatch, dummy_dir)
    at.selectbox(key="compare_model").set_value(model).run()
    at.date_input(key="compare_range").set_value((start, end)).run()
    assert not at.exception, at.exception

    displayed = table(at, "timestamp", "period")
    got = pd.read_csv(io.BytesIO(downloaded(at, "Download displayed forecasts (CSV)")), parse_dates=["timestamp"], float_precision="round_trip")

    # 1. The file is the displayed table, row for row and value for value.
    pd.testing.assert_frame_equal(got, displayed.reset_index(drop=True), check_exact=True, check_dtype=False)

    # 2. The displayed table is exactly the saved test rows of that model in that range.
    saved = pd.read_csv(dummy_dir / "predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")
    lo, hi = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    expected = saved[(saved["period"] == "test") & (saved["model"] == model)
                     & (saved["timestamp"] >= lo) & (saved["timestamp"] < hi)].sort_values("timestamp")
    pd.testing.assert_frame_equal(got, expected.reset_index(drop=True), check_exact=True, check_dtype=False)
    assert set(got["model"]) == {model} and set(got["period"]) == {"test"}


def test_missing_hours_in_range_are_not_invented(monkeypatch, dummy_dir):
    """2012-10-29 01:00 – 2012-10-30 12:00 is missing in hour.csv: no forecast row may appear there."""
    if not (ROOT / "data" / "raw" / "hour.csv").is_file():
        pytest.skip("needs the real hour.csv (dummy files are synthetic otherwise)")
    at = open_compare(monkeypatch, dummy_dir)
    at.date_input(key="compare_range").set_value((dt.date(2012, 10, 29), dt.date(2012, 10, 30))).run()
    shown = table(at, "timestamp", "period")
    assert len(shown) == 48 - 36
    assert not shown["timestamp"].between("2012-10-29 01:00", "2012-10-30 12:00").any()


# ------------------------------------------------------------------ missing files


def test_missing_metrics_shows_messages_not_numbers(monkeypatch, dummy_dir, tmp_path):
    partial = tmp_path / "partial"
    shutil.copytree(dummy_dir, partial)
    (partial / "metrics.csv").unlink()
    at = open_compare(monkeypatch, partial)
    assert sum("not there yet" in w.value for w in at.warning) >= 2   # test table + Poisson panel
    assert not any(df.value.columns[:2].tolist() == ["Model", "MAE"] for df in at.dataframe)
    assert len(at.metric) == 0
    # Sections that do not need metrics.csv still work.
    table(at, "Model", "Selected setting")
    table(at, "timestamp", "period")


def test_input_config_only_marks_no_default(monkeypatch, dummy_dir, tmp_path):
    partial = tmp_path / "noconfig"
    shutil.copytree(dummy_dir, partial)
    (partial / "config.json").unlink()
    at = open_compare(monkeypatch, partial)
    assert any("Default not selected yet" in i.value for i in at.info)
    assert set(table(at, "Model", "MAE")["Default"]) == {""}


# ------------------------------------------------------------------ saved files agree with each other


@pytest.mark.parametrize("which", ["dummy", "real"])
def test_metrics_csv_agrees_with_predictions_csv(dummy_dir, which):
    folder = dummy_dir if which == "dummy" else ROOT / "artifacts"
    if not (folder / "metrics.csv").is_file():
        pytest.skip(f"no metrics.csv in {folder} yet (real artifacts arrive with task 4.7)")
    pred = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
    metrics = pd.read_csv(folder / "metrics.csv", float_precision="round_trip").set_index("model")
    test = pred[pred["period"] == "test"]
    for model in MODEL_IDS:
        g = test[test["model"] == model]
        assert metrics.loc[model, "n_hours"] == len(g)
        assert metrics.loc[model, "mae"] == pytest.approx(np.abs(g["actual"] - g["point"]).mean(), rel=1e-12)
        assert metrics.loc[model, "rmse"] == pytest.approx(np.sqrt(((g["actual"] - g["point"]) ** 2).mean()), rel=1e-12)


def test_validation_tables_use_four_decimals_and_explain_unrounded_ranking(monkeypatch, dummy_dir):
    """Both validation tables show 4 decimal places so the ranking is visible, and the caption explains unrounded ranking."""
    at = open_compare(monkeypatch, dummy_dir)
    val_tables = [df for df in at.dataframe if "Validation MAE" in df.value.columns]
    assert len(val_tables) == 2
    for df in val_tables:
        col_cfg = json.loads(df.proto.columns)
        assert col_cfg["Validation MAE"]["type_config"]["format"] == "%.4f"
    captions = " ".join(c.value for c in at.caption)
    assert "unrounded validation MAE" in captions and "negligible in practice" in captions
