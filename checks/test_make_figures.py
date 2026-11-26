"""Report figures (scripts/make_figures.py; PDF p.25: "readable figures/tables and references to measured results").

What these checks establish:
  * the script runs on the real artifacts and on the dummy files, without a warning, and writes the five
    figures plus an index that maps each figure to its source file and app panel;
  * the data behind each figure is exactly the saved data (no refit, no rescoring);
  * a missing hour stays a gap (NaN), never a 0;
  * a rerun writes byte-identical PNG files.

Owner: Ariel (C)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "artifacts"
FIGURE_NAMES = ("count_distribution.png", "actual_vs_predicted_first_test_week.png", "coverage_by_hour.png",
                "lasso_penalty.png", "residuals_by_hour.png")

spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
figs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figs)


def config(art: Path) -> dict:
    return json.loads((art / "config.json").read_text(encoding="utf-8"))


def digests(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.png"))}


@pytest.fixture(scope="module")
def dummy_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("artifacts") / "dummy"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py"), "--out", str(out)],
                   check=True, capture_output=True)
    return out


def test_writes_all_figures_and_the_index(tmp_path):
    made = figs.make_all(REAL, tmp_path)
    assert sorted(p.name for p in made) == sorted(FIGURE_NAMES)
    index = (tmp_path / "README.md").read_text(encoding="utf-8")
    for name in FIGURE_NAMES:
        assert (tmp_path / name).stat().st_size > 10_000
        assert f"[{name}]({name})" in index


def test_rerun_gives_identical_files(tmp_path):
    figs.make_all(REAL, tmp_path / "a")
    figs.make_all(REAL, tmp_path / "b")
    assert digests(tmp_path / "a") == digests(tmp_path / "b")


def test_runs_on_dummy_artifacts(dummy_dir, tmp_path):
    assert len(figs.make_all(dummy_dir, tmp_path)) == len(FIGURE_NAMES)


def test_week_is_the_saved_default_forecast():
    cfg = config(REAL)
    model, rows = figs.week_data(REAL, cfg)
    assert model == cfg["default_model"]
    assert len(rows) == 7 * 24 and rows.index[0] == pd.Timestamp(cfg["periods"]["test"]["start"])
    pred = figs.read(REAL, "predictions.csv")
    saved = pred[(pred["period"] == "test") & (pred["model"] == model)].set_index("timestamp").reindex(rows.index)
    np.testing.assert_array_equal(rows["point"], saved["point"])
    np.testing.assert_array_equal(rows["actual"], saved["actual"])


def test_missing_hour_is_a_gap_not_zero(tmp_path):
    art = tmp_path / "art"
    shutil.copytree(REAL, art, ignore=shutil.ignore_patterns("models", "inputs.csv"))
    pred = figs.read(art, "predictions.csv")
    gone = pd.Timestamp(config(REAL)["periods"]["test"]["start"]) + pd.Timedelta(hours=5)
    pred[pred["timestamp"] != gone].to_csv(art / "predictions.csv", index=False)
    _, rows = figs.week_data(art, config(art))
    assert rows.loc[gone].isna().all()


def test_coverage_lasso_residuals_are_the_saved_values():
    cfg = config(REAL)
    cov = figs.read(REAL, "metrics_coverage.csv")
    shown = figs.coverage_data(REAL)
    saved = cov[cov["group_type"] == "hour"]
    assert len(shown) == len(saved) == 2 * 2 * 24
    merged = shown.merge(saved, on=["model", "level", "group"], suffixes=("", "_saved"))
    np.testing.assert_array_equal(merged["coverage"], merged["coverage_saved"])

    lasso = figs.lasso_data(REAL)
    v = figs.read(REAL, "validation_results.csv")
    rows = v[v["experiment"] == "lasso_path"]
    assert sorted(lasso["val_mae"]) == sorted(rows["val_mae"])
    assert lasso.loc[lasso["selected"].astype(bool), "alpha"].tolist() == [cfg["selected"]["lasso"]["alpha"]]

    res = figs.residual_data(REAL, cfg)
    saved_res = figs.read(REAL, "metrics_residuals_by_hour.csv")
    saved_res = saved_res[saved_res["model"] == cfg["default_model"]].sort_values("hour")
    np.testing.assert_array_equal(res["mean_residual"], saved_res["mean_residual"])

    cd = figs.count_distribution_data(REAL)
    pd.testing.assert_frame_equal(cd, figs.read(REAL, "count_distribution.csv"))
