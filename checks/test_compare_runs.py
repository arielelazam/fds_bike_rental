"""scripts/compare_runs.py reports a difference between two runs when there is one (PDF p.25, reproducibility).

Owner: Ariel (C)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("compare_runs", ROOT / "scripts" / "compare_runs.py")
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)


def test_identical_files_give_zero_and_a_planted_difference_is_found():
    saved = cr.read(ROOT / "artifacts", "predictions.csv")
    same = cr.compare_predictions(saved, saved).set_index("model")
    assert (same["rows"] == 5840).all() and (same.drop(columns="rows") == 0).all().all()
    changed = saved.copy()
    i = changed.index[changed["model"] == "poisson"][7]
    changed.loc[i, "raw_mean"] += 0.25
    changed.loc[i, "upper95"] += 1
    found = cr.compare_predictions(changed, saved).set_index("model")
    assert found.loc["poisson", "max_raw_mean_diff"] == pytest.approx(0.25)
    assert found["rows_with_endpoint_diff_over_1e-6"].tolist() == [0, 0, 0, 1, 0]


def test_files_with_other_hours_are_refused():
    saved = cr.read(ROOT / "artifacts", "predictions.csv")
    with pytest.raises(SystemExit, match="same hours"):
        cr.compare_predictions(saved.iloc[1:].reset_index(drop=True), saved)
