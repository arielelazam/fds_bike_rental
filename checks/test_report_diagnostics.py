"""Checks for scripts/report_diagnostics.py (reproducible secondary diagnostics for Chapter 3)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import report_diagnostics as rd  # noqa: E402

REAL_ARTIFACTS = ROOT / "artifacts"


def _synthetic_predictions() -> tuple[pd.DataFrame, dict]:
    rows = [
        # validation period (2 hours)
        ("2012-05-01 00:00:00", "validation", "poisson", 10.0, 10.0, 12.0, 2.0, 2.0, 6.0, 14.0, 4.0, 17.0, np.nan, np.nan, np.nan),
        ("2012-05-01 01:00:00", "validation", "poisson", 20.0, 20.0, 16.0, -4.0, 4.0, 14.0, 26.0, 12.0, 29.0, np.nan, np.nan, np.nan),
        ("2012-05-01 00:00:00", "validation", "bayesian", 10.0, 10.0, 12.0, 2.0, 2.0, 5.0, 15.0, 2.0, 18.0, 4.0, 1.0, 5.0),
        ("2012-05-01 01:00:00", "validation", "bayesian", 20.0, 20.0, 16.0, -4.0, 4.0, 15.0, 25.0, 12.0, 28.0, 4.0, 1.0, 5.0),
        # test period (3 hours)
        ("2012-08-01 00:00:00", "test", "ridge", -3.0, 0.0, 5.0, 5.0, 5.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan),
        ("2012-08-01 01:00:00", "test", "ridge", 15.0, 15.0, 10.0, -5.0, 5.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan),
        ("2012-08-01 02:00:00", "test", "ridge", 20.0, 20.0, 22.0, 2.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan),
        ("2012-08-01 00:00:00", "test", "poisson", 1200.0, 1200.0, 600.0, -600.0, 600.0, 1150.0, 1250.0, 1130.0, 1270.0, np.nan, np.nan, np.nan),
        ("2012-08-01 01:00:00", "test", "poisson", 1500.0, 1500.0, 900.0, -600.0, 600.0, 1450.0, 1550.0, 1420.0, 1580.0, np.nan, np.nan, np.nan),
        ("2012-08-01 02:00:00", "test", "poisson", 100.0, 100.0, 110.0, 10.0, 10.0, 87.0, 113.0, 81.0, 120.0, np.nan, np.nan, np.nan),
        ("2012-08-01 00:00:00", "test", "bayesian", -2.0, 0.0, 4.0, 4.0, 4.0, -10.0, 6.0, -15.0, 11.0, 4.0, 1.0, 5.0),
        ("2012-08-01 01:00:00", "test", "bayesian", 5.0, 5.0, 8.0, 3.0, 3.0, 1.0, 9.0, -2.0, 12.0, 4.0, 0.5, 4.5),
        ("2012-08-01 02:00:00", "test", "bayesian", 30.0, 30.0, 30.0, 0.0, 0.0, 22.0, 38.0, 18.0, 42.0, 4.0, 2.0, 6.0),
    ]
    cols = [
        "timestamp", "period", "model", "raw_mean", "point", "actual", "signed_error", "abs_error",
        "lower80", "upper80", "lower95", "upper95", "var_noise", "var_coef", "var_total",
    ]
    return pd.DataFrame(rows, columns=cols), {"bayesian_sigma2_estimate": {"value": 4.0}}


def test_pearson_dispersion_exact_and_validation():
    # ((12 - 10)^2 / 10 + (16 - 20)^2 / 20) / 2 = (0.4 + 0.8) / 2 = 0.6
    assert rd.pearson_dispersion([12.0, 16.0], [10.0, 20.0]) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        rd.pearson_dispersion([1.0], [0.0])
    with pytest.raises(ValueError):
        rd.pearson_dispersion([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        rd.pearson_dispersion([np.nan], [1.0])


def test_bayesian_variance_ratio_exact_and_validation():
    # residuals = [2, -4], mean = -1, var(ddof=0) = ((3)^2 + (-3)^2) / 2 = 9.0, ratio = 9.0 / 4.0 = 2.25
    res_var, ratio = rd.bayesian_variance_ratio([12.0, 16.0], [10.0, 20.0], sigma2_train=4.0)
    assert res_var == pytest.approx(9.0)
    assert ratio == pytest.approx(2.25)
    with pytest.raises(ValueError):
        rd.bayesian_variance_ratio([1.0], [1.0], sigma2_train=0.0)


def test_period_separation_validation_and_test_never_mix():
    pred, cfg = _synthetic_predictions()
    before = rd.dispersion_summary(pred, cfg).set_index("period")
    mutated = pred.copy()
    mutated.loc[mutated["period"] == "test", "actual"] = 9999.0
    after = rd.dispersion_summary(mutated, cfg).set_index("period")
    # Validation metrics must be bit-for-bit identical when test rows change.
    assert after.loc["validation", "poisson_pearson_dispersion"] == before.loc["validation", "poisson_pearson_dispersion"]
    assert after.loc["validation", "bayesian_var_ratio"] == before.loc["validation", "bayesian_var_ratio"]
    assert after.loc["test", "poisson_pearson_dispersion"] != before.loc["test", "poisson_pearson_dispersion"]


def test_clipping_and_bounds_counts_negative_only_and_handles_unavailable():
    pred, _ = _synthetic_predictions()
    out = rd.clipping_and_bounds_summary(pred, period="test").set_index("model")
    assert out.loc["ridge", "n_negative_raw_mean"] == 1
    assert out.loc["ridge", "n_negative_lower80"] == 0
    assert out.loc["ridge", "n_negative_lower95"] == 0
    assert out.loc["bayesian", "n_negative_raw_mean"] == 1
    assert out.loc["bayesian", "n_negative_lower80"] == 1
    assert out.loc["bayesian", "n_negative_lower95"] == 2
    assert out.loc["poisson", "n_negative_raw_mean"] == 0


def test_poisson_tail_summary_counts_and_deterministic_tie_order():
    pred, _ = _synthetic_predictions()
    tail = rd.poisson_tail_summary(pred, period="test", top_n=2)
    assert tail["max_mu"] == pytest.approx(1500.0)
    assert tail["n_mu_gt_1000"] == 2
    assert tail["n_abs_error_gt_500"] == 2
    # Tied abs_error=600 must keep earlier timestamp first.
    assert list(tail["top_errors"]["timestamp"]) == ["2012-08-01 00:00:00", "2012-08-01 01:00:00"]


def test_real_artifacts_diagnostics_match_report_values():
    pred, cfg = rd.load_saved_inputs(REAL_ARTIFACTS)
    disp = rd.dispersion_summary(pred, cfg).set_index("period")
    assert disp.loc["validation", "n_hours"] == 2208
    assert disp.loc["test", "n_hours"] == 3632
    assert disp.loc["validation", "poisson_pearson_dispersion"] == pytest.approx(37.66, abs=0.01)
    assert disp.loc["test", "poisson_pearson_dispersion"] == pytest.approx(42.40, abs=0.01)
    assert disp.loc["validation", "bayesian_var_ratio"] == pytest.approx(2.255, abs=0.001)
    assert disp.loc["test", "bayesian_var_ratio"] == pytest.approx(2.293, abs=0.001)

    clip = rd.clipping_and_bounds_summary(pred, period="test").set_index("model")
    assert clip.loc["ridge", "n_negative_raw_mean"] == 160
    assert clip.loc["bayesian", "n_negative_raw_mean"] == 160
    assert clip.loc["lasso", "n_negative_raw_mean"] == 161
    assert clip.loc["bayesian", "n_negative_lower80"] == 878
    assert clip.loc["bayesian", "n_negative_lower95"] == 1097

    # Note: these checks pin the committed artifacts/predictions.csv; Poisson raw_mean can drift
    # by up to ~0.03 across machines on a fresh regeneration, so max_mu uses abs=0.05.
    tail = rd.poisson_tail_summary(pred, period="test", top_n=3)
    assert tail["n_mu_gt_1000"] == 207
    assert tail["n_abs_error_gt_500"] == 109
    assert tail["max_mu"] == pytest.approx(2531.5008, abs=0.05)
    assert tail["top_errors"].iloc[0]["timestamp"] == "2012-09-11 18:00:00"

    bvar = rd.bayesian_variance_decomposition(pred, period="test")
    assert bvar["max_coef_share_pct"] == pytest.approx(2.64, abs=0.01)

    rval = rd.ridge_hourly_diagnostics(pred, period="validation").set_index("hour")
    assert rval.loc[7, "mean_residual"] == pytest.approx(64.69, abs=0.01)
    assert rval.loc[8, "mean_residual"] == pytest.approx(41.64, abs=0.01)
    assert rval.loc[9, "mean_residual"] == pytest.approx(-38.44, abs=0.01)
    assert rval.loc[17, "mean_residual"] == pytest.approx(65.23, abs=0.01)
    assert rval.loc[18, "mean_residual"] == pytest.approx(0.54, abs=0.01)
    assert rval.loc[19, "mean_residual"] == pytest.approx(-22.66, abs=0.01)

    rtest = rd.ridge_hourly_diagnostics(pred, period="test").set_index("hour")
    assert rtest.loc[17, "mae"] == pytest.approx(141.23, abs=0.01)
    assert rtest.loc[9, "mae"] == pytest.approx(122.33, abs=0.01)


def test_ridge_hourly_diagnostics_synthetic_and_period_isolation():
    pred, _ = _synthetic_predictions()
    out = rd.ridge_hourly_diagnostics(pred, period="test").set_index("hour")
    assert len(out) == 24
    assert out.loc[0, "mean_residual"] == pytest.approx(5.0)
    assert out.loc[1, "mean_residual"] == pytest.approx(-5.0)
    assert out.loc[1, "mae"] == pytest.approx(5.0)
    assert out.loc[5, "n"] == 0


def _dir_hashes(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def test_cli_runs_cleanly_without_modifying_artifacts(capsys):
    before = _dir_hashes(REAL_ARTIFACTS)
    rc = rd.main(["--artifacts", str(REAL_ARTIFACTS)])
    captured = capsys.readouterr()
    after = _dir_hashes(REAL_ARTIFACTS)
    assert rc == 0
    assert after == before
    assert "poisson_pearson_dispersion" in captured.out
    assert "bayesian_var_ratio" in captured.out
    assert "2012-09-11 18:00:00" in captured.out
