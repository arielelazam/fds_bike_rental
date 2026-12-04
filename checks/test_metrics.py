"""metrics.py beyond the PDF fixtures in test_numerical.py (tasks 3.6 and 1.6; PDF pp.16, 17, 20, 21).

What these checks establish:
  * the Poisson score equals the textbook formula and stays finite for large counts;
  * residuals by hour always cover 24 hours, with empty hours unavailable (n = 0), not zero;
  * histogram bins are fitted on training counts, every count lands in exactly one bin,
    and the overflow bin takes everything from the training 99th percentile up;
  * TV reproduces the PDF p.20 example and, on the real data, the value found independently
    in notebook 02 (task 1.5);
  * bad input (NaN, length mismatch, impossible counts or means) raises instead of scoring.

Owner: Ariel (C)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

import metrics

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ Poisson probability score


def test_poisson_nll_equals_the_formula():
    y = np.array([0, 3, 12, 40])
    mu = np.array([0.5, 2.5, 15.0, 38.2])
    by_hand = np.mean([m - k * math.log(m) + math.lgamma(k + 1) for k, m in zip(y, mu)])
    assert metrics.poisson_nll(y, mu) == pytest.approx(by_hand, rel=1e-12)


def test_poisson_nll_is_finite_for_large_counts():
    """977 is the largest count in hour.csv; 977! overflows a float, logpmf does not."""
    value = metrics.poisson_nll([977], [900.0])
    assert np.isfinite(value)
    assert value == pytest.approx(-poisson.logpmf(977, 900.0))


@pytest.mark.parametrize("y, mu, msg", [
    ([1.5], [2.0], "integer"),
    ([-1], [2.0], "integer"),
    ([1], [0.0], "> 0"),
    ([1, 2], [2.0], "length"),
])
def test_poisson_nll_refuses_impossible_input(y, mu, msg):
    with pytest.raises(ValueError, match=msg):
        metrics.poisson_nll(y, mu)


# ------------------------------------------------------------------ point scores and intervals


def test_point_scores_refuse_nan_and_mismatched_lengths():
    with pytest.raises(ValueError, match="NaN"):
        metrics.mae([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError, match="length"):
        metrics.rmse([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="empty"):
        metrics.mae([], [])


def test_coverage_keeps_negative_gaussian_bounds_and_both_ends_inclusive():
    y = np.array([0.0, 3.0, 7.0, 10.0])
    lower = np.array([-4.0, 3.0, -1.0, 11.0])     # y[1] on the lower bound; y[0] covered by a negative bound
    upper = np.array([1.0, 6.0, 7.0, 20.0])       # y[2] on the upper bound; y[3] below its interval
    assert metrics.interval_coverage(y, lower, upper) == pytest.approx(3 / 4)
    assert metrics.mean_width(lower, upper) == pytest.approx((5 + 3 + 8 + 9) / 4)


def test_interval_with_lower_above_upper_is_refused():
    with pytest.raises(ValueError, match="lower > upper"):
        metrics.interval_coverage([1.0], [2.0], [1.0])


# ------------------------------------------------------------------ residuals by hour


def test_residuals_by_hour_has_24_rows_and_marks_empty_hours():
    y = np.array([10.0, 12.0, 7.0, 30.0])
    y_hat = np.array([9.0, 15.0, 7.0, 20.0])
    hours = np.array([0, 0, 5, 23])
    r = metrics.residuals_by_hour(y, y_hat, hours)
    assert list(r.columns) == ["hour", "mean_signed_residual", "n"]
    assert list(r["hour"]) == list(range(24))
    assert r.loc[0, "mean_signed_residual"] == pytest.approx(-1.0)        # (+1 - 3) / 2: signed, can cancel
    assert r.loc[23, "mean_signed_residual"] == pytest.approx(10.0)       # positive = under-prediction
    assert r.loc[3, "n"] == 0 and np.isnan(r.loc[3, "mean_signed_residual"])
    assert r["n"].sum() == len(y)


def test_residuals_by_hour_refuses_invalid_hours():
    with pytest.raises(ValueError, match="0-23"):
        metrics.residuals_by_hour([1.0], [1.0], [24])


# ------------------------------------------------------------------ histogram bins and TV


def test_histogram_bins_are_fitted_on_training_and_include_overflow():
    rng = np.random.default_rng(0)
    train = rng.integers(1, 978, size=5000)
    edges = metrics.histogram_bins(train)
    assert len(edges) == 22 and edges[0] == 0.0 and edges[-1] == np.inf
    assert edges[-2] == pytest.approx(np.quantile(train, 0.99))
    np.testing.assert_allclose(np.diff(edges[:-1]), edges[-2] / 20)       # 20 equal-width bins


def test_every_count_lands_in_exactly_one_bin():
    edges = metrics.histogram_bins(np.arange(0, 1000))
    p99 = edges[-2]
    probe = np.array([0, 1, p99 - 1e-9, p99, p99 + 1, 5000])
    k, prop = metrics.bin_proportions(probe, edges)
    expected_k = np.zeros(21, dtype=int)
    expected_k[0] = 2                                    # 0 and 1 land in the first bin [0, w)
    expected_k[19] = 1                                   # just below p99: last regular bin
    expected_k[20] = 3                                   # p99 and above: overflow [p99, +inf)
    np.testing.assert_array_equal(k, expected_k)
    np.testing.assert_allclose(prop, expected_k / len(probe))
    assert k.sum() == len(probe) and prop.sum() == pytest.approx(1.0)

    # Interior boundary: left-closed [edges[5], edges[6])
    k_b, prop_b = metrics.bin_proportions(np.array([edges[5] - 1e-9, edges[5]]), edges)
    expected_b = np.zeros(21, dtype=int)
    expected_b[4] = 1
    expected_b[5] = 1
    np.testing.assert_array_equal(k_b, expected_b)
    np.testing.assert_allclose(prop_b, expected_b / 2)


def test_total_variation_pdf_example():
    p = np.array([0.50, 0.30, 0.20])                     # PDF p.20 illustrative proportions
    q = np.array([0.30, 0.40, 0.30])
    assert metrics.total_variation(p, q) == pytest.approx(0.20)
    assert metrics.total_variation(p, p) == 0.0
    assert metrics.total_variation([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)


def test_total_variation_refuses_non_proportions():
    with pytest.raises(ValueError, match="summing to 1"):
        metrics.total_variation([0.5, 0.4], [0.5, 0.5])


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "hour.csv").is_file(), reason="needs the real hour.csv")
def test_real_data_tv_matches_the_independent_notebook_value():
    """Notebook 02 (task 1.5) computed TV(train, validation) = 0.2846 with p99 = 609 using its own code."""
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(ROOT / config["data_path"])
    ts = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    cnt = pd.Series(raw["cnt"].to_numpy(), index=ts)
    per = {k: cnt[pd.Timestamp(v["start"]):pd.Timestamp(v["end"])] for k, v in config["periods"].items()}
    h = config["count_histogram"]
    edges = metrics.histogram_bins(per["train"], h["n_bins"], h["upper_quantile"])
    _, p = metrics.bin_proportions(per["train"], edges)
    _, q = metrics.bin_proportions(per["validation"], edges)
    assert edges[-2] == 609
    assert metrics.total_variation(p, q) == pytest.approx(0.2846371034086042, rel=1e-12)
