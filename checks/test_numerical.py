"""Numerical verification fixtures — exact values from spec §7.4.

These fail with NotImplementedError until metrics.py / models.py are implemented.
They are the acceptance tests for tasks M3/M4 in PROJECT_PLAN.md.
"""
import numpy as np
import pytest
from scipy.stats import poisson

import metrics
import models


def test_mae_rmse():
    y, y_hat = [10, 20, 30], [12, 17, 31]
    assert metrics.mae(y, y_hat) == pytest.approx(2.0)
    assert metrics.rmse(y, y_hat) == pytest.approx(np.sqrt(14 / 3))


def test_interval_coverage_inclusive_bounds():
    y = np.array([5.0, 10.0, 20.0])
    lower = np.array([0.0, 10.0, 0.0])   # y[1] sits exactly on the lower bound
    upper = np.array([8.0, 15.0, 10.0])  # y[2] is outside
    assert metrics.interval_coverage(y, lower, upper) == pytest.approx(2 / 3)
    assert metrics.mean_width(lower, upper) == pytest.approx((8 + 5 + 10) / 3)


def test_poisson_interval_matches_scipy():
    mu = np.array([50.0])
    lo80, hi80 = models.poisson_interval(mu, 0.80)
    lo95, hi95 = models.poisson_interval(mu, 0.95)
    assert lo80[0] == poisson.ppf(0.10, 50) and hi80[0] == poisson.ppf(0.90, 50)
    assert lo95[0] == poisson.ppf(0.025, 50) and hi95[0] == poisson.ppf(0.975, 50)


def test_bayesian_posterior_and_predictive():
    Phi = np.array([[1.0, 0.0], [1.0, 1.0]])
    y = np.array([2.0, 4.0])
    m, S = models.bayesian_posterior(Phi, y, alpha=1.0, sigma2=1.0)
    np.testing.assert_allclose(m, [1.6, 1.2], atol=1e-10)
    np.testing.assert_allclose(S, [[0.4, -0.2], [-0.2, 0.6]], atol=1e-10)
    np.testing.assert_allclose(S, S.T, atol=1e-12)

    mu, var_coef, var_total = models.bayesian_predictive(np.array([1.0, 2.0]), m, S, sigma2=1.0)
    assert float(mu) == pytest.approx(4.0)
    assert float(var_coef) == pytest.approx(2.0)
    assert float(var_total) == pytest.approx(3.0)

    lo, hi = models.gaussian_interval(np.array([4.0]), np.array([3.0]), 0.80)
    assert lo[0] == pytest.approx(1.78, abs=0.01)
    assert hi[0] == pytest.approx(6.22, abs=0.01)
