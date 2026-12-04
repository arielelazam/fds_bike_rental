"""Numerical verification fixtures — exact values from spec §7.4.

These fail with NotImplementedError until metrics.py / models.py are implemented.
They are the acceptance tests for tasks M3/M4 in PROJECT_PLAN.md.
"""
import math

import numpy as np
import pytest
from scipy.stats import poisson

import metrics
import models


def _independent_poisson_cdf(q: int, mu: float) -> float:
    """Direct sum of Poisson PMF P(Y <= q) = sum_{k=0}^q exp(-mu) mu^k / k! using stdlib math only."""
    if q < 0:
        return 0.0
    log_mu = math.log(mu)
    return sum(math.exp(-mu + k * log_mu - math.lgamma(k + 1)) for k in range(q + 1))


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
    """Verify Poisson quantiles independently against the discrete CDF definition F(q) >= p and F(q-1) < p
    (PDF p.23 §3), across small and large means, as well as against scipy.stats.poisson.ppf."""
    mus = np.array([0.5, 5.0, 50.0, 681.0])
    lo80, hi80 = models.poisson_interval(mus, 0.80)
    lo95, hi95 = models.poisson_interval(mus, 0.95)
    assert ((0 <= lo95) & (lo95 <= lo80) & (lo80 <= hi80) & (hi80 <= hi95)).all()
    for i, mu in enumerate(mus):
        for p, q in ((0.10, lo80[i]), (0.90, hi80[i]), (0.025, lo95[i]), (0.975, hi95[i])):
            assert q == int(q) and q >= 0
            q_int = int(q)
            assert _independent_poisson_cdf(q_int, float(mu)) >= p - 1e-12
            if q_int > 0:
                assert _independent_poisson_cdf(q_int - 1, float(mu)) < p
            assert q == poisson.ppf(p, mu)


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
