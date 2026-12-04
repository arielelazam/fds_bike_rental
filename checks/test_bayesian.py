"""Checks for the Bayesian math helpers in models.py (task 3.4), beyond the spec fixture in test_numerical.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import models

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
SYMMETRY_RTOL = 1e-12          # relative to max|S|; PDF p.23 §3: "symmetric within numerical tolerance"


def assert_symmetric_before_symmetrising(Phi, alpha, sigma2, S):
    """models.bayesian_posterior returns (S + Sᵀ)/2, so S == Sᵀ always holds and proves nothing.
    What is checked instead: the raw solve of A S = I is itself symmetric within tolerance, and the returned S
    differs from that raw solve only by rounding, so the symmetrisation corrects noise and hides no real asymmetry."""
    d = Phi.shape[1]
    A = alpha * np.eye(d) + Phi.T @ Phi / sigma2
    S_raw = np.linalg.solve(A, np.eye(d))
    scale = np.abs(S_raw).max()
    assert np.abs(S_raw - S_raw.T).max() <= SYMMETRY_RTOL * scale
    np.testing.assert_allclose(S, S_raw, rtol=0, atol=SYMMETRY_RTOL * scale)


def design(n=200, d=6, seed=0):
    rng = np.random.default_rng(seed)
    Phi = np.column_stack([np.ones(n), rng.normal(size=(n, d - 1))])
    beta = rng.normal(size=d)
    y = Phi @ beta + rng.normal(scale=0.5, size=n)
    return Phi, y


def test_posterior_solves_the_normal_equations():
    Phi, y = design()
    alpha, sigma2 = 0.3, 0.25
    m, S = models.bayesian_posterior(Phi, y, alpha, sigma2)
    A = alpha * np.eye(Phi.shape[1]) + Phi.T @ Phi / sigma2
    np.testing.assert_allclose(A @ m, Phi.T @ y / sigma2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(A @ S, np.eye(Phi.shape[1]), atol=1e-10)
    assert_symmetric_before_symmetrising(Phi, alpha, sigma2, S)
    assert np.all(np.linalg.eigvalsh(S) > 0)                 # a valid covariance


@pytest.mark.skipif(not (ROOT / CONFIG["data_path"]).is_file(), reason="needs the real hour.csv")
def test_posterior_covariance_is_symmetric_before_symmetrising_on_the_real_data():
    """The same check on the real posterior: 11,539 training hours, d = 60 with the intercept, exactly collinear
    inputs, and the frozen alpha and sigma2. Measured: relative asymmetry of the raw solve about 7e-14."""
    import train_evaluate as te

    frozen = json.loads((ROOT / "artifacts" / "config.json").read_text(encoding="utf-8"))
    alpha, sigma2 = frozen["selected"]["bayesian"]["alpha"], frozen["selected"]["bayesian"]["sigma2"]
    tk = te.default_toolkit()
    hourly = tk.load_hourly(ROOT / CONFIG["data_path"])
    targets = pd.DatetimeIndex(hourly.index)
    raw = tk.build_raw_features(hourly, targets)
    train = np.asarray(tk.assign_period(targets, CONFIG["periods"])) == "train"
    X, _ = tk.make_preprocessor(True).fit(raw.loc[train]).transform(raw)
    Phi = np.column_stack([np.ones(int(train.sum())), X[train]])
    y = hourly.loc[targets, CONFIG["target"]].to_numpy(dtype=float)[train]

    m, S = models.bayesian_posterior(Phi, y, alpha, sigma2)
    assert Phi.shape == (11_539, 60)
    assert_symmetric_before_symmetrising(Phi, alpha, sigma2, S)
    assert np.all(np.linalg.eigvalsh(S) > 0)


def test_posterior_mean_tends_to_least_squares_as_prior_weakens():
    Phi, y = design()
    m, _ = models.bayesian_posterior(Phi, y, alpha=1e-10, sigma2=1.0)
    ols, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    np.testing.assert_allclose(m, ols, atol=1e-6)


def test_strong_prior_shrinks_towards_zero():
    Phi, y = design()
    m_weak, _ = models.bayesian_posterior(Phi, y, alpha=0.01, sigma2=1.0)
    m_strong, _ = models.bayesian_posterior(Phi, y, alpha=1e4, sigma2=1.0)
    assert np.linalg.norm(m_strong) < np.linalg.norm(m_weak)


def test_predictive_rows_match_one_at_a_time():
    Phi, y = design()
    sigma2 = 0.25
    m, S = models.bayesian_posterior(Phi, y, 0.3, sigma2)
    rows = Phi[:5]
    mu, var_coef, var_total = models.bayesian_predictive(rows, m, S, sigma2)
    assert mu.shape == var_coef.shape == var_total.shape == (5,)
    for i, phi in enumerate(rows):
        mu_i, vc_i, vt_i = models.bayesian_predictive(phi, m, S, sigma2)
        assert np.ndim(mu_i) == 0
        assert mu[i] == pytest.approx(phi @ m)
        assert var_coef[i] == pytest.approx(phi @ S @ phi)
        assert vc_i == pytest.approx(var_coef[i]) and vt_i == pytest.approx(sigma2 + var_coef[i])
    assert np.all(var_coef > 0) and np.all(var_total > sigma2)


def test_gaussian_interval_z_values_and_negative_bounds_kept():
    mu, var = np.array([1.0, 100.0]), np.array([25.0, 4.0])
    lo80, hi80 = models.gaussian_interval(mu, var, 0.80)
    lo95, hi95 = models.gaussian_interval(mu, var, 0.95)
    np.testing.assert_allclose(hi80 - mu, 1.28155 * np.sqrt(var), rtol=1e-5)
    np.testing.assert_allclose(hi95 - mu, 1.95996 * np.sqrt(var), rtol=1e-5)
    np.testing.assert_allclose(mu - lo95, hi95 - mu)          # symmetric
    assert lo80[0] < 0 and lo95[0] < 0                        # not clipped to 0
    assert lo95[0] < lo80[0] < mu[0] < hi80[0] < hi95[0]


def test_invalid_arguments_fail_clearly():
    Phi, y = design(n=10, d=3)
    with pytest.raises(ValueError, match="alpha and sigma2"):
        models.bayesian_posterior(Phi, y, alpha=0.0, sigma2=1.0)
    with pytest.raises(ValueError, match="Phi must be"):
        models.bayesian_posterior(Phi, y[:-1], alpha=1.0, sigma2=1.0)
    m, S = models.bayesian_posterior(Phi, y, 1.0, 1.0)
    with pytest.raises(ValueError, match="shapes"):
        models.bayesian_predictive(np.ones(4), m, S, 1.0)
    with pytest.raises(ValueError, match="level"):
        models.gaussian_interval(np.ones(1), np.ones(1), 95)
