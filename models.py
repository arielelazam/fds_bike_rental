"""The five forecasting models (spec §5).

Owner: Member B

Common contract — every model implements:
    fit(X, y, calendar=None) -> self
        X: np.ndarray from features.Preprocessor (ignored by SeasonalBaseline)
        calendar: DataFrame with hour/workingday (used only by SeasonalBaseline)
    predict(X, calendar=None) -> Forecast
    name: str, params: dict

Point forecasts are never rounded. Clipping to 0 applies to `point` only;
`raw_mean` keeps the unclipped value. Intervals keep negative bounds as-is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Forecast:
    raw_mean: np.ndarray                  # unclipped model mean (mu / mu_*)
    point: np.ndarray                     # scored point forecast (clipped where required)
    lower80: np.ndarray | None = None     # None -> "Unavailable"
    upper80: np.ndarray | None = None
    lower95: np.ndarray | None = None
    upper95: np.ndarray | None = None
    var_noise: np.ndarray | None = None   # Bayesian only: sigma^2
    var_coef: np.ndarray | None = None    # Bayesian only: phi^T S phi
    var_total: np.ndarray | None = None   # Bayesian only: v_*


class SeasonalBaseline:
    """Mean cnt per (hour, workingday) on training; fallback = overall training mean."""


class RidgeModel:
    """sklearn Ridge, point = max(0, mu). No intervals."""


class LassoModel:
    """sklearn Lasso, point = max(0, mu). No intervals. Exposes coefficient path."""


class PoissonModel:
    """sklearn PoissonRegressor (L2). Intervals from scipy.stats.poisson.ppf."""


class BayesianLinearRegression:
    """Conjugate Gaussian prior N(0, alpha^-1 I), noise sigma^2.
    Adds an intercept column of ones to X, then uses the two functions below."""


# ---- Pure math helpers (unit-tested in checks/test_numerical.py) ----

def bayesian_posterior(Phi: np.ndarray, y: np.ndarray, alpha: float, sigma2: float):
    """Return (m, S). A = alpha*I + Phi^T Phi / sigma2; solve A m = Phi^T y / sigma2
    and A S = I with np.linalg.solve — no explicit inverse."""
    Phi = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if Phi.ndim != 2 or Phi.shape[0] != y.shape[0]:
        raise ValueError(f"Phi must be (n, d) with n = len(y); got {Phi.shape} and {y.shape}")
    if not (alpha > 0 and sigma2 > 0):
        raise ValueError(f"alpha and sigma2 must be > 0; got alpha={alpha}, sigma2={sigma2}")
    d = Phi.shape[1]
    A = alpha * np.eye(d) + (Phi.T @ Phi) / sigma2
    m = np.linalg.solve(A, (Phi.T @ y) / sigma2)
    S = np.linalg.solve(A, np.eye(d))
    S = (S + S.T) / 2.0          # A is symmetric, so S is too; remove rounding asymmetry
    return m, S


def bayesian_predictive(phi: np.ndarray, m: np.ndarray, S: np.ndarray, sigma2: float):
    """Return (mu_star, var_coef, var_total) with var_coef = phi^T S phi,
    var_total = sigma2 + var_coef. phi may be 1-D (one row) or 2-D (rows)."""
    phi = np.asarray(phi, dtype=float)
    m = np.asarray(m, dtype=float)
    S = np.asarray(S, dtype=float)
    if phi.shape[-1] != m.shape[0] or S.shape != (m.shape[0], m.shape[0]):
        raise ValueError(f"shapes do not match: phi {phi.shape}, m {m.shape}, S {S.shape}")
    mu_star = phi @ m
    var_coef = np.einsum("...i,ij,...j->...", phi, S, phi)   # row-wise phi^T S phi
    var_total = sigma2 + var_coef
    return mu_star, var_coef, var_total


def poisson_interval(mu: np.ndarray, level: float):
    """Central interval from scipy.stats.poisson.ppf at (1-level)/2 and (1+level)/2."""
    raise NotImplementedError


def gaussian_interval(mu: np.ndarray, var_total: np.ndarray, level: float):
    """mu ± z * sqrt(var_total), z = 1.28155 (80%) / 1.95996 (95%). No clipping."""
    from scipy.stats import norm

    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1); got {level}")
    z = norm.ppf((1 + level) / 2)            # 0.80 -> 1.281552, 0.95 -> 1.959964
    mu = np.asarray(mu, dtype=float)
    half = z * np.sqrt(np.asarray(var_total, dtype=float))
    return mu - half, mu + half              # negative lower bounds are kept as they are
