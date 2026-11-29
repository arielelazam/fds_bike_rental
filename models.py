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
import pandas as pd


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
    """Mean cnt per (hour, workingday) on training; fallback = overall training mean.

    Ignores X. The fitted lookup table (hour, workingday, mean, n) is `table_`, the fallback is
    `overall_mean_`. point = raw_mean (never clipped or rounded). No intervals.
    """

    name = "baseline"
    KEYS = ("hour", "workingday")

    def __init__(self):
        self.params: dict = {}

    def _keys(self, calendar) -> pd.MultiIndex:
        if calendar is None:
            raise ValueError("SeasonalBaseline needs calendar with columns hour and workingday")
        return pd.MultiIndex.from_arrays([np.asarray(calendar[k]).astype(int) for k in self.KEYS],
                                         names=list(self.KEYS))

    def fit(self, X, y, calendar=None) -> "SeasonalBaseline":
        y = np.asarray(y, dtype=float)
        by_pair = pd.Series(y, index=self._keys(calendar)).groupby(level=list(self.KEYS))
        self.table_ = pd.DataFrame({"mean": by_pair.mean(), "n": by_pair.size()}).reset_index()
        self.overall_mean_ = float(np.mean(y))
        return self

    def predict(self, X, calendar=None) -> Forecast:
        lookup = self.table_.set_index(list(self.KEYS))["mean"]
        mu = lookup.reindex(self._keys(calendar)).to_numpy(dtype=float)
        mu = np.where(np.isnan(mu), self.overall_mean_, mu)      # pair never seen in training
        return Forecast(raw_mean=mu, point=mu.copy())


class _PenalizedLinear:
    """Shared Ridge/Lasso logic: raw_mean = b + x^T w (kept unclipped), point = max(0, raw_mean)."""

    name = ""

    def __init__(self, alpha: float = 1.0):
        if not alpha > 0:
            raise ValueError(f"{type(self).__name__}: alpha must be positive, got {alpha}")
        self.alpha = float(alpha)
        self.params = {"alpha": self.alpha}

    def _estimator(self):
        raise NotImplementedError

    def fit(self, X, y, calendar=None):
        self.model_ = self._estimator().fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        self.coef_ = self.model_.coef_
        self.intercept_ = float(self.model_.intercept_)
        return self

    def predict(self, X, calendar=None) -> Forecast:
        mu = self.model_.predict(np.asarray(X, dtype=float))
        return Forecast(raw_mean=mu, point=np.maximum(mu, 0.0))

    def coefficient_table(self, feature_names) -> pd.DataFrame:
        """(feature, coefficient) with the intercept as the first row, for the report and screen 4."""
        if len(feature_names) != len(self.coef_):
            raise ValueError(f"{len(feature_names)} names for {len(self.coef_)} coefficients")
        return pd.DataFrame({"feature": ["(intercept)", *feature_names],
                             "coefficient": [self.intercept_, *self.coef_]})


class RidgeModel(_PenalizedLinear):
    """sklearn Ridge, point = max(0, mu). No intervals."""

    name = "ridge"

    def _estimator(self):
        from sklearn.linear_model import Ridge

        return Ridge(alpha=self.alpha)


class LassoModel(_PenalizedLinear):
    """sklearn Lasso, point = max(0, mu). No intervals. Exposes its coefficients (coef_, coefficient_table)."""

    name = "lasso"
    MAX_ITER = 100_000

    def _estimator(self):
        from sklearn.linear_model import Lasso

        return Lasso(alpha=self.alpha, max_iter=self.MAX_ITER)


class PoissonModel:
    """sklearn PoissonRegressor (L2), mu = exp(b + x^T w). point = raw_mean = mu (not rounded).
    Intervals from scipy.stats.poisson.ppf, treating mu as fixed.

    Solver: Newton with a Cholesky step and a tight tolerance. With alpha > 0 the objective is strictly
    convex, so it has one minimiser, and this solver reaches it in a few iterations. The default lbfgs with
    tol=1e-4 stops short of it at a point that depends on the floating-point summation order: refitting the
    real training rows in another order moved validation mu by up to 0.025 (another machine: 0.0295, #78
    review). With this solver the same test moves mu by about 3e-12, as for Ridge."""

    name = "poisson"
    MAX_ITER = 10_000
    SOLVER = "newton-cholesky"
    TOL = 1e-10

    def __init__(self, alpha: float = 1.0):
        if not alpha > 0:
            raise ValueError(f"PoissonModel: alpha must be positive, got {alpha}")
        self.alpha = float(alpha)
        self.params = {"alpha": self.alpha}

    def fit(self, X, y, calendar=None) -> "PoissonModel":
        from sklearn.linear_model import PoissonRegressor

        self.model_ = PoissonRegressor(alpha=self.alpha, solver=self.SOLVER, tol=self.TOL,
                                       max_iter=self.MAX_ITER).fit(
            np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        self.coef_ = self.model_.coef_
        self.intercept_ = float(self.model_.intercept_)
        return self

    def predict(self, X, calendar=None) -> Forecast:
        mu = self.model_.predict(np.asarray(X, dtype=float))
        lower80, upper80 = poisson_interval(mu, 0.80)
        lower95, upper95 = poisson_interval(mu, 0.95)
        return Forecast(raw_mean=mu, point=mu.copy(), lower80=lower80, upper80=upper80,
                        lower95=lower95, upper95=upper95)


class BayesianLinearRegression:
    """Conjugate Gaussian prior N(0, alpha^-1 I), noise sigma^2.
    Adds an intercept column of ones to X, then uses the two functions below.

    The prior covers every coefficient, the intercept included (SPEC §5.4). Frozen state: alpha,
    sigma2, m_ (posterior mean, intercept first) and S_ (posterior covariance).
    point = max(0, mu_*); the intervals use the raw mu_* and keep negative bounds.
    """

    name = "bayesian"

    def __init__(self, alpha: float = 1.0, sigma2: float = 1.0):
        if not (alpha > 0 and sigma2 > 0):
            raise ValueError(f"BayesianLinearRegression: alpha and sigma2 must be positive, got {alpha}, {sigma2}")
        self.alpha, self.sigma2 = float(alpha), float(sigma2)
        self.params = {"alpha": self.alpha, "sigma2": self.sigma2}

    @staticmethod
    def design(X) -> np.ndarray:
        """Phi = [1, X]: the intercept column first."""
        X = np.asarray(X, dtype=float)
        return np.column_stack([np.ones(len(X)), X])

    def fit(self, X, y, calendar=None) -> "BayesianLinearRegression":
        self.m_, self.S_ = bayesian_posterior(self.design(X), y, self.alpha, self.sigma2)
        return self

    def predict(self, X, calendar=None) -> Forecast:
        mu, var_coef, var_total = bayesian_predictive(self.design(X), self.m_, self.S_, self.sigma2)
        lower80, upper80 = gaussian_interval(mu, var_total, 0.80)
        lower95, upper95 = gaussian_interval(mu, var_total, 0.95)
        return Forecast(raw_mean=mu, point=np.maximum(mu, 0.0),
                        lower80=lower80, upper80=upper80, lower95=lower95, upper95=upper95,
                        var_noise=np.full(len(mu), self.sigma2), var_coef=var_coef, var_total=var_total)

    def coefficient_table(self, feature_names) -> pd.DataFrame:
        """(feature, posterior_mean, posterior_sd) with the intercept first, for the report and screen 2."""
        if len(feature_names) + 1 != len(self.m_):
            raise ValueError(f"{len(feature_names)} names for {len(self.m_) - 1} coefficients plus the intercept")
        return pd.DataFrame({"feature": ["(intercept)", *feature_names], "posterior_mean": self.m_,
                             "posterior_sd": np.sqrt(np.diag(self.S_))})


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
    from scipy.stats import poisson

    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level}")
    # round: (1 - 0.8) / 2 is 0.09999999999999998 in floating point, and the quantile must be at exactly 0.10
    lo, hi = round((1 - level) / 2, 12), round((1 + level) / 2, 12)
    mu = np.asarray(mu, dtype=float)
    return poisson.ppf(lo, mu), poisson.ppf(hi, mu)


def gaussian_interval(mu: np.ndarray, var_total: np.ndarray, level: float):
    """mu ± z * sqrt(var_total), z = 1.28155 (80%) / 1.95996 (95%). No clipping."""
    from scipy.stats import norm

    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1); got {level}")
    z = norm.ppf((1 + level) / 2)            # 0.80 -> 1.281552, 0.95 -> 1.959964
    mu = np.asarray(mu, dtype=float)
    half = z * np.sqrt(np.asarray(var_total, dtype=float))
    return mu - half, mu + half              # negative lower bounds are kept as they are
