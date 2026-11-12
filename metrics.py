"""Evaluation metrics and distribution comparison (spec §6, §7; PDF pp.16, 17, 20, 21).

Owner: Ariel (C). Tasks 3.6 and 1.6, taken over from Or (A) with his agreement.

Every function is a pure calculation on arrays: no file access, no period logic, no rounding.
Inputs are validated loudly, because a silent NaN or a length mismatch here would become a wrong
score in metrics.csv. "Unavailable" is the caller's business: do not pass empty intervals here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson


def _vector(name: str, values) -> np.ndarray:
    a = np.asarray(values, dtype=float).ravel()
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def _pair(y, y_hat, names=("y", "y_hat")) -> tuple[np.ndarray, np.ndarray]:
    a, b = _vector(names[0], y), _vector(names[1], y_hat)
    if a.shape != b.shape:
        raise ValueError(f"{names[0]} and {names[1]} differ in length: {a.size} vs {b.size}")
    return a, b


# --------------------------------------------------------------------------- point scores (PDF p.16)


def mae(y, y_hat) -> float:
    """Mean absolute error: mean |y - y_hat|, in the units of y (rentals per hour)."""
    a, b = _pair(y, y_hat)
    return float(np.mean(np.abs(a - b)))


def rmse(y, y_hat) -> float:
    """Root mean squared error: sqrt(mean (y - y_hat)^2)."""
    a, b = _pair(y, y_hat)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# --------------------------------------------------------------------------- probability score (PDF p.17 §1)


def poisson_nll(y, mu) -> float:
    """Mean of -log P(Y = y | mu) under Poisson(mu), natural log, via scipy's stable logpmf.
    Never computes y! and never rounds mu. y must be non-negative integers and mu > 0."""
    counts, means = _pair(y, mu, ("y", "mu"))
    if (counts < 0).any() or (counts != np.round(counts)).any():
        raise ValueError("y must be non-negative integer counts")
    if (means <= 0).any():
        raise ValueError("Poisson mean mu must be > 0")
    return float(np.mean(-poisson.logpmf(counts, means)))


# --------------------------------------------------------------------------- intervals (PDF p.17 §2)


def interval_coverage(y, lower, upper) -> float:
    """Share of y with lower <= y <= upper (BOTH bounds inclusive). Uses the endpoints as given,
    including negative Gaussian ones (never clipped here)."""
    a = _vector("y", y)
    lo, hi = _pair(lower, upper, ("lower", "upper"))
    if a.shape != lo.shape:
        raise ValueError(f"y and the interval bounds differ in length: {a.size} vs {lo.size}")
    if (lo > hi).any():
        raise ValueError("an interval has lower > upper")
    return float(np.mean((lo <= a) & (a <= hi)))


def mean_width(lower, upper) -> float:
    """Mean of upper - lower, in the units of the bounds."""
    lo, hi = _pair(lower, upper, ("lower", "upper"))
    if (lo > hi).any():
        raise ValueError("an interval has lower > upper")
    return float(np.mean(hi - lo))


# --------------------------------------------------------------------------- residual pattern (PDF p.21 §2)


def residuals_by_hour(y, y_hat, hours) -> pd.DataFrame:
    """Columns: hour, mean_signed_residual, n. Residual = y - y_hat (positive = under-prediction).
    Always 24 rows (hours 0-23); an hour without observations has n = 0 and an empty (NaN) mean."""
    a, b = _pair(y, y_hat)
    h = np.asarray(hours).ravel()
    if h.shape != a.shape:
        raise ValueError(f"hours and y differ in length: {h.size} vs {a.size}")
    if not np.isin(h, np.arange(24)).all():
        raise ValueError("hours must be integers 0-23")
    stats = pd.Series(a - b).groupby(h.astype(int)).agg(["mean", "size"]).reindex(range(24))
    return pd.DataFrame({
        "hour": np.arange(24),
        "mean_signed_residual": stats["mean"].to_numpy(dtype=float),
        "n": stats["size"].fillna(0).astype(int).to_numpy(),
    })


# --------------------------------------------------------------------------- count distribution (PDF p.20)


def histogram_bins(train_counts, n_bins: int = 20, upper_quantile: float = 0.99) -> np.ndarray:
    """Bin edges fitted on TRAINING counts only (decision 5, config.json → count_histogram):
    `n_bins` equal-width bins from 0 to the training `upper_quantile`, then one overflow bin.
    Returns n_bins + 2 edges, the last being +inf. Bins are left-closed [a, b), so every count,
    including 0 and the maximum, lands in exactly one bin."""
    counts = _vector("train_counts", train_counts)
    if (counts < 0).any():
        raise ValueError("counts must be non-negative")
    upper = float(np.quantile(counts, upper_quantile))
    if upper <= 0:
        raise ValueError("the training upper quantile is 0; equal-width bins are undefined")
    return np.append(np.linspace(0.0, upper, n_bins + 1), np.inf)


def bin_proportions(counts, edges) -> tuple[np.ndarray, np.ndarray]:
    """(bin counts, proportions) of `counts` on fixed `edges` from histogram_bins.
    Proportions are divided by the number of observed hours, so they sum to 1."""
    c = _vector("counts", counts)
    e = np.asarray(edges, dtype=float)
    if (c < e[0]).any():
        raise ValueError("a count is below the first bin edge")
    idx = np.searchsorted(e, c, side="right") - 1          # [a, b): a value equal to an edge goes right
    k = np.bincount(idx, minlength=len(e) - 1)
    return k, k / c.size


def total_variation(p, q) -> float:
    """TV = 0.5 * sum |p_b - q_b| for two proportion vectors on the same bins (each sums to 1)."""
    a, b = _pair(p, q, ("p", "q"))
    for name, v in (("p", a), ("q", b)):
        if (v < 0).any() or not np.isclose(v.sum(), 1.0):
            raise ValueError(f"{name} must be non-negative proportions summing to 1")
    return float(0.5 * np.abs(a - b).sum())
