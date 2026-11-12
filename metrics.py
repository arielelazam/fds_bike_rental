"""Evaluation metrics and distribution comparison (spec §6, §7).

Owner: Member A
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y, y_hat) -> float:
    raise NotImplementedError


def rmse(y, y_hat) -> float:
    raise NotImplementedError


def poisson_nll(y, mu) -> float:
    """Mean of -scipy.stats.poisson.logpmf(y, mu). Never compute y! directly."""
    raise NotImplementedError


def interval_coverage(y, lower, upper) -> float:
    """Share of y with lower <= y <= upper (bounds inclusive)."""
    raise NotImplementedError


def mean_width(lower, upper) -> float:
    raise NotImplementedError


def residuals_by_hour(y, y_hat, hours) -> pd.DataFrame:
    """Columns: hour, mean_signed_residual, n. Residual = y - y_hat."""
    raise NotImplementedError


def histogram_bins(train_counts) -> np.ndarray:
    """Bin edges from TRAINING counts only, with a final overflow bin."""
    raise NotImplementedError


def total_variation(p, q) -> float:
    """TV = 0.5 * sum |p_b - q_b|."""
    raise NotImplementedError
