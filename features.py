"""Calendar + historical features, imputation, encoding and scaling (spec §4).

Owner: Member A

Contract:
    build_raw_features(hourly, targets) -> pd.DataFrame
        One row per target timestamp with, for each of the 7 history features:
            <name>               raw value (NaN if missing — before imputation)
            <name>__source       exact source timestamp (or "start..end" for the 24h mean)
            <name>__missing      bool
        plus calendar columns: hour, weekday (Sunday=0), month, holiday, workingday.
        Historical values are looked up by EXACT timestamp (t - k hours), never by
        row position / shift(). Values at or after t are never read.

    Preprocessor.fit(train_raw) / .transform(raw) -> (X: np.ndarray, feature_names: list[str])
        Fitted on training rows only: medians, one-hot categories, mean/std.
        Column order is fixed and readable (e.g. "hour=08", "previous_day_count").
        .save(path) / Preprocessor.load(path) for freezing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY_FEATURES = (
    "previous_hour_count",
    "previous_day_count",
    "previous_week_count",
    "previous_24_hour_mean",
    "previous_hour_temp",
    "previous_hour_hum",
    "previous_hour_windspeed",
)
CALENDAR_CATEGORICAL = ("hour", "weekday", "month")
CALENDAR_BINARY = ("holiday", "workingday")


def build_raw_features(hourly: pd.DataFrame, targets: pd.DatetimeIndex) -> pd.DataFrame:
    raise NotImplementedError


class Preprocessor:
    """Median imputation + missing flags + one-hot + standardization (train-only fit)."""

    def __init__(self, use_history: bool = True):
        # use_history=False -> "Calendar only" variant for the Ridge history experiment
        self.use_history = use_history

    def fit(self, train_raw: pd.DataFrame) -> "Preprocessor":
        raise NotImplementedError

    def transform(self, raw: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        raise NotImplementedError

    def save(self, path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path) -> "Preprocessor":
        raise NotImplementedError
