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

# name -> (source column, lag in hours). previous_24_hour_mean is handled separately.
LAG_FEATURES = {
    "previous_hour_count": ("cnt", 1),
    "previous_day_count": ("cnt", 24),
    "previous_week_count": ("cnt", 168),
    "previous_hour_temp": ("temp", 1),
    "previous_hour_hum": ("hum", 1),
    "previous_hour_windspeed": ("windspeed", 1),
}
MEAN_WINDOW_HOURS = 24
TIME_FORMAT = "%Y-%m-%d %H:%M"


def _format(ts: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(ts.strftime(TIME_FORMAT), dtype=object)


def calendar_features(hourly: pd.DataFrame, targets: pd.DatetimeIndex) -> pd.DataFrame:
    """hour / weekday (Sunday=0) / month from the target timestamp; holiday / workingday from its row."""
    flags = hourly[list(CALENDAR_BINARY)].reindex(targets)
    return pd.DataFrame({
        "hour": targets.hour,
        "weekday": (targets.dayofweek + 1) % 7,          # pandas Monday=0 -> UCI Sunday=0
        "month": targets.month,
        "holiday": flags["holiday"].to_numpy(),
        "workingday": flags["workingday"].to_numpy(),
    }, index=targets)


def previous_24_hour_mean(cnt: pd.Series, targets: pd.DatetimeIndex) -> np.ndarray:
    """Mean of cnt at exactly t-24h ... t-1h; NaN unless all 24 timestamps are present.

    cnt is laid on a continuous hourly calendar (absent hours become NaN), so the
    24-value window is 24 clock hours, never 24 file rows.
    """
    if cnt.empty:
        return np.full(len(targets), np.nan)
    calendar = pd.date_range(cnt.index.min(), cnt.index.max(), freq="h")
    on_calendar = cnt.astype(float).reindex(calendar)
    ending_at = on_calendar.rolling(MEAN_WINDOW_HOURS, min_periods=MEAN_WINDOW_HOURS).mean()
    return ending_at.reindex(targets - pd.Timedelta(hours=1)).to_numpy(dtype=float)


def build_raw_features(hourly: pd.DataFrame, targets: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar + 7 history features (value, __source, __missing) for each target hour.

    Every history value is read by exact timestamp lookup (reindex on t - k hours) and
    only from hours strictly before t.
    """
    targets = pd.DatetimeIndex(targets, name="timestamp")
    out = calendar_features(hourly, targets)
    for name in HISTORY_FEATURES:
        if name == "previous_24_hour_mean":
            values = previous_24_hour_mean(hourly["cnt"], targets)
            source = np.char.add(np.char.add(
                _format(targets - pd.Timedelta(hours=MEAN_WINDOW_HOURS)).astype(str), ".."),
                _format(targets - pd.Timedelta(hours=1)).astype(str)).astype(object)
        else:
            column, lag = LAG_FEATURES[name]
            source_ts = targets - pd.Timedelta(hours=lag)
            values = hourly[column].reindex(source_ts).to_numpy(dtype=float)
            source = _format(source_ts)
        out[name] = values
        out[f"{name}__source"] = source
        out[f"{name}__missing"] = np.isnan(values)
    return out


def _category_name(column: str, value: int) -> str:
    return f"{column}={value:02d}" if column in ("hour", "month") else f"{column}={value}"


class Preprocessor:
    """Median imputation + missing flags + one-hot + standardization (train-only fit).

    Column order (fixed, readable):
        hour=00..23, weekday=0..6, month=01..12      one-hot of the categories seen in training
        holiday, workingday                          0/1, not scaled
        7 history features                           training-median imputed, then standardized
        7 <name>__missing flags                      0/1, not scaled
    With use_history=False ("Calendar only") the last two groups are left out.

    Rules (config.json -> preprocessing):
        * zero std: a numeric column with training std == 0 is centred only (std := 1)
        * unknown category: a value not seen in training gets all-zero one-hot columns
    """

    def __init__(self, use_history: bool = True):
        # use_history=False -> "Calendar only" variant for the Ridge history experiment
        self.use_history = use_history

    # ---- fit -------------------------------------------------------------------------------
    def fit(self, train_raw: pd.DataFrame) -> "Preprocessor":
        self.categories_ = {c: sorted(int(v) for v in pd.unique(train_raw[c].dropna()))
                            for c in CALENDAR_CATEGORICAL}
        self.medians_, self.means_, self.stds_ = {}, {}, {}
        if self.use_history:
            for name in HISTORY_FEATURES:
                values = train_raw[name].astype(float)
                if values.notna().sum() == 0:
                    raise ValueError(f"{name}: no observed training value to take a median from")
                median = float(values.median())
                filled = values.fillna(median)
                std = float(filled.std(ddof=0))
                self.medians_[name] = median
                self.means_[name] = float(filled.mean())
                self.stds_[name] = std if std > 0 else 1.0
        self.feature_names_ = self._names()
        return self

    def _names(self) -> list[str]:
        names = [_category_name(c, v) for c in CALENDAR_CATEGORICAL for v in self.categories_[c]]
        names += list(CALENDAR_BINARY)
        if self.use_history:
            names += list(HISTORY_FEATURES) + [f"{n}__missing" for n in HISTORY_FEATURES]
        return names

    # ---- transform -------------------------------------------------------------------------
    def transform(self, raw: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("Preprocessor.transform called before fit")
        blocks = []
        for c in CALENDAR_CATEGORICAL:
            values = raw[c].to_numpy()
            blocks.append(np.column_stack([values == v for v in self.categories_[c]]).astype(float))
        binary = raw[list(CALENDAR_BINARY)]
        if binary.isna().any().any():
            raise ValueError("holiday/workingday missing for some target hours (target not in the data)")
        blocks.append(binary.to_numpy(dtype=float))
        if self.use_history:
            filled, flags = self.impute(raw)
            scaled = [(filled[n] - self.means_[n]) / self.stds_[n] for n in HISTORY_FEATURES]
            blocks.append(np.column_stack(scaled))
            blocks.append(flags.to_numpy(dtype=float))
        X = np.hstack(blocks)
        return X, list(self.feature_names_)

    def impute(self, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(history values after training-median imputation, missing flags) — unscaled, for display."""
        values = raw[list(HISTORY_FEATURES)].astype(float)
        flags = values.isna()
        for n in HISTORY_FEATURES:
            column = f"{n}__missing"
            if column in raw:
                flags[n] = flags[n] | raw[column].astype(bool)
        filled = values.mask(flags).fillna(self.medians_)
        flags.columns = [f"{n}__missing" for n in HISTORY_FEATURES]
        return filled, flags

    # ---- freezing --------------------------------------------------------------------------
    def save(self, path) -> None:
        import joblib

        joblib.dump(self, path)

    @classmethod
    def load(cls, path) -> "Preprocessor":
        import joblib

        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} does not hold a {cls.__name__}")
        return obj
