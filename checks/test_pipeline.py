"""Offline pipeline skeleton (task 4.1, with the search of 4.2; PDF pp.5, 13, 22, 23 §2).

The real data/features/models/metrics functions are still being written, so these checks run the
pipeline end to end on small stand-ins that follow the same contracts. What they establish:
  * every result file is written with the agreed schema (PROJECT_PLAN.md §2);
  * the preprocessor and every candidate are fitted on TRAINING rows only;
  * the frozen config is on disk before the test replay starts;
  * changing test-period outcomes does not change any validation-based choice;
  * prediction rows carry the recorded outcome and signed error = actual - point;
  * the output loads in the dashboard without schema errors.

Owner: Ariel (C)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson
from sklearn.linear_model import Ridge
from streamlit.testing.v1 import AppTest

import metrics
import models
import train_evaluate as te
from models import Forecast

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
FIT_LOG: dict[str, list] = {"preprocessor": [], "models": []}


# ------------------------------------------------------------------ stand-ins following the contracts


def synthetic_hourly(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h", name="timestamp")
    ts = ts[rng.random(len(ts)) > 0.01]                       # ~1% missing hours, like hour.csv
    hr = ts.hour.to_numpy()
    workingday = (ts.dayofweek < 5).astype(int)
    shape = 40 + 180 * np.exp(-((hr - 8) ** 2) / 4) * workingday + 220 * np.exp(-((hr - 17) ** 2) / 6)
    return pd.DataFrame({"cnt": rng.poisson(shape), "hr": hr, "workingday": workingday}, index=ts)


def assign_period(index, periods):
    out = np.full(len(index), "outside", dtype=object)
    for name, b in periods.items():
        out[(index >= pd.Timestamp(b["start"])) & (index <= pd.Timestamp(b["end"]))] = name
    return out


def build_raw_features(hourly, targets):
    """Calendar + one history feature by EXACT timestamp lookup (t - 1h), NaN when absent."""
    prev = hourly["cnt"].reindex(targets - pd.Timedelta(hours=1)).to_numpy(dtype=float)
    return pd.DataFrame({"hour": targets.hour, "workingday": hourly.loc[targets, "workingday"].to_numpy(),
                         "previous_hour_count": prev, "previous_hour_count__missing": np.isnan(prev)},
                        index=targets)


class StandInPreprocessor:
    def __init__(self, use_history=True):
        self.use_history = use_history

    def fit(self, train_raw):
        FIT_LOG["preprocessor"].append(pd.DatetimeIndex(train_raw.index))
        self.median = float(np.nanmedian(train_raw["previous_hour_count"]))
        self.mean = float(np.nanmean(train_raw["previous_hour_count"]))
        self.std = float(np.nanstd(train_raw["previous_hour_count"])) or 1.0
        # the attributes features.Preprocessor exposes, which models/preprocessing.json is written from
        self.categories_ = {"hour": list(range(24))}
        self.medians_ = {"previous_hour_count": self.median} if self.use_history else {}
        self.means_ = {"previous_hour_count": self.mean} if self.use_history else {}
        self.stds_ = {"previous_hour_count": self.std} if self.use_history else {}
        return self

    def transform(self, raw):
        hour = np.eye(24)[raw["hour"].to_numpy()]
        names = [f"hour={h:02d}" for h in range(24)] + ["workingday"]
        if not self.use_history:                                 # "Calendar only" (history experiment)
            return np.column_stack([hour, raw["workingday"]]), names
        prev = raw["previous_hour_count"].fillna(self.median).to_numpy()
        X = np.column_stack([hour, raw["workingday"], (prev - self.mean) / self.std,
                             raw["previous_hour_count__missing"].astype(float)])
        return X, names + ["previous_hour_count", "flag"]

    def impute(self, raw):
        """Same contract as features.Preprocessor.impute: (unscaled values after imputation, flags)."""
        return (raw[["previous_hour_count"]].fillna(self.median),
                raw[["previous_hour_count__missing"]].astype(bool))

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        return joblib.load(path)


class StandInBaseline:
    def __init__(self):
        pass

    def fit(self, X, y, calendar=None):
        FIT_LOG["models"].append(("baseline", len(y)))
        df = calendar.assign(y=y)
        g = df.groupby(["hour", "workingday"])["y"]
        self.table_ = pd.DataFrame({"mean": g.mean(), "n": g.size()}).reset_index()
        self.overall_mean_ = float(np.mean(y))
        return self

    def predict(self, X, calendar=None):
        lookup = self.table_.set_index(["hour", "workingday"])["mean"]
        mu = lookup.reindex(pd.MultiIndex.from_frame(calendar[["hour", "workingday"]])).to_numpy()
        mu = np.where(np.isnan(mu), self.overall_mean_, mu)
        return Forecast(raw_mean=mu, point=mu)


class StandInLinear:
    kind = "ridge"

    def __init__(self, alpha=1.0, sigma2=None):
        self.alpha, self.sigma2 = alpha, sigma2

    def fit(self, X, y, calendar=None):
        FIT_LOG["models"].append((self.kind, len(y)))
        self.m = Ridge(alpha=self.alpha).fit(X, y)
        self.coef_, self.intercept_ = self.m.coef_, float(self.m.intercept_)
        return self

    def predict(self, X, calendar=None):
        mu = self.m.predict(X)
        return Forecast(raw_mean=mu, point=np.maximum(mu, 0.0))


class StandInLasso(StandInLinear):
    kind = "lasso"


class StandInPoisson(models.PoissonModel):
    """The real Poisson model (3.3, checked in test_models.py) with the fit logged."""

    def fit(self, X, y, calendar=None):
        FIT_LOG["models"].append(("poisson", len(y)))
        return super().fit(X, y, calendar)


class StandInBayesian(models.BayesianLinearRegression):
    """The real posterior maths (3.4/3.5, already checked in test_models.py) with the fit logged."""

    def fit(self, X, y, calendar=None):
        FIT_LOG["models"].append(("bayesian", len(y)))
        return super().fit(X, y, calendar)


def stand_in_toolkit(hourly: pd.DataFrame) -> te.Toolkit:
    return te.Toolkit(
        load_hourly=lambda path: hourly.copy(),
        audit=lambda h, periods: pd.Series(assign_period(h.index, periods)).value_counts().rename_axis("period")
        .reset_index(name="observed"),
        assign_period=assign_period,
        build_raw_features=build_raw_features,
        make_preprocessor=lambda use_history=True: StandInPreprocessor(use_history),
        load_preprocessor=StandInPreprocessor.load,
        model_classes={"baseline": StandInBaseline, "ridge": StandInLinear, "lasso": StandInLasso,
                       "poisson": StandInPoisson, "bayesian": StandInBayesian},
        mae=lambda y, p: float(np.mean(np.abs(np.asarray(y) - np.asarray(p)))),
        rmse=lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2))),
        poisson_nll=lambda y, mu: float(np.mean(-poisson.logpmf(np.asarray(y), np.asarray(mu)))),
        interval_coverage=lambda y, lo, hi: float(np.mean((np.asarray(lo) <= np.asarray(y))
                                                          & (np.asarray(y) <= np.asarray(hi)))),
        mean_width=lambda lo, hi: float(np.mean(np.asarray(hi) - np.asarray(lo))),
        residuals_by_hour=lambda y, yh, hours: (
            pd.DataFrame({"hour": hours, "r": np.asarray(y) - np.asarray(yh)}).groupby("hour")["r"]
            .agg(mean_signed_residual="mean", n="size").reset_index()),
        # metrics.py is implemented (3.6/1.6), so the histogram functions are the real ones
        histogram_bins=metrics.histogram_bins, bin_proportions=metrics.bin_proportions,
        total_variation=metrics.total_variation,
    )


@pytest.fixture(scope="module")
def hourly() -> pd.DataFrame:
    return synthetic_hourly()


@pytest.fixture(scope="module")
def run(hourly, tmp_path_factory):
    """One full pipeline run shared by the read-only checks."""
    FIT_LOG["preprocessor"].clear()
    FIT_LOG["models"].clear()
    out = tmp_path_factory.mktemp("artifacts")
    frozen = te.run_pipeline(CONFIG, out, stand_in_toolkit(hourly))
    return {"out": out, "frozen": frozen, "log": {k: list(v) for k, v in FIT_LOG.items()}}


def train_mask(index) -> np.ndarray:
    return assign_period(index, CONFIG["periods"]) == "train"


# ------------------------------------------------------------------ files and schemas


def test_every_result_file_is_written_with_the_agreed_schema(run):
    out = run["out"]
    for name in ("data_audit.csv", "validation_results.csv", "config.json", "predictions.csv", "metrics.csv",
                 "inputs.csv"):
        assert (out / name).is_file(), name
    assert tuple(pd.read_csv(out / "predictions.csv").columns) == te.PREDICTION_COLUMNS
    assert list(pd.read_csv(out / "inputs.csv").columns) == [
        "timestamp", "period", "hour", "workingday",
        "previous_hour_count", "previous_hour_count__missing", "previous_hour_count__used"]
    assert list(pd.read_csv(out / "metrics.csv").columns) == ["model", "period", "mae", "rmse", "n_hours",
                                                             "train_seconds", "poisson_nll"]
    frozen = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert set(frozen["selected"]) == set(te.MODEL_ORDER)
    assert frozen["default_model"] in te.MODEL_ORDER
    assert frozen["training_time_definition"] == te.TRAINING_TIME_DEFINITION


def test_bayesian_candidates_share_the_training_sigma2_estimate(run):
    """Decision 1: sigma2 is estimated on training once; only alpha is searched on validation."""
    vr = pd.read_csv(run["out"] / "validation_results.csv")
    frozen = json.loads((run["out"] / "config.json").read_text(encoding="utf-8"))
    estimate = frozen["bayesian_sigma2_estimate"]
    params = [json.loads(p) for p in vr.loc[vr["model"] == "bayesian", "params"]]
    assert {p["sigma2"] for p in params} == {estimate["value"]}
    assert sorted(p["alpha"] for p in params) == sorted(CONFIG["hyperparameter_grids"]["bayesian"]["alpha"])
    assert frozen["selected"]["bayesian"]["sigma2"] == estimate["value"] > 0
    assert estimate["fitted_on"] == "training hours only"


def test_lasso_experiment_counts_nonzero_coefficients_without_the_intercept(run):
    """PDF p.18: every tested penalty with MAE, hours, its coefficients and the non-zero count."""
    vr = pd.read_csv(run["out"] / "validation_results.csv", float_precision="round_trip")
    path = pd.read_csv(run["out"] / "lasso_path.csv", float_precision="round_trip")
    names = json.loads((run["out"] / "models" / "manifest.json").read_text(encoding="utf-8"))["feature_names"]
    tol = CONFIG["lasso_zero_tolerance"]
    exp = vr[vr["experiment"] == "lasso_path"].copy()
    exp["alpha"] = exp["params"].map(lambda p: json.loads(p)["alpha"])
    assert sorted(exp["alpha"]) == sorted(CONFIG["hyperparameter_grids"]["lasso"]["alpha"])
    sel = vr[(vr["experiment"] == "model_selection") & (vr["model"] == "lasso")].set_index("params")["val_mae"]
    for _, row in exp.iterrows():
        assert row["val_mae"] == sel[row["params"]]          # the same fit, not a refit
        rows = path[path["alpha"] == row["alpha"]]
        intercept, coefs = rows[rows["term"] == "intercept"], rows[rows["term"] == "coefficient"]
        assert len(intercept) == 1 and intercept["nonzero"].isna().all()
        assert coefs["feature"].tolist() == names
        assert row["n_nonzero_coef"] == int((coefs["coefficient"].abs() > tol).sum()) == int(coefs["nonzero"].sum())
    chosen = exp[exp["selected"]]
    assert len(chosen) == 1 and json.loads(chosen["params"].iloc[0]) == run["frozen"]["selected"]["lasso"]
    assert run["frozen"]["lasso_experiment"]["zero_tolerance"] == tol


def test_history_experiment_tunes_each_input_set_separately(run):
    """PDF p.19: calendar-only vs full Ridge, >= 3 penalties each, best per set, difference saved."""
    vr = pd.read_csv(run["out"] / "validation_results.csv", float_precision="round_trip")
    hist = vr[vr["experiment"] == "history"]
    alphas = sorted(CONFIG["hyperparameter_grids"]["ridge"]["alpha"])
    assert len(alphas) >= 3
    for input_set in ("calendar_only", "full"):
        part = hist[hist["input_set"] == input_set]
        assert sorted(json.loads(p)["alpha"] for p in part["params"]) == alphas
        assert part["selected"].sum() == 1
        assert part.loc[part["selected"], "val_mae"].iloc[0] == part["val_mae"].min()
    full = hist[hist["input_set"] == "full"].set_index("params")["val_mae"]
    ridge = vr[(vr["experiment"] == "model_selection") & (vr["model"] == "ridge")].set_index("params")["val_mae"]
    pd.testing.assert_series_equal(full.sort_index(), ridge.sort_index())   # full = the principal Ridge fits
    cal = hist[hist["input_set"] == "calendar_only"]["val_mae"]
    assert not np.allclose(sorted(cal), sorted(full))                       # a genuinely different input set
    summary = run["frozen"]["history_experiment"]
    assert summary["full"]["params"] == run["frozen"]["selected"]["ridge"]
    assert summary["mae_calendar_only_minus_full"] == summary["calendar_only"]["val_mae"] - summary["full"]["val_mae"]
    assert summary["calendar_only"]["n_hours"] == summary["full"]["n_hours"]


def test_calendar_only_variant_gets_its_own_calendar_only_preprocessor(hourly, tmp_path):
    flags = []
    tk = stand_in_toolkit(hourly)
    make = tk.make_preprocessor

    def recording(use_history=True):
        flags.append(use_history)
        return make(use_history)

    tk.make_preprocessor = recording
    te.run_pipeline(CONFIG, tmp_path, tk)
    assert flags == [True, False]


def test_validation_results_hold_every_candidate_of_the_grid(run):
    vr = pd.read_csv(run["out"] / "validation_results.csv")
    grid = te.candidate_grid(CONFIG, sigma2_base=1.0)
    assert list(vr.columns) == list(te.VALIDATION_COLUMNS)
    sel = vr[vr["experiment"] == "model_selection"]
    assert len(sel) == sum(len(c) for c in grid.values())
    assert sel.groupby("model").size().to_dict() == {m: len(c) for m, c in grid.items()}
    assert sel["selected"].sum() == len(te.MODEL_ORDER)
    assert vr["n_hours"].nunique() == 1                 # every row, experiments included: the same validation hours
    assert set(vr["experiment"]) == {"model_selection", "lasso_path", "history"}


def test_prediction_rows_carry_outcome_and_consistent_errors(run, hourly):
    pred = pd.read_csv(run["out"] / "predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")
    for period in ("validation", "test"):
        stamps = {m: tuple(g["timestamp"]) for m, g in pred[pred["period"] == period].groupby("model")}
        assert set(stamps) == set(te.MODEL_ORDER)
        assert len(set(stamps.values())) == 1                           # every model, same hours
    np.testing.assert_array_equal(pred["actual"].to_numpy(), hourly.loc[pred["timestamp"], "cnt"].to_numpy())
    np.testing.assert_array_equal(pred["signed_error"].to_numpy(), (pred["actual"] - pred["point"]).to_numpy())
    np.testing.assert_array_equal(pred["abs_error"].to_numpy(), np.abs(pred["signed_error"]).to_numpy())
    no_intervals = pred[pred["model"].isin(["baseline", "ridge", "lasso"])]
    assert no_intervals[["lower80", "upper80", "lower95", "upper95"]].isna().all().all()


def test_coverage_file_matches_saved_endpoints(run, hourly):
    """Recompute every coverage/width row from predictions.csv (inclusive bounds, saved endpoints)."""
    cov = pd.read_csv(run["out"] / "metrics_coverage.csv", float_precision="round_trip")
    assert list(cov.columns) == ["model", "level", "group_type", "group", "n", "coverage", "nominal", "mean_width"]
    assert len(cov) == 2 * 2 * (1 + 24 + 2)                           # models x levels x groups
    pred = pd.read_csv(run["out"] / "predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")
    for r in cov.itertuples():
        g = pred[(pred["period"] == "test") & (pred["model"] == r.model)]
        if r.group_type == "hour":
            g = g[g["timestamp"].dt.hour == int(r.group)]
        elif r.group_type == "workingday":
            g = g[hourly.loc[g["timestamp"], "workingday"].to_numpy() == int(r.group)]
        lo, hi = ("lower80", "upper80") if r.level == 0.8 else ("lower95", "upper95")
        assert r.n == len(g)
        assert r.coverage == pytest.approx(((g[lo] <= g["actual"]) & (g["actual"] <= g[hi])).mean(), rel=1e-12)
        assert r.mean_width == pytest.approx((g[hi] - g[lo]).mean(), rel=1e-12)
        assert r.nominal == r.level
    overall = cov[cov["group_type"] == "all"].set_index(["model", "level"])["n"]
    by_hour = cov[cov["group_type"] == "hour"].groupby(["model", "level"])["n"].sum()
    assert overall.to_dict() == by_hour.to_dict()                    # hour groups partition the test hours


def test_empty_coverage_group_is_unavailable_not_zero():
    cal = pd.DataFrame({"hour": [8, 8, 9], "workingday": [1, 1, 1]})
    frame = pd.DataFrame({"actual": [10.0, 20.0, 30.0], "lower80": [5.0, 25.0, 0.0], "upper80": [15.0, 30.0, 30.0],
                          "lower95": [0.0, 0.0, 0.0], "upper95": [50.0, 50.0, 50.0]})
    tk = stand_in_toolkit(synthetic_hourly())
    cov = te.coverage_table({"poisson": frame, "bayesian": frame}, cal, tk)
    empty = cov[(cov["group_type"] == "hour") & (cov["group"] == "3")]
    assert (empty["n"] == 0).all() and empty["coverage"].isna().all() and empty["mean_width"].isna().all()
    no_weekend = cov[(cov["group_type"] == "workingday") & (cov["group"] == "0")]
    assert (no_weekend["n"] == 0).all() and no_weekend["coverage"].isna().all()
    allrow = cov[(cov["model"] == "poisson") & (cov["level"] == 0.8) & (cov["group_type"] == "all")].iloc[0]
    assert allrow["coverage"] == pytest.approx(2 / 3)                # 30 sits exactly on an upper bound


def test_residuals_file_is_for_the_default_model_and_covers_24_hours(run):
    res = pd.read_csv(run["out"] / "metrics_residuals_by_hour.csv", float_precision="round_trip")
    assert list(res.columns) == ["model", "hour", "mean_residual", "n"]
    assert list(res["hour"]) == list(range(24))
    assert set(res["model"]) == {run["frozen"]["default_model"]}
    pred = pd.read_csv(run["out"] / "predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")
    t = pred[(pred["period"] == "test") & (pred["model"] == run["frozen"]["default_model"])]
    expected = (t["actual"] - t["point"]).groupby(t["timestamp"].dt.hour).agg(["mean", "size"]).reindex(range(24))
    np.testing.assert_allclose(res["mean_residual"], expected["mean"], rtol=1e-12)
    assert res["n"].sum() == len(t)


def test_empty_residual_hour_gets_n_zero():
    cal = pd.DataFrame({"hour": [0, 0, 5], "workingday": [1, 1, 1]})
    frame = pd.DataFrame({"actual": [10.0, 12.0, 7.0], "point": [9.0, 15.0, 7.0]})
    res = te.residuals_table(frame, cal, "ridge", stand_in_toolkit(synthetic_hourly()))
    assert len(res) == 24 and res.loc[res["hour"] == 3, "n"].item() == 0
    assert np.isnan(res.loc[res["hour"] == 3, "mean_residual"].item())
    assert res.loc[res["hour"] == 0, "mean_residual"].item() == pytest.approx(-1.0)


# ------------------------------------------------------------------ count distribution (task 5.2, PDF p.20)


def test_count_distribution_file_uses_training_bins_and_sums_to_one(run, hourly):
    cd = pd.read_csv(run["out"] / "count_distribution.csv", float_precision="round_trip")
    assert tuple(cd.columns) == te.COUNT_DISTRIBUTION_COLUMNS
    periods = assign_period(hourly.index, CONFIG["periods"])
    train, val = hourly["cnt"][periods == "train"], hourly["cnt"][periods == "validation"]
    assert cd["train_count"].sum() == len(train) == cd["n_train"].iloc[0]
    assert cd["validation_count"].sum() == len(val) == cd["n_validation"].iloc[0]
    assert cd["train_proportion"].sum() == pytest.approx(1.0) and cd["validation_proportion"].sum() == pytest.approx(1.0)
    assert cd["lower"].iloc[0] == 0 and np.isinf(cd["upper"].iloc[-1])            # starts at 0, ends in overflow
    assert cd["upper"].iloc[-2] == pytest.approx(np.quantile(train, CONFIG["count_histogram"]["upper_quantile"]))
    assert cd["tv"].nunique() == 1
    assert cd["tv"].iloc[0] == pytest.approx(
        metrics.total_variation(cd["train_proportion"], cd["validation_proportion"]), rel=1e-12)


def test_count_distribution_bins_ignore_validation_and_test_values(hourly):
    """Bins are fitted on training counts only: inflating later counts moves no edge."""
    tk = stand_in_toolkit(hourly)
    periods = assign_period(hourly.index, CONFIG["periods"])
    train, val = hourly["cnt"][periods == "train"].to_numpy(), hourly["cnt"][periods == "validation"].to_numpy()
    a = te.count_distribution_table(train, val, CONFIG, tk)
    b = te.count_distribution_table(train, val * 5 + 1000, CONFIG, tk)
    np.testing.assert_array_equal(a[["lower", "upper"]].to_numpy(), b[["lower", "upper"]].to_numpy())
    assert b["validation_proportion"].iloc[-1] == 1.0                             # all pushed to overflow


# ------------------------------------------------------------------ frozen objects on disk (task 4.6)


def read_inputs(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "inputs.csv", parse_dates=["timestamp"], float_precision="round_trip")


def test_inputs_file_covers_every_scored_hour_and_holds_no_outcome(run):
    inputs = read_inputs(run["out"])
    pred = pd.read_csv(run["out"] / "predictions.csv", parse_dates=["timestamp"])
    default = json.loads((run["out"] / "config.json").read_text(encoding="utf-8"))["default_model"]
    scored = pred[pred["model"] == default]
    assert inputs["timestamp"].tolist() == scored["timestamp"].tolist()
    assert inputs["period"].tolist() == scored["period"].tolist()
    assert not {"cnt", "actual", "point", "signed_error", "abs_error"} & set(inputs.columns)


def test_inputs_used_value_is_the_training_median_only_when_missing(run, hourly):
    inputs = read_inputs(run["out"])
    raw = build_raw_features(hourly, hourly.index)
    median = float(np.nanmedian(raw.loc[train_mask(hourly.index), "previous_hour_count"]))
    missing = inputs["previous_hour_count__missing"]
    assert missing.any() and not missing.all()
    assert inputs["previous_hour_count"].isna().equals(missing)
    assert (inputs.loc[missing, "previous_hour_count__used"] == median).all()
    np.testing.assert_array_equal(inputs.loc[~missing, "previous_hour_count__used"],
                                  inputs.loc[~missing, "previous_hour_count"])


def test_inputs_table_keeps_sources_next_to_their_input():
    """With features.py's real columns (value, __source, __missing), the four columns of an input stay together."""
    idx = pd.DatetimeIndex(["2012-08-01 07:00", "2012-08-01 08:00", "2012-08-01 09:00"], name="timestamp")
    raw = pd.DataFrame({"hour": [7, 8, 9], "holiday": 0,
                        "previous_day_count": [10.0, np.nan, 30.0],
                        "previous_day_count__source": ["2012-07-31 07:00", "2012-07-31 08:00", "2012-07-31 09:00"],
                        "previous_day_count__missing": [False, True, False]}, index=idx)

    class Prep:
        def impute(self, rows):
            return rows[["previous_day_count"]].fillna(99.0), rows[["previous_day_count__missing"]]

    keep = np.array([False, True, True])
    table = te.inputs_table(raw, Prep(), pd.Series(["train", "test", "test"], index=idx), keep)
    assert list(table.columns) == ["timestamp", "period", "hour", "holiday", "previous_day_count",
                                   "previous_day_count__source", "previous_day_count__missing",
                                   "previous_day_count__used"]
    assert table["previous_day_count__source"].tolist() == ["2012-07-31 08:00", "2012-07-31 09:00"]
    assert table["previous_day_count__used"].tolist() == [99.0, 30.0]
    assert table["period"].tolist() == ["test", "test"]


def test_models_folder_holds_preprocessor_five_models_and_manifest(run):
    d = run["out"] / "models"
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert (d / manifest["preprocessor"]).is_file()
    assert set(manifest["models"]) == set(te.MODEL_ORDER)
    for model, entry in manifest["models"].items():
        assert (d / entry["file"]).is_file()
        assert entry["params"] == run["frozen"]["selected"][model]
    assert manifest["default_model"] == run["frozen"]["default_model"]
    assert manifest["feature_names"][:2] == ["hour=00", "hour=01"]           # readable names kept
    assert {"numpy", "pandas", "scikit-learn", "joblib", "python"} <= set(manifest["versions"])


def test_frozen_config_references_every_saved_model_file(run):
    """PDF p.13: selected settings, model references and default in config.json."""
    refs = run["frozen"]["model_files"]
    paths = [refs["preprocessor"], refs["manifest"], *refs["models"].values(), *refs["readable"].values()]
    assert set(refs["models"]) == set(te.MODEL_ORDER)
    for rel in paths:
        assert (run["out"] / rel).is_file(), rel


def test_readable_model_files_reproduce_predictions_csv(run, hourly):
    """The CSV/JSON companions alone give the saved forecasts: b + x'w (Ridge, Lasso), exp(b + x'w)
    (Poisson), phi'm and phi'S phi (Bayesian), the lookup mean (baseline). Synthetic data, stand-in models."""
    assert_readable_files_reproduce_predictions(run["out"], hourly)


def design_from_preprocessing_json(raw: pd.DataFrame, doc: dict) -> np.ndarray:
    """The transformed inputs rebuilt from preprocessing.json alone: one-hot calendar columns, the 0/1 fields,
    each history value imputed with its training median and scaled with the training mean and std, then the
    missing flags, in the order of doc["feature_names"]."""
    columns = {}
    for field, values in doc["categories"].items():
        for value in values:
            label = f"{value:02d}" if field in ("hour", "month") else str(value)   # hour=08, month=08, weekday=3
            columns[f"{field}={label}"] = (raw[field].to_numpy() == value).astype(float)
    for field in ("holiday", "workingday"):
        columns[field] = raw[field].to_numpy(dtype=float)
    for name, median in doc["medians"].items():
        missing = raw[f"{name}__missing"].to_numpy(dtype=bool)
        value = np.where(missing, median, raw[name].to_numpy(dtype=float))
        columns[name] = (value - doc["means"][name]) / doc["stds"][name]
        columns[f"{name}__missing"] = missing.astype(float)
    return np.column_stack([columns[name] for name in doc["feature_names"]])


@pytest.mark.skipif(not (ROOT / CONFIG["data_path"]).is_file(), reason="needs the real hour.csv")
def test_readable_files_in_artifacts_reproduce_the_committed_predictions():
    """The same check on the committed artifacts/ and the real data (PDF p.22: saved models and learned
    preprocessing). The inputs are also rebuilt from preprocessing.json without the joblib preprocessor."""
    from data import assign_period as real_assign_period
    from data import load_hourly
    from features import build_raw_features as real_build_raw_features

    real = load_hourly(ROOT / CONFIG["data_path"])
    out = ROOT / "artifacts"
    assert_readable_files_reproduce_predictions(out, real, real_build_raw_features, real_assign_period)

    doc = json.loads((out / "models" / "preprocessing.json").read_text(encoding="utf-8"))
    raw = real_build_raw_features(real, real.index)
    X_joblib, names = joblib.load(out / "models" / "preprocessor.joblib").transform(raw)
    assert names == doc["feature_names"]
    np.testing.assert_allclose(design_from_preprocessing_json(raw, doc), X_joblib, rtol=0, atol=1e-12)


def assert_readable_files_reproduce_predictions(out: Path, hourly: pd.DataFrame,
                                                build_raw=build_raw_features, period_of=assign_period) -> None:
    """build_raw and period_of default to this file's stand-ins; the real-data check passes the real ones."""
    mdir = out / "models"
    prep = joblib.load(mdir / "preprocessor.joblib")
    doc = json.loads((mdir / "preprocessing.json").read_text(encoding="utf-8"))
    assert doc["feature_names"] == json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))["feature_names"]
    assert doc["medians"] == prep.medians_ and doc["means"] == prep.means_ and doc["stds"] == prep.stds_

    raw = build_raw(hourly, hourly.index)
    scored = np.isin(period_of(hourly.index, CONFIG["periods"]), ["validation", "test"])
    X, _ = prep.transform(raw)
    X, cal = X[scored], raw.loc[scored, ["hour", "workingday"]]
    pred = pd.read_csv(out / "predictions.csv", float_precision="round_trip")
    saved = {m: pred[pred["model"] == m].reset_index(drop=True) for m in te.MODEL_ORDER}

    coefs = pd.read_csv(mdir / "coefficients.csv", float_precision="round_trip")
    for model in ("ridge", "lasso", "poisson"):
        c = coefs[coefs["model"] == model]
        b = c.loc[c["term"] == "intercept", "coefficient"].iloc[0]
        w = c.loc[c["term"] == "coefficient", "coefficient"].to_numpy()
        assert c.loc[c["term"] == "coefficient", "feature"].tolist() == doc["feature_names"]
        eta = b + X @ w
        np.testing.assert_allclose(np.exp(eta) if model == "poisson" else eta, saved[model]["raw_mean"], rtol=1e-9, atol=1e-9)

    m = pd.read_csv(mdir / "bayesian_posterior_mean.csv", float_precision="round_trip")
    S = pd.read_csv(mdir / "bayesian_posterior_cov.csv", index_col="feature", float_precision="round_trip")
    assert m["feature"].tolist() == ["(intercept)", *doc["feature_names"]] == list(S.columns) == list(S.index)
    phi = np.column_stack([np.ones(len(X)), X])
    np.testing.assert_allclose(phi @ m["posterior_mean"].to_numpy(), saved["bayesian"]["raw_mean"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.einsum("ij,jk,ik->i", phi, S.to_numpy(), phi), saved["bayesian"]["var_coef"], rtol=1e-9)
    np.testing.assert_allclose(m["posterior_sd"] ** 2, np.diag(S.to_numpy()), rtol=1e-12)

    table = pd.read_csv(mdir / "baseline_table.csv", float_precision="round_trip")
    pairs = table[table["group"] == "pair"].astype({"hour": int, "workingday": int}).set_index(["hour", "workingday"])["mean"]
    fallback = table.loc[table["group"] == "overall (fallback)", "mean"].iloc[0]
    looked_up = pairs.reindex(pd.MultiIndex.from_frame(cal.astype(int))).to_numpy()
    np.testing.assert_array_equal(np.where(np.isnan(looked_up), fallback, looked_up), saved["baseline"]["raw_mean"])


def test_reloaded_objects_reproduce_predictions_csv(run, hourly):
    """What the dashboard will do: load the files, rebuild inputs, predict -> same numbers as saved."""
    prep, loaded, _ = te.load_frozen_models(run["out"] / "models", StandInPreprocessor.load)
    pred = pd.read_csv(run["out"] / "predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")
    tol = CONFIG["prediction_tolerance"]
    for model in te.MODEL_ORDER:
        rows = pred[(pred["period"] == "test") & (pred["model"] == model)]
        targets = pd.DatetimeIndex(rows["timestamp"])
        raw = build_raw_features(hourly, targets)
        X, _ = prep.transform(raw)
        fc = loaded[model].predict(X, calendar=raw[["hour", "workingday"]])
        assert np.max(np.abs(fc.point - rows["point"].to_numpy())) <= tol
        assert np.max(np.abs(fc.raw_mean - rows["raw_mean"].to_numpy())) <= tol


class LossyRidge(StandInLinear):
    """Loses part of its state when pickled: the reload check must catch it."""

    def __getstate__(self):
        state = self.__dict__.copy()
        if "m" in state:
            m = Ridge(alpha=self.alpha).fit(np.zeros((2, 1)), [0.0, 1.0])   # a different, wrong model
            state["m"] = m
        return state

    def predict(self, X, calendar=None):
        if self.m.n_features_in_ != X.shape[1]:
            mu = np.full(len(X), 0.5)
            return Forecast(raw_mean=mu, point=mu)
        return super().predict(X, calendar)


def test_pipeline_stops_when_a_reloaded_model_differs(hourly, tmp_path):
    tk = stand_in_toolkit(hourly)
    tk.model_classes = {**tk.model_classes, "ridge": LossyRidge}
    with pytest.raises(te.ReloadMismatch, match="ridge"):
        te.run_pipeline(CONFIG, tmp_path, tk)
    assert not (tmp_path / "predictions.csv").exists()                     # no results from a broken freeze


# ------------------------------------------------------------------ time rules


def test_preprocessor_and_candidates_see_training_rows_only(run, hourly):
    fits = run["log"]["preprocessor"]                  # full inputs + calendar-only (history experiment)
    assert len(fits) == 2
    n_train = int(train_mask(hourly.index).sum())
    for fit_index in fits:
        assert train_mask(fit_index).all() and len(fit_index) == n_train
    assert run["log"]["models"] and all(n == n_train for _, n in run["log"]["models"])


def test_frozen_config_is_on_disk_before_test_replay(hourly, tmp_path, monkeypatch):
    original = te._replay_and_score
    seen = {}

    def guarded(frozen, out_dir, *args, **kwargs):
        on_disk = json.loads((Path(out_dir) / "config.json").read_text(encoding="utf-8"))
        seen["default"] = on_disk.get("default_model")
        seen["selected"] = on_disk.get("selected")
        assert not (Path(out_dir) / "predictions.csv").exists()          # nothing about test written yet
        return original(frozen, out_dir, *args, **kwargs)

    monkeypatch.setattr(te, "_replay_and_score", guarded)
    frozen = te.run_pipeline(CONFIG, tmp_path, stand_in_toolkit(hourly))
    assert seen["default"] == frozen["default_model"] and seen["selected"] == frozen["selected"]


def test_changing_test_outcomes_does_not_change_any_choice(run, hourly, tmp_path):
    """PDF p.23 §2: test values cannot alter fitted settings or the validation-based default."""
    tampered = hourly.copy()
    is_test = assign_period(tampered.index, CONFIG["periods"]) == "test"
    tampered.loc[is_test, "cnt"] = tampered.loc[is_test, "cnt"] * 3 + 500
    frozen = te.run_pipeline(CONFIG, tmp_path, stand_in_toolkit(tampered))
    assert frozen["selected"] == run["frozen"]["selected"]
    assert frozen["default_model"] == run["frozen"]["default_model"]
    a = pd.read_csv(run["out"] / "validation_results.csv", float_precision="round_trip")
    b = pd.read_csv(tmp_path / "validation_results.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    for name in ("lasso_path.csv",):                     # the two validation experiments, PDF p.19 §1
        pd.testing.assert_frame_equal(pd.read_csv(run["out"] / name, float_precision="round_trip"),
                                      pd.read_csv(tmp_path / name, float_precision="round_trip"), check_exact=True)
    assert frozen["history_experiment"] == run["frozen"]["history_experiment"]


# ------------------------------------------------------------------ integration with the dashboard


def test_pipeline_output_loads_in_the_dashboard(run, monkeypatch):
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(run["out"]))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Compare models").run()
    assert not at.exception, at.exception
    assert not any("does not match" in e.value for e in at.error)
    shown = next(d.value for d in at.dataframe if list(d.value.columns)[:2] == ["Model", "MAE"])
    saved = pd.read_csv(run["out"] / "metrics.csv", float_precision="round_trip").set_index("model")
    np.testing.assert_array_equal(shown["MAE"].to_numpy(), saved.loc[list(te.MODEL_ORDER), "mae"].to_numpy())


class EmptyModel:
    """What a model class looks like in models.py before it is written: no constructor args, no fit."""


def test_stub_model_class_stops_the_pipeline_before_any_work(hourly, tmp_path):
    tk = stand_in_toolkit(hourly)
    tk.model_classes = {**tk.model_classes, "ridge": EmptyModel}
    with pytest.raises(te.PipelineBlocked, match="EmptyModel has no fit/predict"):
        te.run_pipeline(CONFIG, tmp_path / "out", tk)
    assert not (tmp_path / "out").exists()


def _stub_stage():
    raise NotImplementedError


@pytest.mark.parametrize(("failure", "expected"), [
    (te.PipelineBlocked("models.RidgeModel has no fit/predict yet"), "models.RidgeModel has no fit/predict"),
    (NotImplementedError(), "_stub_stage is not implemented"),
])
def test_entry_point_turns_a_blocked_stage_into_a_clear_exit(failure, expected, monkeypatch):
    """`python train_evaluate.py` must stop with one clear line, not a traceback in the middle of the run."""
    def blocked(config, out_dir):
        if isinstance(failure, NotImplementedError):
            _stub_stage()
        raise failure

    monkeypatch.setattr(te, "run_pipeline", blocked)
    monkeypatch.setattr("sys.argv", ["train_evaluate.py", "--config", str(ROOT / "config.json")])
    with pytest.raises(SystemExit, match=f"Pipeline blocked: .*{expected}"):
        te.main()


def test_baseline_train_seconds_excludes_preprocessor_fit_time(hourly, tmp_path, monkeypatch):
    """SeasonalBaseline ignores X / Preprocessor, so prep_seconds is added only to the four regression models."""
    import time

    orig_fit = StandInPreprocessor.fit

    def slow_fit(self, train_raw):
        if self.use_history:
            time.sleep(0.05)
        return orig_fit(self, train_raw)

    monkeypatch.setattr(StandInPreprocessor, "fit", slow_fit)
    te.run_pipeline(CONFIG, tmp_path / "out", stand_in_toolkit(hourly))
    metrics_df = pd.read_csv(tmp_path / "out" / "metrics.csv").set_index("model")
    assert metrics_df.loc["baseline", "train_seconds"] < 0.04
    for model in ("ridge", "lasso", "poisson", "bayesian"):
        assert metrics_df.loc[model, "train_seconds"] >= 0.045
