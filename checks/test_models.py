"""Seasonal baseline, Ridge, Lasso and Poisson (tasks 3.1-3.3; SPEC §5.1-5.3).

Owner: Doron (B). Written by Ariel, who took 3.1-3.3 over with the team's agreement.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson
from sklearn.linear_model import Lasso, PoissonRegressor, Ridge

import models

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
GRID_MODELS = {"ridge": models.RidgeModel, "lasso": models.LassoModel, "poisson": models.PoissonModel}


def regression_data(n=400, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    mu = np.exp(3.0 + X @ np.linspace(0.4, -0.3, d) * 0.5)
    return X, rng.poisson(mu).astype(float)


# ------------------------------------------------------------------ 3.1 seasonal baseline


def test_baseline_table_holds_mean_and_n_per_pair():
    calendar = pd.DataFrame({"hour": [8, 8, 8, 17, 17, 8], "workingday": [1, 1, 1, 1, 0, 0]})
    y = np.array([100.0, 200.0, 301.0, 50.0, 7.0, 3.0])
    table = models.SeasonalBaseline().fit(None, y, calendar).table_.set_index(["hour", "workingday"])
    assert table.loc[(8, 1), "mean"] == pytest.approx(601 / 3)              # not rounded
    assert table.loc[(8, 1), "n"] == 3
    assert table["n"].sum() == len(y)
    assert len(table) == 4


def test_baseline_predicts_the_pair_mean_and_falls_back_to_the_overall_mean():
    calendar = pd.DataFrame({"hour": [8, 8, 17], "workingday": [1, 1, 0]})
    y = np.array([10.0, 20.0, 60.0])
    base = models.SeasonalBaseline().fit(None, y, calendar)
    query = pd.DataFrame({"hour": [8, 17, 3, 8], "workingday": [1, 0, 1, 0]})  # (3, 1) and (8, 0) never seen
    fc = base.predict(None, query)
    np.testing.assert_array_equal(fc.raw_mean, [15.0, 60.0, 30.0, 30.0])
    np.testing.assert_array_equal(fc.point, fc.raw_mean)
    assert fc.lower80 is None and fc.upper95 is None and fc.var_total is None


def test_baseline_ignores_X_and_needs_the_calendar():
    calendar = pd.DataFrame({"hour": [1, 2], "workingday": [1.0, 1.0]})     # float flags still match
    base = models.SeasonalBaseline().fit(np.ones((2, 3)), np.array([4.0, 6.0]), calendar)
    np.testing.assert_array_equal(base.predict(np.zeros((2, 9)), calendar).point, [4.0, 6.0])
    with pytest.raises(ValueError, match="calendar"):
        base.predict(np.zeros((2, 3)))


# ------------------------------------------------------------------ 3.2 Ridge and Lasso


@pytest.mark.parametrize(("cls", "reference"), [
    (models.RidgeModel, lambda: Ridge(alpha=0.5)),
    (models.LassoModel, lambda: Lasso(alpha=0.5, max_iter=models.LassoModel.MAX_ITER)),
])
def test_linear_raw_mean_is_unclipped_and_point_is_clipped_at_zero(cls, reference):
    X, y = regression_data()
    y = y - 25.0                                                            # some raw means become negative
    model = cls(alpha=0.5).fit(X, y)
    fc = model.predict(X)
    np.testing.assert_allclose(fc.raw_mean, reference().fit(X, y).predict(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fc.raw_mean, model.intercept_ + X @ model.coef_, rtol=1e-12, atol=1e-9)
    assert (fc.raw_mean < 0).any()
    np.testing.assert_array_equal(fc.point, np.maximum(fc.raw_mean, 0.0))
    assert (fc.point >= 0).all()
    assert fc.lower80 is None and fc.var_total is None


def test_coefficient_table_lists_the_intercept_then_every_feature():
    X, y = regression_data(d=3)
    model = models.RidgeModel(alpha=1.0).fit(X, y)
    table = model.coefficient_table(["a", "b", "c"])
    assert table["feature"].tolist() == ["(intercept)", "a", "b", "c"]
    np.testing.assert_array_equal(table["coefficient"], [model.intercept_, *model.coef_])
    with pytest.raises(ValueError):
        model.coefficient_table(["a", "b"])


def test_stronger_lasso_penalty_zeroes_more_coefficients():
    X, y = regression_data(d=8)
    tol = CONFIG["lasso_zero_tolerance"]
    nonzero = [int((np.abs(models.LassoModel(alpha=a).fit(X, y).coef_) > tol).sum()) for a in (0.01, 1.0, 100.0)]
    assert nonzero[0] >= nonzero[1] >= nonzero[2]
    assert nonzero[0] > nonzero[2] and nonzero[2] == 0


# ------------------------------------------------------------------ 3.3 Poisson


def test_poisson_mean_is_exp_linear_and_intervals_use_ppf():
    X, y = regression_data()
    model = models.PoissonModel(alpha=0.01).fit(X, y)
    fc = model.predict(X)
    np.testing.assert_allclose(fc.raw_mean, np.exp(model.intercept_ + X @ model.coef_), rtol=1e-10)
    reference = PoissonRegressor(alpha=0.01, solver="newton-cholesky", tol=1e-10, max_iter=10_000).fit(X, y)
    np.testing.assert_allclose(fc.raw_mean, reference.predict(X), rtol=1e-10)
    np.testing.assert_array_equal(fc.point, fc.raw_mean)                    # mu itself, not rounded
    assert (fc.raw_mean > 0).all() and not np.allclose(fc.point, np.round(fc.point))
    np.testing.assert_array_equal(fc.lower80, poisson.ppf(0.10, fc.raw_mean))
    np.testing.assert_array_equal(fc.upper80, poisson.ppf(0.90, fc.raw_mean))
    np.testing.assert_array_equal(fc.lower95, poisson.ppf(0.025, fc.raw_mean))
    np.testing.assert_array_equal(fc.upper95, poisson.ppf(0.975, fc.raw_mean))
    for p, q in ((0.10, fc.lower80), (0.90, fc.upper80), (0.025, fc.lower95), (0.975, fc.upper95)):
        assert (poisson.cdf(q, fc.raw_mean) >= p - 1e-12).all()
        assert ((q == 0) | (poisson.cdf(q - 1, fc.raw_mean) < p)).all()
    assert (fc.lower95 <= fc.lower80).all() and (fc.upper80 <= fc.upper95).all()
    assert fc.var_noise is None and fc.var_total is None


def test_poisson_interval_rejects_a_level_outside_zero_one():
    with pytest.raises(ValueError):
        models.poisson_interval(np.array([5.0]), 95)


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "hour.csv").is_file(), reason="needs the real hour.csv")
def test_poisson_fit_does_not_depend_on_the_row_order_on_the_real_data():
    """Reproducibility across machines (PDF p.25). Another machine sums in another order; refitting the real
    training rows in reverse order is a stand-in for that. The fit must reach the same minimiser, as Ridge
    does: with the old lbfgs tol=1e-4 solver this moved validation mu by up to 0.025."""
    import train_evaluate as te

    tk = te.default_toolkit()
    hourly = tk.load_hourly(ROOT / CONFIG["data_path"])
    targets = pd.DatetimeIndex(hourly.index)
    raw = tk.build_raw_features(hourly, targets)
    period = np.asarray(tk.assign_period(targets, CONFIG["periods"]))
    y = hourly.loc[targets, CONFIG["target"]].to_numpy(dtype=float)
    is_train, is_val = period == "train", period == "validation"
    X, _ = tk.make_preprocessor(True).fit(raw.loc[is_train]).transform(raw)
    X_train, y_train = X[is_train], y[is_train]
    alpha = CONFIG["hyperparameter_grids"]["poisson"]["alpha"][0]

    forward = models.PoissonModel(alpha=alpha).fit(X_train, y_train).predict(X[is_val]).raw_mean
    backward = models.PoissonModel(alpha=alpha).fit(X_train[::-1], y_train[::-1]).predict(X[is_val]).raw_mean
    assert np.max(np.abs(forward - backward)) < 1e-8


# ------------------------------------------------------------------ the contract the pipeline relies on


@pytest.mark.parametrize("model", sorted(GRID_MODELS))
def test_every_grid_entry_constructs_as_cls_of_params(model):
    for alpha in CONFIG["hyperparameter_grids"][model]["alpha"]:
        est = GRID_MODELS[model](**{"alpha": alpha})
        assert est.params == {"alpha": alpha} and est.name == model


@pytest.mark.parametrize("cls", list(GRID_MODELS.values()))
def test_penalty_must_be_positive(cls):
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="alpha"):
            cls(alpha=bad)


def test_saved_and_reloaded_models_give_identical_forecasts(tmp_path):
    X, y = regression_data()
    calendar = pd.DataFrame({"hour": np.arange(len(y)) % 24, "workingday": (np.arange(len(y)) // 24) % 2})
    fitted = [models.SeasonalBaseline().fit(X, y, calendar), models.RidgeModel(1.0).fit(X, y),
              models.LassoModel(0.1).fit(X, y), models.PoissonModel(0.01).fit(X, y)]
    for i, est in enumerate(fitted):
        path = tmp_path / f"m{i}.joblib"
        joblib.dump(est, path)
        a, b = est.predict(X, calendar), joblib.load(path).predict(X, calendar)
        for field in ("raw_mean", "point", "lower80", "upper80", "lower95", "upper95"):
            va, vb = getattr(a, field), getattr(b, field)
            assert (va is None) == (vb is None)
            if va is not None:
                np.testing.assert_array_equal(va, vb)


# ------------------------------------------------------------------ 3.5 Bayesian linear regression


def bayes_fitted(alpha=0.1, sigma2=4.0):
    X, y = regression_data()
    return X, y, models.BayesianLinearRegression(alpha=alpha, sigma2=sigma2).fit(X, y)


def test_bayesian_fit_adds_the_intercept_column_and_uses_the_posterior():
    X, y, model = bayes_fitted()
    Phi = np.column_stack([np.ones(len(X)), X])
    m, S = models.bayesian_posterior(Phi, y, 0.1, 4.0)
    np.testing.assert_array_equal(model.m_, m)
    np.testing.assert_array_equal(model.S_, S)
    assert model.m_.shape == (X.shape[1] + 1,)


def test_bayesian_forecast_has_three_variance_components_and_unclipped_intervals():
    X, y, model = bayes_fitted()
    Xq = np.vstack([X[:20], -40.0 * np.ones((1, X.shape[1]))])              # last row: mu_* far below 0
    fc = model.predict(Xq)
    mu, var_coef, var_total = models.bayesian_predictive(model.design(Xq), model.m_, model.S_, 4.0)
    np.testing.assert_array_equal(fc.raw_mean, mu)
    np.testing.assert_array_equal(fc.var_noise, np.full(len(mu), 4.0))
    np.testing.assert_array_equal(fc.var_coef, var_coef)
    np.testing.assert_allclose(fc.var_total, fc.var_noise + fc.var_coef, rtol=1e-15)
    assert (fc.var_coef > 0).all()
    assert fc.raw_mean[-1] < 0 and fc.point[-1] == 0.0                       # clipped only in point
    np.testing.assert_array_equal(fc.point, np.maximum(mu, 0.0))
    for level, lo, hi in ((0.80, fc.lower80, fc.upper80), (0.95, fc.lower95, fc.upper95)):
        exp_lo, exp_hi = models.gaussian_interval(mu, var_total, level)       # around the RAW mean
        np.testing.assert_array_equal(lo, exp_lo)
        np.testing.assert_array_equal(hi, exp_hi)
    assert fc.lower95[-1] < fc.lower80[-1] < 0                              # negative bounds kept


def test_bayesian_grid_builds_from_params_and_rejects_bad_values():
    for alpha in CONFIG["hyperparameter_grids"]["bayesian"]["alpha"]:
        est = models.BayesianLinearRegression(**{"alpha": alpha, "sigma2": 2349.13})
        assert est.params == {"alpha": alpha, "sigma2": 2349.13} and est.name == "bayesian"
    for bad in ({"alpha": 0.0, "sigma2": 1.0}, {"alpha": 1.0, "sigma2": -1.0}):
        with pytest.raises(ValueError, match="positive"):
            models.BayesianLinearRegression(**bad)


def test_bayesian_coefficient_table_and_reload(tmp_path):
    X, y, model = bayes_fitted()
    table = model.coefficient_table([f"x{i}" for i in range(X.shape[1])])
    assert table["feature"].iloc[0] == "(intercept)" and len(table) == X.shape[1] + 1
    np.testing.assert_array_equal(table["posterior_sd"], np.sqrt(np.diag(model.S_)))
    joblib.dump(model, tmp_path / "b.joblib")
    a, b = model.predict(X), joblib.load(tmp_path / "b.joblib").predict(X)
    for field in ("raw_mean", "point", "lower80", "upper95", "var_noise", "var_coef", "var_total"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
