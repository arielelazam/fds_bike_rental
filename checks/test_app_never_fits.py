"""The dashboard uses the saved models and never fits anything, and it changes no saved file.

PDF p.1: the Forecast button "applies the loaded model without retraining." PDF p.22: "The app uses fixed saved
models/settings and results." Until now this was visible in app.py but not asserted.

What these checks establish, on the committed artifacts/ and the real hour.csv:
  * with every fit of the project and of scikit-learn replaced by a function that fails, the four screens open and
    all five models forecast and reveal, so no screen and no forecast fits a model, the preprocessing or a scaler;
  * the replacement itself works: the pipeline's own fitting code does fail under it;
  * after using the screens, no file in artifacts/ has changed.

Owner: Ariel (C)
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
import pytest
import sklearn.linear_model
import sklearn.preprocessing
from streamlit.testing.v1 import AppTest

import features
import models

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "artifacts"
MODEL_IDS = ("baseline", "ridge", "lasso", "poisson", "bayesian")
SCREENS = ("Data overview", "Forecast one hour", "Compare models", "Inspect model behaviour")
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "raw" / "hour.csv").is_file(), reason="needs the real hour.csv")


class FittedInTheApp(AssertionError):
    """Something was fitted while the dashboard was running."""


def refuse(self, *args, **kwargs):
    raise FittedInTheApp(type(self).__name__)


def fitting_classes() -> set[type]:
    """Every class that defines a fit used by the project's models and features, or by scikit-learn's linear models and
    preprocessing (base classes included: PoissonRegressor, for example, inherits its fit)."""
    found = set()
    for module in (models, features, sklearn.linear_model, sklearn.preprocessing):
        for _, cls in inspect.getmembers(module, inspect.isclass):
            found |= {base for base in cls.__mro__ if "fit" in vars(base) or "fit_transform" in vars(base)}
    return found


@pytest.fixture
def no_fitting(monkeypatch):
    for cls in fitting_classes():
        for name in ("fit", "fit_transform"):
            if name in vars(cls):
                monkeypatch.setattr(cls, name, refuse)

    def refuse_posterior(*args, **kwargs):
        raise FittedInTheApp("bayesian_posterior")

    monkeypatch.setattr(models, "bayesian_posterior", refuse_posterior)


def open_app(monkeypatch) -> AppTest:
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(REAL))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def digest() -> dict[str, str]:
    return {str(p.relative_to(REAL)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(REAL.rglob("*")) if p.is_file()}


def test_the_replacement_really_stops_fitting(no_fitting):
    X, y = np.random.default_rng(0).normal(size=(30, 3)), np.arange(30.0)
    for cls in (models.SeasonalBaseline, models.RidgeModel, models.LassoModel, models.PoissonModel,
                models.BayesianLinearRegression, features.Preprocessor):
        with pytest.raises(FittedInTheApp):
            cls.fit(object.__new__(cls), X, y)
    for cls in (sklearn.linear_model.Ridge, sklearn.linear_model.Lasso, sklearn.linear_model.PoissonRegressor,
                sklearn.preprocessing.OneHotEncoder, sklearn.preprocessing.StandardScaler):
        with pytest.raises(FittedInTheApp):
            cls().fit(X, y)


@pytest.mark.parametrize("screen", SCREENS)
def test_every_screen_opens_without_fitting(monkeypatch, no_fitting, screen):
    at = open_app(monkeypatch)
    at.sidebar.radio[0].set_value(screen).run()
    assert not at.exception, at.exception


def test_every_model_forecasts_without_fitting_and_no_saved_file_changes(monkeypatch, no_fitting):
    before = digest()
    at = open_app(monkeypatch)
    at.sidebar.radio[0].set_value("Forecast one hour").run()
    for model in MODEL_IDS:
        at.selectbox(key="fc_model").set_value(model).run()
        at.button(key="fc_go").click().run()
        assert not at.exception, (model, at.exception)
        shown = {m.label: m.value for m in at.metric}
        assert "Point forecast (rentals in this hour)" in shown, model
        assert any("Agrees with the saved forecast" in c.value for c in at.caption), model
        at.button(key="fc_reveal").click().run()
        assert "Recorded count" in {m.label for m in at.metric}, model
    assert digest() == before and "predictions.csv" in before
