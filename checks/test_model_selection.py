"""Validation-based selection and the default model (task 4.3; PDF p.13 §1–3, p.8 §3, p.23 §2).

What these checks establish:
  * the PDF's illustrative example picks Ridge;
  * within a family the lowest validation MAE wins, ties go to the smaller penalty
    (Bayesian: smaller alpha, then smaller sigma2);
  * across families ties go to the fixed model order, so the simpler baseline can win;
  * the result does not depend on row order, and diagnostic experiments are never selected;
  * unfair or incomplete inputs (different validation hours, missing family, NaN) are refused;
  * test replay is refused until the choices are frozen.

Owner: Ariel (C)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from train_evaluate import (
    MODEL_ORDER,
    SelectionError,
    freeze_selection,
    require_frozen,
    select_configurations,
    select_default_model,
)

N_VAL = 2208  # observed validation hours (notebook 02, task 1.5)


def rows(*items, experiment="model_selection", n_hours=N_VAL):
    """items: (model, params-dict, val_mae)."""
    return [{"experiment": experiment, "model": m, "params": json.dumps(p), "val_mae": mae, "n_hours": n_hours}
            for m, p, mae in items]


def frame(*items, extra=()) -> pd.DataFrame:
    return pd.DataFrame(rows(*items) + list(extra))


PDF_EXAMPLE = (  # PDF p.13 illustrative validation MAEs of the selected configurations
    ("baseline", {}, 50.0),
    ("ridge", {"alpha": 1.0}, 35.0),
    ("lasso", {"alpha": 0.1}, 38.0),
    ("poisson", {"alpha": 0.01}, 40.0),
    ("bayesian", {"alpha": 0.01, "sigma2": 9000.0}, 36.0),
)


def selected(marked: pd.DataFrame) -> dict[str, dict]:
    s = marked[(marked["experiment"] == "model_selection") & marked["selected"]]
    return {r.model: json.loads(r.params) for r in s.itertuples()}


# ------------------------------------------------------------------ the rule


def test_pdf_illustrative_example_selects_ridge():
    marked = select_configurations(frame(*PDF_EXAMPLE))
    assert select_default_model(marked) == "ridge"


def test_lowest_validation_mae_wins_within_family():
    df = frame(*PDF_EXAMPLE, ("ridge", {"alpha": 10.0}, 34.5), ("ridge", {"alpha": 100.0}, 41.0))
    marked = select_configurations(df)
    assert selected(marked)["ridge"] == {"alpha": 10.0}
    assert marked["selected"].sum() == len(MODEL_ORDER)            # exactly one per family


def test_within_family_tie_goes_to_smaller_penalty():
    df = frame(("baseline", {}, 50.0),
               ("ridge", {"alpha": 10.0}, 35.0), ("ridge", {"alpha": 0.1}, 35.0), ("ridge", {"alpha": 1.0}, 35.0),
               ("lasso", {"alpha": 0.1}, 38.0), ("poisson", {"alpha": 0.01}, 40.0),
               ("bayesian", {"alpha": 0.1, "sigma2": 4500.0}, 36.0),
               ("bayesian", {"alpha": 0.01, "sigma2": 18000.0}, 36.0),
               ("bayesian", {"alpha": 0.01, "sigma2": 9000.0}, 36.0))
    s = selected(select_configurations(df))
    assert s["ridge"] == {"alpha": 0.1}
    assert s["bayesian"] == {"alpha": 0.01, "sigma2": 9000.0}       # smaller alpha first, then smaller sigma2


def test_cross_family_tie_goes_to_model_order_so_baseline_can_win():
    tie = frame(("baseline", {}, 35.0), ("ridge", {"alpha": 1.0}, 35.0), ("lasso", {"alpha": 0.1}, 35.0),
                ("poisson", {"alpha": 0.01}, 40.0), ("bayesian", {"alpha": 0.01, "sigma2": 9000.0}, 35.0))
    assert select_default_model(select_configurations(tie)) == "baseline"

    later_tie = frame(("baseline", {}, 50.0), ("ridge", {"alpha": 1.0}, 40.0), ("lasso", {"alpha": 0.1}, 38.0),
                      ("poisson", {"alpha": 0.01}, 36.0), ("bayesian", {"alpha": 0.01, "sigma2": 9000.0}, 36.0))
    assert select_default_model(select_configurations(later_tie)) == "poisson"


def test_baseline_wins_when_it_is_best():
    best_baseline = frame(("baseline", {}, 30.0), *PDF_EXAMPLE[1:])
    assert select_default_model(select_configurations(best_baseline)) == "baseline"


def test_ties_are_exact_not_rounded():
    df = frame(*PDF_EXAMPLE[:1], ("ridge", {"alpha": 1.0}, 35.0 + 1e-12), *PDF_EXAMPLE[2:4],
               ("bayesian", {"alpha": 0.01, "sigma2": 9000.0}, 35.0))
    assert select_default_model(select_configurations(df)) == "bayesian"


def test_result_does_not_depend_on_row_order():
    df = frame(*PDF_EXAMPLE, ("ridge", {"alpha": 10.0}, 35.0), ("lasso", {"alpha": 1.0}, 39.0))
    reference = (selected(select_configurations(df)), select_default_model(select_configurations(df)))
    for seed in range(5):
        shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        marked = select_configurations(shuffled)
        assert (selected(marked), select_default_model(marked)) == reference


def test_diagnostic_experiments_are_never_selected():
    """A calendar-only Ridge or a Lasso-path row with a lower MAE must not become the chosen model."""
    extra = (rows(("ridge", {"alpha": 0.01}, 1.0), experiment="history")
             + rows(("lasso", {"alpha": 0.001}, 1.0), experiment="lasso_path"))
    marked = select_configurations(frame(*PDF_EXAMPLE, extra=extra))
    assert not marked.loc[marked["experiment"] != "model_selection", "selected"].any()
    assert select_default_model(marked) == "ridge"


# ------------------------------------------------------------------ refused inputs


def test_different_validation_hours_are_refused():
    df = pd.DataFrame(rows(*PDF_EXAMPLE[:4]) + rows(PDF_EXAMPLE[4], n_hours=N_VAL - 1))
    with pytest.raises(SelectionError, match="different numbers of validation hours"):
        select_configurations(df)


def test_missing_family_is_refused():
    with pytest.raises(SelectionError, match="no model_selection candidates"):
        select_configurations(frame(*PDF_EXAMPLE[:4]))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_mae_is_refused(bad):
    with pytest.raises(SelectionError, match="non-finite"):
        select_configurations(frame(*PDF_EXAMPLE[:4], ("bayesian", {"alpha": 0.01, "sigma2": 9000.0}, bad)))


# ------------------------------------------------------------------ freezing


def test_freeze_writes_choices_and_guard_blocks_test_replay_until_then():
    config = {"periods": {}, "tie_break_rule": "..."}
    with pytest.raises(SelectionError):
        require_frozen(config)                                       # nothing frozen yet

    frozen, marked = freeze_selection(config, frame(*PDF_EXAMPLE, ("ridge", {"alpha": 10.0}, 37.0)))
    require_frozen(frozen)                                           # now allowed
    assert frozen["default_model"] == "ridge"
    assert frozen["selected"]["ridge"] == {"alpha": 1.0}
    assert frozen["selected"]["baseline"] == {}
    assert frozen["selected_validation_mae"]["ridge"] == 35.0
    assert config.get("default_model") is None                      # input config is not mutated
    assert marked["selected"].sum() == len(MODEL_ORDER)
