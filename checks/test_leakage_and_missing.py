"""Anti-leakage, missing-hour and frozen-transformation checks (spec §7.1–7.3).

Owner: Member A (leakage + missing hours), Member C (frozen artifacts).
Remove the skip marker from each test as it is implemented.
"""
import pytest

TODO = pytest.mark.skip(reason="TODO — see PROJECT_PLAN.md, milestone M6")


@TODO
def test_changing_target_hour_and_future_rows_does_not_change_inputs_or_forecast():
    """Mutate cnt + weather at t and all rows > t -> features and forecast at t identical."""


@TODO
def test_changing_earlier_hour_updates_matching_history_feature():
    """Mutate cnt at t-24h -> previous_day_count changes."""


@TODO
def test_missing_previous_hour_is_flagged_not_shifted():
    """2011-01-02: 04:00 exists (cnt=3), 05:00 missing, 06:00 exists.
    For t=06:00, previous_hour_count is missing (flag True), NOT 3."""


@TODO
def test_recorded_zero_is_kept_with_flag_false():
    """A real cnt=0 at t-1h -> previous_hour_count == 0 and missing flag False."""


@TODO
def test_24h_mean_complete_and_incomplete_window():
    """Counts 1..24 -> mean 12.5; delete one timestamp -> mean flagged missing."""


@TODO
def test_test_period_changes_do_not_alter_frozen_parameters():
    """Mutate test rows -> medians, encoder, scaler, weights, default model unchanged."""


@TODO
def test_reloaded_models_reproduce_saved_predictions():
    """Load artifacts/models -> predictions match predictions.csv within tolerance."""
