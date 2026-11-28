# Requirements traceability

Each binding requirement of the assignment ([FoDS_Final_Project_B_Classical.pdf](FoDS_Final_Project_B_Classical.pdf)),
by page, with where it is implemented, the check that establishes it, and where the report explains it. Check names
are functions in `checks/`; run them with `python -m pytest checks -W error::UserWarning`. The report's own
"In the report" sentences are listed in [reports/OUTLINE.md](../reports/OUTLINE.md) (requirement checklist).

Compiled on 2026-11-28 from the code and checks on the branch that holds every open change; each check name was
looked up in its file.

## Data, periods and inputs (pp.3–7)

| PDF | Requirement | Implemented in | Established by | Report |
| --- | --- | --- | --- | --- |
| p.3 | Timestamp from `dteday` + `hr`; `casual`, `registered`, `instant` never inputs | `data.load_hourly`, `config.json → excluded_columns` | `test_data.py::test_timestamp_index_sorted_unique_and_leaking_columns_removed`; `test_data_overview.py::test_source_rows_never_show_leaking_columns` | 1.1, 2.1 |
| p.3 | Data overview shows source rows and field definitions | `app._section_source` | `test_data_overview.py` (screen renders on real data) | 1.2 |
| p.4 | Sort, detect duplicates and invalid targets with a documented rule; counts and reasons in `data_audit.csv` | `data.clean_hourly`, `data.audit`; decision 6 (PROJECT_PLAN §7) | `test_duplicate_keeps_first_occurrence_in_file_order`, `test_invalid_target_rows_are_dropped`, `test_invalid_row_does_not_shadow_a_valid_duplicate`, `test_audit_counts_by_period` | 2.1 |
| p.4 | Never manufacture a count for a missing hour; missing targets not scored | `data.py`, `train_evaluate.run_pipeline` (only recorded hours are targets) | `test_data.py::test_missing_hours_are_not_invented`; `test_compare_models.py::test_missing_hours_in_range_are_not_invented` | 2.1 |
| p.4 | Data overview: date-range selector, observed/missing/duplicate/excluded counts, series with gaps, means by hour and working day with group sizes, audit download | `app.page_data_overview` | `test_range_counts_and_gaps_follow_the_selector`, `test_duplicate_and_excluded_counts_follow_the_selector`, `test_hour_workingday_table_matches_groupby`, `test_audit_download_is_data_audit_csv` | 1.2, 2.1 |
| p.5 | Fixed chronological periods, saved in `config.json`; every result labelled with period and dates | `config.json → periods`, `data.assign_period`, `app.period_label` | `test_data.py::test_assign_period_inclusive_bounds_and_outside` | 2.2 |
| p.5, p.7 | Preprocessing and every candidate fitted on training only; frozen before test | `features.Preprocessor.fit`, `train_evaluate.run_pipeline`, `freeze_selection` | `test_preprocessor.py::test_medians_means_and_stds_come_from_training_rows_only`; `test_leakage_and_missing.py::test_test_period_changes_do_not_alter_frozen_parameters`; `test_model_selection.py::test_freeze_writes_choices_and_guard_blocks_test_replay_until_then` | 2.2, 2.3 |
| p.6 | Calendar inputs; one-hot hour/weekday/month; weekday Sunday = 0 | `features.calendar_features`, `Preprocessor` | `test_weekday_follows_sunday_zero_and_matches_source_column`; `test_preprocessor.py::test_column_order_is_fixed_and_readable` | 2.2 |
| p.4, p.6 | Seven history inputs by exact timestamp; 24-hour mean needs all 24 hours; source time kept; zero stays zero | `features.build_raw_features`, `previous_24_hour_mean` | `test_lags_use_exact_timestamps_not_rows`, `test_missing_previous_hour_is_flagged_not_shifted`, `test_24h_mean_complete_and_incomplete_window`, `test_recorded_zero_is_kept_with_flag_false`, `test_pdf_worked_example_2012_08_01_0800` | 1.4, 2.2 |
| p.7 | Training medians with missing flags; scaling fitted after imputation; readable feature names; rules for constant columns and unseen categories | `features.Preprocessor` (`preprocessing.json`) | `test_missing_value_gets_training_median_and_flag`, `test_standardization_is_fitted_after_imputation`, `test_zero_std_column_is_centred_only`, `test_unknown_category_gets_all_zero_one_hot` | 2.3 |

## Models and selection (pp.8–13)

| PDF | Requirement | Implemented in | Established by | Report |
| --- | --- | --- | --- | --- |
| p.8 | Baseline: training mean per (hour, workingday), fallback to the overall mean, fixed, no intervals | `models.SeasonalBaseline`, `models/baseline_table.csv` | `test_models.py` (3.1 checks) | 2.4 |
| p.9 | Ridge ≥ 3 and Lasso ≥ 5 penalties; clip negatives for scoring, keep `raw_mean` | `models.RidgeModel`, `LassoModel`; `config.json → hyperparameter_grids` (5 and 7 values) | `test_models.py` (3.2 checks) | 2.4, 2.5 |
| p.10 | Poisson log-link with L2 penalty, ≥ 3 values; intervals from `poisson.ppf` with μ fixed | `models.PoissonModel` (exact Newton solver), `poisson_interval` | `test_poisson_mean_is_exp_linear_and_intervals_use_ppf`, `test_poisson_fit_does_not_depend_on_the_row_order_on_the_real_data`, `test_poisson_interval_matches_scipy` | 2.4 |
| p.11 | Bayesian: prior N(0, α⁻¹I) incl. intercept; posterior by linear solves; σ² procedure stated | `models.bayesian_posterior`, `BayesianLinearRegression`; `train_evaluate.estimate_sigma2_base` | `test_bayesian.py::test_posterior_solves_the_normal_equations`; `test_pipeline.py::test_bayesian_candidates_share_the_training_sigma2_estimate` | 2.4, 2.5 |
| p.12 | Predictive mean and variance σ² + φᵀSφ; PDF example; negative endpoints kept | `models.bayesian_predictive`, `gaussian_interval` | `test_numerical.py::test_bayesian_posterior_and_predictive`; `test_bayesian.py::test_gaussian_interval_z_values_and_negative_bounds_kept` | 2.6 |
| p.13 | Select within and across families on validation MAE; deterministic tie rule; baseline eligible; candidates saved | `train_evaluate.select_configurations`, `select_default_model`; `validation_results.csv` | `test_model_selection.py` (12 checks, e.g. `test_cross_family_tie_goes_to_model_order_so_baseline_can_win`, `test_different_validation_hours_are_refused`) | 2.5 |

## Dashboard (pp.1–2, 14–21)

| PDF | Requirement | Implemented in | Established by | Report |
| --- | --- | --- | --- | --- |
| p.1–2, p.15 | Forecast with the saved model, no retraining; agrees with `predictions.csv` within a tolerance | `app.forecast_one_hour`, `runtime_forecast`; `config.json → prediction_tolerance` (1e-6) | `test_runtime_forecast_equals_predictions_csv_for_every_test_hour_and_model`; `test_forecast_screen.py::test_forecast_values_equal_saved_row` | 1.5, 1.6 |
| p.15 | Inputs from completed hours only; outcome only after Reveal; selection change clears both; missing hours not selectable | `app.known_at_issue_time`, `recorded_count`, `page_forecast` | `test_input_builder_sees_only_completed_hours_and_the_target_calendar`, `test_nothing_shown_before_forecast`, `test_reveal_only_after_click_and_matches_pdf_example`, `test_changing_selection_clears_forecast_and_reveal`, `test_missing_hours_are_not_selectable` | 1.4, 1.6 |
| p.7, p.15 | Inputs used table: value, source time, missing flag, replacement; baseline marks unused inputs | `app.inputs_used_table` | `test_inputs_used_table_shows_the_pdf_example`, `test_missing_input_shows_flag_and_training_median`, `test_baseline_marks_inputs_it_does_not_use` | 1.6 |
| p.12, p.14 | Intervals for Poisson and Bayesian, Unavailable otherwise; Bayesian variance parts shown | `app.page_forecast` | `test_forecast_screen.py` | 1.2, 2.6 |
| p.16 | Full-test table (MAE, RMSE, hours, training time) with the default marked; actual-vs-forecast plot with model and date range; CSV downloads | `app._section_scores`, `_section_actual_vs_predicted` | `test_test_table_equals_metrics_csv`, `test_default_marked_from_frozen_config_in_both_tables`, `test_downloaded_rows_are_exactly_the_displayed_rows`, `test_complete_score_download_is_metrics_csv` | 3.1 |
| p.17 | Poisson probability score panel; coverage and width overall, by hour and by working day; selectors; empty group Unavailable | `app._section_poisson`, `_panel_coverage`; `metrics_coverage.csv` | `test_poisson_panel_equals_metrics_csv`, `test_coverage_tables_equal_saved_values`, `test_coverage_selectors_offer_only_interval_models_and_two_levels`, `test_empty_coverage_group_is_marked_unavailable` | 3.2 |
| p.18 | Lasso ≥ 5 penalties; MAE and non-zero count plots; coefficient table with intercept separate; comparison across penalties; tolerance stated | `app._panel_regularisation`; `lasso_path.csv`; `config.json → lasso_zero_tolerance` | `test_penalty_table_equals_lasso_path_rows`, `test_coefficient_table_keeps_the_intercept_separate`, `test_comparison_zero_pattern_matches_saved_counts`, `test_regularisation_panel_defaults_to_the_selected_penalty` | 3.3 |
| p.19 | Calendar-only vs full Ridge, each tuned separately, same hours; two-row table with the difference | `train_evaluate.history_experiment`, `app._panel_history` | `test_history_table_has_both_selected_input_sets`, `test_history_difference_is_the_saved_value`; `test_diagnostic_experiments_are_never_selected` | 3.4 |
| p.20 | Training-fitted bins with overflow; proportions and TV; panel separate from the date filter | `metrics.histogram_bins`, `total_variation`; `count_distribution.csv` | `test_total_variation_pdf_example`; `test_distribution_panel_equals_file_and_ignores_the_date_filter` | 3.5 |
| p.21 | Ten largest errors of the validation default, deterministic ties; row opens the hour's details; residuals by hour with n, zero line, empty hour Unavailable | `app._panel_largest_errors`, `_panel_residuals`; `metrics_residuals_by_hour.csv` | `test_largest_errors_use_the_validation_default_and_saved_errors`, `test_tied_absolute_errors_are_ordered_by_timestamp`, `test_detail_of_every_listed_hour_equals_inputs_csv`, `test_residual_table_equals_saved_rows`, `test_empty_residual_hour_is_marked_unavailable` | 3.6, 4.1 |
| p.23 §4 | Invalid or unavailable selections give a message, never a made-up number | `app.forecast_one_hour`, `require` | `test_real_folder_without_models_gives_message_not_number`, `test_missing_metrics_shows_messages_not_numbers`, `test_missing_files_give_messages_not_a_crash` | 4.4 |

## Saved results, checks and submission (pp.22–25)

| PDF | Requirement | Implemented in | Established by | Report |
| --- | --- | --- | --- | --- |
| p.22 | Module responsibilities; result files with the required columns; empty fields documented | `data.py` … `app.py`; [outputs.md](outputs.md) | `test_pipeline.py::test_every_result_file_is_written_with_the_agreed_schema`, `test_metrics_csv_agrees_with_predictions_csv` | 1.3 |
| p.22 | Fitted models and preprocessing saved, readable companions | `artifacts/models/` | `test_reloaded_objects_reproduce_predictions_csv`, `test_readable_files_in_artifacts_reproduce_the_committed_predictions` | 1.5 |
| p.23 | Executable checks of the prediction boundary, frozen choices and numerical outputs; a record of the checks run | `checks/`; [checks_record.md](checks_record.md) | the whole suite: 0 failed, 0 skipped | 4.4 |
| p.24 | At least six AI-use records, two rejected or corrected | [ai_log.md](../ai_log.md) (11 records; entries 1/5, 6, 8, 11 corrected or rejected) | — | 1.7 |
| p.24 | README: Python version, dependencies, data and model locations, commands from a fresh checkout, outputs, run time, all deliverables, Streamlit docs | [README.md](../README.md); pinned [requirements.txt](../requirements.txt) and [constraints.txt](../constraints.txt) | fresh-environment runs in [checks_record.md](checks_record.md) | — |
| p.25 | `report.pdf` with four parts; recording; repository with tag and access | `reports/`, `scripts/build_report.py`; recording script [recording_script.md](recording_script.md) | `test_build_report.py` | whole report |
