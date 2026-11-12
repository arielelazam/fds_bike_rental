# Output files: columns, units and empty values

Everything `python train_evaluate.py --config config.json` writes to `artifacts/` (the folder is set by
`output_dir` in `config.json`). The dashboard reads these files and the saved models. It never retrains,
and it never computes a score that is not in these files.

Conventions that apply to every file:

- **Timestamps** are the *start* of the target hour, written `YYYY-MM-DD HH:MM:SS`. The row for
  `2012-08-01 08:00:00` describes rentals during 08:00–08:59.
- **Counts and forecasts** are in *rentals per hour* for the whole system. Forecasts are never rounded.
- **Floats** are written at full precision. Read them with `pd.read_csv(..., float_precision="round_trip")`
  to get exactly the saved value. The pandas default can differ in the last digit.
- **An empty cell** means "not defined for this row", never zero. Each column below says when it is empty.
  The dashboard shows these cells as *Unavailable*.
- **Missing hours** (timestamps absent from `hour.csv`) have **no row** in any per-hour file. They are not
  forecast and not scored, and no target count is invented for them.
- Model ids: `baseline` (seasonal baseline), `ridge`, `lasso`, `poisson`, `bayesian` (Bayesian linear regression).

---

## `predictions.csv`

One row per **model × recorded validation/test hour**, for the configuration of each model that was selected on
validation. All five models have rows for the same hours.

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `timestamp` | Target hour *t* (start of the hour) | — | never |
| `period` | `validation` (2012-05-01 – 2012-07-31) or `test` (2012-08-01 – 2012-12-31), from the target timestamp | — | never |
| `model` | Model id | — | never |
| `raw_mean` | Unclipped model mean: baseline lookup mean; Ridge/Lasso *b + xᵀw*; Poisson *μ*; Bayesian *μ\* = φᵀm* | rentals/hour | never |
| `point` | Scored point forecast: `max(0, raw_mean)` for Ridge, Lasso and Bayesian; equal to `raw_mean` for baseline and Poisson | rentals/hour | never |
| `actual` | Recorded `cnt` of the target hour, attached **after** the forecast was computed | rentals/hour | never |
| `signed_error` | `actual − point` (positive = under-prediction) | rentals/hour | never |
| `abs_error` | `|actual − point|` | rentals/hour | never |
| `lower80`, `upper80` | Central 80% prediction interval. Poisson: `poisson.ppf(0.10, μ)` and `ppf(0.90, μ)`. Bayesian: *μ\* ± 1.28155·√v\** | rentals/hour | baseline, Ridge, Lasso (no predictive distribution) |
| `lower95`, `upper95` | Central 95% interval. Poisson: `ppf(0.025, μ)`, `ppf(0.975, μ)`. Bayesian: *μ\* ± 1.95996·√v\** | rentals/hour | baseline, Ridge, Lasso |
| `var_noise` | Bayesian observation-noise variance *σ²* | (rentals/hour)² | every model except Bayesian |
| `var_coef` | Bayesian coefficient-uncertainty variance *φᵀSφ* for this input | (rentals/hour)² | every model except Bayesian |
| `var_total` | Bayesian total predictive variance *v\* = σ² + φᵀSφ* | (rentals/hour)² | every model except Bayesian |

Notes:
- Poisson endpoints are integers (count quantiles) and treat *μ* as fixed.
- Bayesian endpoints use the **raw** mean and are **not** clipped. Negative lower endpoints are kept as they are,
  in this file, in the coverage audit and in the app.

## `metrics.csv`

One row per model, scored on **all recorded test hours** (the same hours for every model).

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `model` | Model id | — | never |
| `period` | Always `test` | — | never |
| `mae` | Mean absolute error of `point` | rentals/hour | never |
| `rmse` | Root mean squared error of `point` | rentals/hour | never |
| `n_hours` | Number of test hours scored | hours | never |
| `train_seconds` | Wall-clock seconds to fit the Preprocessor on the training hours **plus** the fit of the selected configuration. Excludes data loading, feature construction, the other validation candidates and prediction. The same text is saved as `training_time_definition` in the frozen config | seconds | never |
| `poisson_nll` | Mean over test hours of −log P(Y = y \| μ), natural log, computed as `-scipy.stats.poisson.logpmf(y, μ)` | nats per hour | every model except Poisson |

## `metrics_coverage.csv`

Interval audit for the two models with intervals (PDF p.17), computed from the **saved** endpoints in
`predictions.csv` on the test period.

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `model` | `poisson` or `bayesian` | — | never |
| `level` | Nominal level, `0.8` or `0.95` | share | never |
| `group_type` | `all`, `hour` or `workingday` | — | never |
| `group` | `all`; hour of day `0`–`23`; or workingday `0`/`1` | — | never |
| `n` | Test hours in the group | hours | never (`0` for an empty group) |
| `coverage` | Share of hours with `lower ≤ actual ≤ upper` (both bounds inclusive) | share 0–1 | `n = 0` |
| `nominal` | Same as `level`, kept for side-by-side display | share | never |
| `mean_width` | Mean of `upper − lower` | rentals/hour | `n = 0` |

## `metrics_residuals_by_hour.csv`

Residual pattern of the **default model** (chosen on validation, not on test) over the test period (PDF p.21).

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `model` | The default model id | — | never |
| `hour` | Hour of day of the target, `0`–`23`. All 24 rows are always present | — | never |
| `mean_residual` | Mean of `actual − point`. Positive = under-prediction on average. A signed mean, so opposite errors cancel | rentals/hour | `n = 0` |
| `n` | Test hours at that hour of day | hours | never (`0` if none) |

## `validation_results.csv`

Every configuration tried on the validation period, plus the two diagnostic experiments.

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `experiment` | `model_selection` (the candidates of the five models), `lasso_path` (Lasso penalty experiment, PDF p.18) or `history` (Ridge calendar-only vs full input, PDF p.19) | — | never |
| `model` | Model id | — | never |
| `params` | Hyperparameters as JSON, e.g. `{"alpha": 1.0}`; Bayesian `{"alpha": …, "sigma2": …}`; baseline `{}` | — | never |
| `val_mae` | MAE of `point` on the validation hours | rentals/hour | never |
| `n_hours` | Validation hours scored (identical for every row) | hours | never |
| `selected` | `model_selection`: the configuration kept for that model. `lasso_path`: the selected Lasso penalty. `history`: the penalty kept for that input set | true/false | never |
| `n_nonzero_coef` | Lasso predictor coefficients with `|w| > 1e-10` (`config.json` → `lasso_zero_tolerance`), intercept excluded | count | rows that are not `lasso_path` |
| `input_set` | `calendar_only` or `full` | — | rows that are not `history` |

The `lasso_path` and `history` rows are diagnostics. They are never used to choose the five models or the
default (checked in `checks/test_model_selection.py`).

## `config.json` (frozen, in `artifacts/`)

The input `config.json` at the repository root, copied, plus the choices made on validation. The pipeline writes
it to disk **before** any test-period score is computed.

| Key | Meaning |
| --- | --- |
| *(all input keys)* | Period boundaries, feature rules, hyperparameter grids, tie rule, preprocessing and histogram rules, tolerances |
| `selected` | `{model id: params}`: the configuration kept for each model |
| `selected_validation_mae` | `{model id: validation MAE}` of those configurations |
| `default_model` | The model with the lowest validation MAE (tie rule: model order, then smaller penalty) |
| `training_time_definition` | What `train_seconds` in `metrics.csv` measures |

## `count_distribution.csv`

Training vs validation count distribution for screen 1 (PDF p.20). Bins are fitted on **training** counts only
(decision 5: 20 equal-width bins from 0 to the training 99th percentile, left-closed, plus an overflow bin) and then
applied unchanged to validation. Test-period counts are not used.

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `bin` | Bin number, `0` … `20` (`20` = overflow) | — | never |
| `label` | Readable range, e.g. `[0, 30.45)` or `[609, inf) overflow` | — | never |
| `lower`, `upper` | Bin bounds; the bin is `lower ≤ cnt < upper`; the overflow bin has `upper = inf` | rentals/hour | never |
| `train_count`, `validation_count` | Observed hours of the period whose `cnt` falls in the bin | hours | never |
| `train_proportion`, `validation_proportion` | Count ÷ observed hours of the period (each column sums to 1) | share | never |
| `n_train`, `n_validation` | Observed hours in each period (same on every row) | hours | never |
| `tv` | Total variation distance ½ Σ \|p − q\| over all bins (same on every row) | 0–1 | never |

## `data_audit.csv`

*Proposed columns, to be confirmed in task 1.3 (`data.audit`). The dashboard shows whatever columns the file has.*
One row per period (`train`, `validation`, `test`) plus `all`.

| Column | Meaning | Units |
| --- | --- | --- |
| `period` | `train`, `validation`, `test` or `all` | — |
| `expected_hours` | Hours in the continuous calendar of the period | hours |
| `observed_hours` | Timestamps present in `hour.csv` after the quality rules | hours |
| `missing_hours` | `expected_hours − observed_hours` (no row; never treated as zero) | hours |
| `duplicate_rows` | Rows dropped because their timestamp was already seen (rule: keep the first in file order) | rows |
| `excluded_rows` | Rows dropped because `cnt` was missing, negative or not an integer | rows |
| `exclusion_reasons` | Short text listing the reasons behind the two counts above; empty when both are 0 | — |

## `models/`

The frozen fitted objects, saved right after the validation-based choices and **before** the test replay.

| File | Content |
| --- | --- |
| `manifest.json` | Lists every file below, plus each model's class and selected `params`, the `default_model`, the readable `feature_names` in column order (e.g. `hour=08`, `previous_day_count`), and the library `versions` used to save them |
| `preprocessor.joblib` | Fitted Preprocessor: training medians, one-hot categories, means and standard deviations, feature order |
| `baseline.joblib`, `ridge.joblib`, `lasso.joblib`, `poisson.joblib`, `bayesian.joblib` | The five selected fitted models |

Why joblib: it stores the fitted state exactly, and it is the standard format for scikit-learn estimators.
A joblib file depends on library versions, so `manifest.json` records them and `requirements.txt` pins them.

How the files are checked: after saving, the pipeline loads them back and stops with `ReloadMismatch` if the
reloaded Preprocessor or any reloaded model differs from the in-memory one by more than `prediction_tolerance`.
The validation and test replay that writes `predictions.csv` then runs **with the reloaded copies**, so
the saved predictions come from exactly the files the dashboard loads.

*Still to come (after models.py, tasks 3.1–3.5):* readable companion files for the report and graders: the baseline
lookup table, the Bayesian *m* and *S*, the Lasso coefficient path, and the histogram bins and proportions.
