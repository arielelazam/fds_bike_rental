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

## `inputs.csv`

One row per **recorded validation/test hour**: what every forecast for that hour was built from. These are the same
hours as `predictions.csv`, which you join on `timestamp`. There is no outcome column, so the file can be shown
next to a forecast without revealing `cnt`. Used for the row detail of the largest errors (PDF p.21) and for
chapter 4.

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `timestamp`, `period` | As in `predictions.csv` | — | never |
| `hour`, `weekday`, `month` | Calendar of the target hour. `weekday` uses the UCI convention, Sunday = 0 | — | never |
| `holiday`, `workingday` | 0/1 flags of the target hour, from its own row (known in advance) | — | never |
| `<input>` | Looked-up value of a history input, e.g. `previous_day_count`. The 7 inputs are listed in `features.HISTORY_FEATURES` | rentals/hour, or the UCI weather scale | the source hour is missing (or, for `previous_24_hour_mean`, any of its 24 hours) |
| `<input>__source` | The timestamp that was looked up, `YYYY-MM-DD HH:MM`, or `start..end` for the 24-hour mean. Filled even when the value is missing | — | never |
| `<input>__missing` | `True` when the value was not available | — | never |
| `<input>__used` | Value the model received **before scaling**: the looked-up value, or the **training median** when missing | as `<input>` | never |

Baseline does not use the history inputs. The app labels them `Unused` for that model.

## `metrics.csv`

One row per model, scored on **all recorded test hours** (the same hours for every model).

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `model` | Model id | — | never |
| `period` | Always `test` | — | never |
| `mae` | Mean absolute error of `point` | rentals/hour | never |
| `rmse` | Root mean squared error of `point` | rentals/hour | never |
| `n_hours` | Number of test hours scored | hours | never |
| `train_seconds` | Wall-clock seconds to fit the selected configuration on the training hours, **plus** Preprocessor fit time for the four regression models (Ridge, Lasso, Poisson, Bayesian); the seasonal baseline ignores `Preprocessor`, so its time is fit only. Excludes data loading, feature construction, the other validation candidates and prediction. The same text is saved as `training_time_definition` in the frozen config | seconds | never |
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
default (checked in `checks/test_model_selection.py`). Both experiments read only training and validation rows and
run before the freeze; changing test outcomes leaves every row unchanged (`checks/test_pipeline.py`).

- `lasso_path`: one row per tested Lasso penalty. These are the model-selection fits themselves, not refits, so
  `val_mae` equals the matching `model_selection` row. The coefficients are in `lasso_path.csv`.
- `history`: Ridge over the same penalty grid, twice. With `input_set = full` the rows are the model-selection Ridge
  fits. With `calendar_only` the inputs are hour, weekday, month, holiday and workingday only, through a separate
  Preprocessor fitted on training. Each set keeps its own best penalty. The summary, including calendar-only MAE minus
  full MAE, is in the frozen `config.json` → `history_experiment`.

## `lasso_path.csv`

The fitted Lasso coefficients for every tested penalty (PDF p.18), for the Regularisation panel. Each penalty has one
intercept row, followed by one row per encoded predictor in the Preprocessor's column order.

| Column | Meaning | Units | Empty when |
| --- | --- | --- | --- |
| `alpha` | Lasso penalty (scikit-learn `alpha`) | — | never |
| `term` | `intercept` or `coefficient` | — | never |
| `feature` | `(intercept)`, or the encoded column name, e.g. `hour=08`, `weekday=3`, `previous_day_count` | — | never |
| `coefficient` | Fitted value, on the scale of the transformed input (history inputs are standardised; one-hot and 0/1 columns are not) | rentals/hour per unit of input | never |
| `nonzero` | `|coefficient| > lasso_zero_tolerance` (1e-10). Its sum per penalty is `n_nonzero_coef` in `validation_results.csv` | true/false | intercept rows (not counted) |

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
| `model_files` | Paths, relative to the artifacts folder, of the frozen preprocessor, the five models, `manifest.json` and the readable companions (PDF p.13: "model references") |
| `bayesian_sigma2_estimate` | `{value, method, ridge_alpha, fitted_on}`: the observation-noise variance σ² of the Bayesian model, estimated on training hours only (decision 1). Every Bayesian candidate uses it; only α is chosen on validation |
| `history_experiment` | `{calendar_only, full}`, each with the kept `params`, `val_mae` and `n_hours`, plus `mae_calendar_only_minus_full` (positive = the full inputs had lower validation error) |
| `lasso_experiment` | `zero_tolerance`, the coefficients file (`lasso_path.csv`), and the note that the intercept is excluded from the non-zero count |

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

Written by `data.audit` (task 1.3). One row per period (`train`, `validation`, `test`) plus `all`, which spans
the earliest period start to the latest period end (PDF p.4, p.22).

| Column | Meaning |
| --- | --- |
| `period` | `train`, `validation`, `test` or `all` |
| `start`, `end` | Period bounds from `config.json`, inclusive, `YYYY-MM-DD HH:MM` |
| `expected_hours` | Hours in a continuous hourly calendar from `start` to `end` |
| `observed_hours` | Hours that have a valid row after cleaning |
| `missing_hours` | `expected_hours - observed_hours`: hours with no valid row. No row is ever created for them, and they are never scored |
| `duplicate_rows` | Extra rows dropped because their timestamp was already seen (the first occurrence in file order is kept) |
| `excluded_rows` | Rows dropped because `cnt` was missing, non-finite, negative or non-integer |
| `exclusion_reasons` | `reason: count` for every dropped row in the period, separated by `;`. Empty when nothing was dropped |

Rows are cleaned in this order: invalid target first, then duplicates, so a valid row is never dropped in favour of
an invalid duplicate. In the UCI file every count except `missing_hours` is 0 (165 missing hours: 125 train,
0 validation, 40 test); the duplicate and invalid-target rules are exercised by `checks/test_data.py`.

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

### Readable companions

These are written from the same fitted objects, in plain CSV/JSON, so every saved forecast can be checked without
unpickling anything. `checks/test_pipeline.py::test_readable_model_files_reproduce_predictions_csv` rebuilds
`predictions.csv` from these files alone. On the real data, Ridge, Lasso and Poisson match exactly, and the Bayesian
mean and coefficient variance match to within 1e-12.

| File | Content |
| --- | --- |
| `preprocessing.json` | `feature_names` (column order), `categories` seen in training per calendar variable, and per history input its training `medians` (the imputation value), `means` and `stds` (scaling after imputation), plus the `rules` for a constant column and an unseen category. To rebuild a row: one-hot `hour`/`weekday`/`month`, keep `holiday`/`workingday` and the `__missing` flags as 0/1, scale each history input as `(value − mean) / std`, where value is `__used` in `inputs.csv` |
| `baseline_table.csv` | `group` (`pair` or `overall (fallback)`), `hour`, `workingday`, `mean` (training mean count, rentals/hour), `n` (training hours). The fallback row is the mean over all training hours, used for a pair never seen in training. Empty `hour`/`workingday` on the fallback row |
| `coefficients.csv` | `model` (`ridge`, `lasso`, `poisson`), `term` (`intercept` / `coefficient`), `feature`, `coefficient`. Ridge and Lasso: `raw_mean = b + x'w`. Poisson: `mu = exp(b + x'w)`. `x` is the transformed row described above |
| `bayesian_posterior_mean.csv` | `feature` (`(intercept)` first, then `feature_names`), `posterior_mean` (*m*), `posterior_sd` (√diag *S*) |
| `bayesian_posterior_cov.csv` | The posterior covariance *S*, with rows and columns labelled by `feature`. With φ = (1, x): `mu* = φ'm`, `var_coef = φ'Sφ`, `var_total = σ² + var_coef`. σ² and α are in `config.json` → `selected.bayesian` |

The Lasso coefficients for every tested penalty are in `lasso_path.csv`, and the histogram bins and proportions are in
`count_distribution.csv`, both in the artifacts folder.

Caveat when reading the coefficients: the required input set (PDF pp.6, 19) has exact linear dependencies.
- Each one-hot block (`hour`, `weekday`, `month`) sums to 1, like the intercept.
- `workingday + holiday` equals the sum of `weekday=1…5`.
- The four `previous_hour_*__missing` flags are identical columns, because they all come from the single t − 1h row.

Penalised fits remain unique and forecasts are unaffected. However, a single coefficient in such a group is not
identifiable from the data. Ridge, for example, splits the shared effect equally: the four flags get −21.92 each.
In the Bayesian posterior these directions keep a large `posterior_sd` (about 20–87, against 0.49 to 1.09 for the
seven standardised history inputs). Read these coefficients as a group, not one by one.
