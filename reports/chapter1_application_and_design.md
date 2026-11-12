<!--
DRAFT of report chapter 1 (task 7.1). Owner: Ariel.
Sections marked [TODO after models] need the real fitted models (tasks 2.4, 3.1-3.5, 4.x) and must be
filled from the actual artifacts, not estimated. Everything else describes code that exists and is tested.
-->

# 1. Application and design

## 1.1 The task

The application supports an operations analyst at a bike-sharing service who wants to anticipate busy hours and
judge which forecasts can be trusted. The target is `cnt`, the total number of rentals recorded across the whole
system during one hour. A forecast for 08:00 estimates the rentals between 08:00 and 08:59.

The dashboard replays historical forecasts. The analyst picks an hour from the final test period (1 August to
31 December 2012) and a model, and receives the forecast that could have been issued at the start of that hour.
Only then can the recorded count be revealed. A forecast may use two kinds of information: calendar facts about
the target hour, and observations from hours that had already ended. Each completed hour's count and weather are
assumed to become available as soon as the hour ends. `casual` and `registered` add up to `cnt` and `instant` is
a row number, so all three are excluded from every model.

## 1.2 Screens

| Screen | What the analyst can do | Where the numbers come from |
| --- | --- | --- |
| Data overview | Browse source rows and field definitions. Pick a date range and see observed, calendar and missing hours, the hourly series with gaps at missing hours, and mean rentals by hour and working-day status with group sizes. Download the data audit. Compare the training and validation count distributions on shared bins, with the total variation distance. | `hour.csv` for the date-range views; `data_audit.csv` and `count_distribution.csv` for the fixed panels |
| Forecast one hour | Choose a recorded test hour and a model, press **Forecast**, and see the point forecast, the model's setting, 80% and 95% intervals where the model has them, and the three Bayesian variance components. **Reveal actual count** shows the recorded count and the error. Changing the hour or the model clears both. | The saved model and preprocessing, applied to inputs built at runtime |
| Compare models | See the validation selection next to the full-test scores (MAE, RMSE, hours, training time), with the default model marked; the Poisson probability score; an actual-vs-forecast plot for a chosen model and date range; and downloads of the score table and of the displayed rows. | `validation_results.csv`, `metrics.csv`, `predictions.csv` |
| Inspect model behaviour | Interval coverage, the Lasso penalty experiment, the calendar-only vs full-input experiment, and the default model's largest errors and residuals by hour. | `metrics_coverage.csv`, `metrics_residuals_by_hour.csv`, `validation_results.csv`, `predictions.csv` |

Every result is labelled with its period and date range. A missing hour is shown as a gap and is never shown as zero.
A model without a predictive distribution (baseline, Ridge, Lasso) shows its intervals as *Unavailable*.

## 1.3 Code organisation

| Module | Responsibility | Main interface |
| --- | --- | --- |
| `data.py` | Read `hour.csv`, build the hourly time index, audit missing, duplicate and invalid rows | `load_hourly(path) -> DataFrame` indexed by timestamp, leaking columns removed |
| `features.py` | Calendar inputs and the seven history inputs by exact timestamp lookup; imputation, encoding and scaling fitted on training hours | `build_raw_features(hourly, targets)`; `Preprocessor.fit / transform / save / load` |
| `models.py` | The five models | `fit(X, y, calendar)`, `predict(X, calendar) -> Forecast` (raw mean, point, intervals, variances) |
| `metrics.py` | MAE, RMSE, Poisson negative log-probability, interval coverage and width, residuals by hour, histogram bins, total variation | pure functions on arrays, which refuse NaN and mismatched lengths |
| `train_evaluate.py` | The offline run: fit, select on validation, freeze, save, replay validation and test, write all result files | `run_pipeline(config, out_dir, toolkit)` |
| `app.py` | The Streamlit dashboard; loads saved files and models and never retrains | one function per screen; `forecast_one_hour(artifacts, model, t)` |
| `checks/` | Executable checks of time availability, frozen choices, numerical results and the screens | `python -m pytest checks` |

The offline run proceeds in a fixed order. Each step exists to protect one rule:

1. Load and audit the data.
2. Build the inputs for every recorded hour.
3. Fit the preprocessing on training hours only.
4. Fit every candidate configuration on training hours and score it on validation hours.
5. Choose the configuration of each model and the default model, and **write those choices to disk before any test hour is used**.
6. Save the fitted objects and load them back.
7. Replay validation and test with the reloaded objects, attaching each recorded count only after its forecast exists.

The output files and their columns are documented in `docs/outputs.md`.

## 1.4 Two design choices

### Choice 1: the test replay uses the reloaded models, not the ones in memory

**Problem.** The dashboard has to reproduce the saved forecasts within a stated tolerance (here 1e-6). Saving can
lose state without anyone noticing, for example through a field that does not survive pickling or a version
mismatch. If that happened, `predictions.csv` would describe models that the dashboard never loads.

**Implemented.** Right after the validation choices are frozen, `train_evaluate.py` saves the preprocessing and the
five selected models, loads them back, and compares the reloaded copies with the in-memory objects on every
recorded hour. If any difference exceeds the tolerance, the run stops with `ReloadMismatch` and writes no results.
The validation and test replay that produces `predictions.csv` then runs on the **reloaded** copies.

**Alternatives considered.**
(a) Replay with the in-memory models and save them afterwards. This is simpler, but the agreement between the saved
files and the predictions would be assumed rather than established.
(b) Keep (a) and only compare the app with `predictions.csv` in a separate test. That catches a mismatch later, after
the results have already been written.

**Evidence.** `checks/test_pipeline.py` loads the saved files the same way the dashboard does and reproduces
`predictions.csv` within the tolerance. It also feeds the pipeline a model that loses part of its state when
pickled, and checks that the run stops before writing any results.

### Choice 2: the dashboard displays saved results and computes no scores

**Problem.** If the app recomputed MAE, coverage or the default model from the predictions, two code paths would
produce the "same" number, and they could drift apart.

**Implemented.** Every score on the Compare and Inspect screens is read from the files the offline run wrote. The
Forecast screen asks a single provider function for the forecast. The recorded count is read by a separate function,
and only after Reveal. Each section checks its own files: a missing file produces a message in that section, and no
number is shown in its place. The descriptive statistics on the Data overview screen (counts and means for an
analyst-chosen date range) are the only values computed at runtime, because they depend on the selector.

**Alternative considered.** Compute the scores inside the app from `predictions.csv`. That would mean less to save,
but there would be two implementations to keep consistent, and the app could show a score that no saved file contains.

**Evidence.** The checks compare the displayed tables with the files value for value, and compare the downloaded
CSV with the displayed rows byte for byte. Writing this check exposed a real defect. pandas' default CSV float parser
can return a value one unit in the last place away from the text in the file (for example `243.59862520297636` for
`243.5986252029764`), so a displayed number was not exactly the saved one. All CSV reads now use
`float_precision="round_trip"`.

## 1.5 Walkthrough of one replay: 2012-08-01 08:00

**Calendar inputs** (known in advance): hour 8, weekday 3 (Wednesday, with the dataset convention Sunday = 0),
month 8, holiday 0, workingday 1.

**History inputs.** Each value is looked up by its exact timestamp, and each was checked against `hour.csv`:

| Input | Value | Source hour(s) |
| --- | --- | --- |
| Count one hour earlier | 487 | 2012-08-01 07:00 |
| Count 24 hours earlier | 760 | 2012-07-31 08:00 |
| Count 168 hours earlier | 788 | 2012-07-25 08:00 |
| Mean of the previous 24 counts | 300.4167 | 2012-07-31 08:00 to 2012-08-01 07:00 (all 24 hours recorded) |
| Previous-hour temperature (normalised) | 0.64 | 2012-08-01 07:00 |
| Previous-hour humidity (normalised) | 0.83 | 2012-08-01 07:00 |
| Previous-hour wind speed (normalised) | 0.1343 | 2012-08-01 07:00 |

None of these inputs is missing, so no training median is used and all seven missing flags are 0. The 08:00 count
and the 08:00 weather are not read.

**Forecast.** [TODO after models: the default model's name and setting, its point forecast and raw mean, the 80% and 95%
intervals if it has them, and for the Bayesian model the noise, coefficient and total variances. Copy the values from the
Forecast screen and confirm that they equal the matching row of `predictions.csv`.]

**Revealed outcome.** The recorded count is **681**. [TODO after models: the signed error 681 − forecast and the absolute
error.] Once 08:00 has ended, this 681 becomes valid history for the 09:00 forecast. The fitted coefficients, the
training medians and the selected settings stay unchanged.
