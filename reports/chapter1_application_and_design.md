<!--
Source of report chapter 1 (task 7.1). Owner: Ariel. Rewrite of the 2026-11-12 draft (PR 62) after the real
artifacts and all four screens existed.
Every number comes from artifacts/predictions.csv, artifacts/config.json, artifacts/data_audit.csv and
artifacts/inputs.csv; the walkthrough values were also recomputed at runtime from the saved models
(app.runtime_forecast), as the Forecast screen does.
-->

# 1. Application and design

## 1.1 The task

The application supports an operations analyst at a bike-sharing service who wants to anticipate busy hours and
judge which forecasts can be trusted. The target is `cnt`, the total number of rentals recorded across the whole
system during one hour. A forecast for 08:00 estimates the rentals between 08:00 and 08:59.

The dashboard replays historical forecasts. The analyst picks a recorded hour from the final test period
(1 August to 31 December 2012, 3,632 recorded hours) and a model, and receives the forecast that could have been
issued at the start of that hour. Only then can the recorded count be revealed.

A forecast may use two kinds of information: calendar facts about the target hour, and observations from hours that
had already ended. Following the assignment, each completed hour's count and weather become available as soon as the
hour ends. At 08:00, therefore, the 07:00 row is known and the 08:00 row is not. `casual` and `registered` add up to
`cnt`, and `instant` is a row number, so all three are removed when the file is loaded and never reach a model
(`config.json → excluded_columns`).

The work is split in two, as the assignment requires (PDF p.2). An offline script builds the inputs, fits the five
models on training hours (2011-01-01 to 2012-04-30), chooses their settings and the default model on validation
hours (2012-05-01 to 2012-07-31), freezes those choices, and saves the models and all results. The dashboard loads
those files. It never refits a model and never chooses a setting.

## 1.2 The four screens

| Screen | What the analyst can do | Where the numbers come from |
| --- | --- | --- |
| Data overview | Browse source rows and field definitions. For a chosen date range: observed and missing hours, the hourly series with gaps, and mean rentals by hour and working-day status. The data audit by period, with a download. Training and validation count distributions on shared bins, with their total variation distance. | `hour.csv` for the date-range views; `data_audit.csv`, `count_distribution.csv` |
| Forecast one hour | Choose a recorded test hour and a model, press **Forecast**, and see the point forecast, the setting, the 80% and 95% intervals where the model has them, and the Bayesian variance parts. **Inputs used** lists each input with its value and source time. **Reveal actual count** shows the recorded count and the error. Changing the hour or model clears both. | The saved preprocessing and model, applied to inputs built at runtime; the recorded count from `predictions.csv`, read only on Reveal |
| Compare models | Validation selection next to the full-test scores, with the default marked; the Poisson probability score; recorded against forecast counts for a chosen model and date range; downloads of the scores and of the displayed rows. | `validation_results.csv`, `metrics.csv`, `predictions.csv` |
| Inspect model behaviour | Five tabs: interval coverage by hour and working-day status; the Lasso penalty experiment; the calendar-only against full-input Ridge experiment; the default model's ten largest test errors with their inputs; its residuals by hour. | `metrics_coverage.csv`, `validation_results.csv`, `lasso_path.csv`, `predictions.csv`, `inputs.csv`, `metrics_residuals_by_hour.csv` |

Result tables and plots name their period and date range. A missing hour is shown as a gap, never as zero, and cannot
be selected for a forecast. A model without a predictive distribution (baseline, Ridge, Lasso) shows its intervals
as *Unavailable*. A missing or unreadable file produces a message in its own section instead of a number.

## 1.3 Code organisation and module interfaces

| Module | Responsibility | Main interface (inputs → outputs) |
| --- | --- | --- |
| `data.py` | Read `hour.csv`, build the hourly time index, remove the three excluded columns, audit missing, duplicate and invalid rows | `load_hourly(path)` → DataFrame indexed by timestamp; `audit(hourly, periods)` → `data_audit.csv` rows |
| `features.py` | Calendar inputs and the seven history inputs by exact timestamp lookup; imputation, one-hot encoding and scaling fitted on training hours only | `build_raw_features(hourly, targets)` → one row per target: each value, its source time and missing flag; `Preprocessor.fit(train_raw)`, `.transform(raw)` → 59-column matrix and names, `.save/.load` |
| `models.py` | The five models | `Model(**params).fit(X, y, calendar)`; `.predict(X, calendar)` → `Forecast` (raw mean, scored point, 80%/95% endpoints or `None`, Bayesian variances or `None`) |
| `metrics.py` | MAE, RMSE, Poisson negative log-probability, interval coverage and width, residuals by hour, histogram bins, total variation | pure functions on arrays; they raise an error on NaN, empty input or mismatched lengths |
| `train_evaluate.py` | The offline run: audit, inputs, preprocessing, validation search, experiments, freeze, save and reload, replay, result files | `python train_evaluate.py --config config.json` → `artifacts/` (`run_pipeline(config, out_dir)`) |
| `app.py` | The Streamlit dashboard | reads `artifacts/` and `hour.csv`; `forecast_one_hour(artifacts, model, t)` → a forecast or a message, never a made-up number; `recorded_count(artifacts, t)` → the outcome, called only on Reveal |
| `checks/` | Executable checks of time availability, frozen choices, numerical results and the screens | `python -m pytest checks` |

The offline run proceeds in a fixed order, and each step protects one rule:

1. Load and audit the data.
2. Build the inputs for every recorded hour.
3. Fit the preprocessing on training hours only.
4. Fit every candidate configuration on training hours and score it on validation hours.
5. Run the Lasso and history experiments, on training and validation hours only.
6. Choose each model's configuration and the default model, and **write those choices to `artifacts/config.json`
   before any test hour is used**.
7. Save the fitted objects, load them back, and stop if the reloaded copies differ from the ones in memory.
8. Replay validation and test with the reloaded copies, attaching each recorded count only after its forecast
   exists, and write the result files.

`docs/outputs.md` documents every result file and column, with units and the meaning of an empty field.

## 1.4 How input construction keeps the outcome out

The rule (PDF p.2, p.22) is that a forecast for hour *t* may read only the calendar of *t* and hours that ended before
*t*. Three mechanisms enforce it.

1. **Exact timestamps, not row positions.** Every history value is read by looking up the timestamp *t − k* hours
   (`features.build_raw_features`), never the previous row of the file. The file is missing 165 hours, so the row
   above a target is not always one hour earlier. When the looked-up hour is missing, the value is flagged as
   missing and replaced with the training median. It is never taken from another hour.
2. **The dashboard passes only what was known at issue time.** `app.known_at_issue_time(hourly, t)` keeps the
   completed hours from *t* − 168 h to *t* − 1 h, plus one row for *t* with only its `holiday` and `workingday`
   fields. The target hour's count and weather never reach the input builder. For 2012-08-01 08:00 the frame has 169
   rows, and the last one holds only those two fields.
3. **The outcome is attached afterwards.** In the offline replay each forecast is computed from the inputs first,
   and the recorded count is joined to it only to score it. In the dashboard a separate function, `recorded_count`,
   reads the count only when the analyst presses Reveal.

The checks in `checks/test_leakage_and_missing.py` and `checks/test_runtime_forecast.py` establish this. They:

- change the target hour's count and weather, and every later hour, and require the inputs and the forecast to stay
  the same;
- change an eligible earlier hour and require the matching input to change;
- remove the previous hour and require a missing flag, not the value from two hours earlier;
- change test-period values and require every frozen parameter and choice to stay the same.

## 1.5 Two design choices

### Choice 1: the test replay uses the reloaded models, not the ones in memory

**Problem.** The dashboard must reproduce the saved forecasts within a stated tolerance (PDF p.2; here 1e-6,
`config.json → prediction_tolerance`). Saving can lose state without anyone noticing, for example a field that does
not survive pickling. If that happened, `predictions.csv` would describe models that the dashboard never loads.

**Implemented.** Right after the validation choices are frozen, `train_evaluate.py` saves the preprocessing and the
five selected models, loads them back, and compares the reloaded copies with the in-memory objects on every recorded
hour (`verify_reload`). If any forecast field differs by more than the tolerance, the run stops with
`ReloadMismatch` and writes no predictions. The validation and test replay that produces `predictions.csv` then runs
on the **reloaded** copies, so the saved forecasts come from exactly the files the dashboard loads.

**Alternatives considered.**
(a) Replay with the in-memory models and save them afterwards. This is simpler, but the agreement between the saved
files and the predictions would be assumed rather than established.
(b) Keep (a) and only compare the app with `predictions.csv` in a separate check. That catches a mismatch later,
after the results have already been written and possibly quoted.

**Evidence.** `checks/test_pipeline.py::test_pipeline_stops_when_a_reloaded_model_differs` gives the pipeline a Ridge
model that loses part of its state when pickled, and requires the run to stop before `predictions.csv` exists. In
addition, `checks/test_runtime_forecast.py` recomputes the forecast the dashboard way, from the saved files, for every
test hour and every model (5 × 3,632), and requires agreement with `predictions.csv` within the tolerance.

### Choice 2: the dashboard displays saved results and computes no score

**Problem.** If the app recomputed MAE, coverage or the default model from the predictions, two code paths would
produce the "same" number, and they could drift apart.

**Implemented.** Every score on the Compare and Inspect screens is read from the files the offline run wrote. The
forecast on the Forecast screen is computed at runtime, as the assignment requires (PDF p.1, p.15), but by the saved
model, and the screen states its difference from the saved forecast. The only values computed from data at runtime
are the descriptive statistics of the Data overview screen (counts and means for a date range the analyst chooses),
because they depend on that choice.

**Alternative considered.** Compute the scores inside the app from `predictions.csv`. There would be less to save,
but there would be two implementations to keep consistent, and the app could show a score that no saved file
contains.

**Evidence.** The checks compare the displayed tables with the files value for value, and the downloaded CSV with the
displayed rows (`checks/test_compare_models.py`, `checks/test_inspect_screen.py`). Writing this check exposed a real
defect. pandas' default CSV float parser can return a value one unit in the last place away from the text in the
file (for example `243.59862520297636` for `243.5986252029764`), so a displayed number was not exactly the saved one.
All CSV reads now use `float_precision="round_trip"` (`ai_log.md`, entry 6).

## 1.6 Walkthrough of one replay: 2012-08-01 08:00

This is the hour the assignment uses as its example (PDF p.15). The steps below are what the analyst sees on
*Forecast one hour*.

**1. Selection.** Hour 2012-08-01 08:00, model Ridge regression (the default, α = 0.01), then **Forecast**.

**2. Inputs.** The calendar inputs are known in advance: hour 8, weekday 3 (Wednesday, with the dataset's Sunday = 0
convention), month 8, holiday 0, workingday 1. Each history input is looked up by exact timestamp:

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
and the 08:00 weather are not read. The saved preprocessing then encodes the calendar fields and scales the history
values with the training means and standard deviations, giving the 59-column input vector.

**3. Forecast.** The saved Ridge model returns **664.38** rentals. Ridge has no predictive distribution, so its
intervals show *Unavailable*. Under the forecast, the screen states that it "Agrees with the saved forecast in
`predictions.csv` (|difference| = 0.0e+00, tolerance 1e-06)".

**4. Reveal.** **Reveal actual count** shows the recorded count, **681**. The signed error (actual − forecast) is
**+16.62**: Ridge under-forecast this hour by about 17 rentals.

**5. The same hour with the other models.** Switching the model clears the forecast and the revealed count. Each
forecast below was also recomputed at runtime and equals the saved one (`predictions.csv`, which keeps the unrounded
values):

| Model | Point forecast | 80% interval | 95% interval | Signed error |
| --- | ---: | --- | --- | ---: |
| Seasonal baseline (mean of 08:00 on working days) | 392.00 | Unavailable | Unavailable | +289.00 |
| Ridge regression (default) | 664.38 | Unavailable | Unavailable | +16.62 |
| Lasso regression | 664.39 | Unavailable | Unavailable | +16.61 |
| Poisson count forecast | 1018.40 | [978, 1059] | [956, 1081] | −337.40 |
| Bayesian linear regression | 664.37 | [602.04, 726.69] | [569.05, 759.68] | +16.63 |

The three linear models agree to within 0.03 rentals and miss by about 17. The baseline, which uses only the hour and
the working-day status, misses by 289; section 3.4 measures how much the history inputs add over all validation
hours. Poisson over-forecasts by 337, and 681 lies outside both of its intervals. The Bayesian intervals contain 681;
section 2.6 calculates this forecast and its variance step by step. One hour says little about coverage in general:
over the whole test period the Bayesian 80% interval contains 72.30% of the recorded counts and the Poisson 80%
interval 23.46% (section 3.2).

**6. After the hour.** Once 08:00 has ended, its count of 681 becomes valid history: it is the "count one hour
earlier" for the 09:00 forecast. The fitted coefficients, the training medians and the selected settings stay
unchanged.

## 1.7 How this work was produced

As the assignment asks (PDF p.24), the software was designed, implemented and checked with an AI coding assistant.
`ai_log.md` records those interactions, including the proposals the team rejected or corrected, for example the
procedure for the Bayesian noise variance (entry 8).

The report was written with the same assistant's help in drafting and editing the text. Its content rests on the
team's decisions and checks: the methods and settings, the design choices, which results to report and how to read
them. Numbers come from the saved results in `artifacts/`, from the raw data file or a named script, or from a
record the text cites (`docs/checks_record.md`, `ai_log.md`). The owner of each section reviewed it, corrected it
where needed, and approved it before submission; `ai_log.md` entry 11 records one such correction, where an
AI-drafted hypothesis that named outside events was removed from section 2.1.

The screen recording was made by a script that operates the real app (`scripts/record_demo.py`, written with the
assistant), under the team's close supervision: the team decided what it shows and how the values on screen are checked
against the saved files, went over the script, and watched the whole video before submission. The cursor, the captions
and three cards were added to the picture.
