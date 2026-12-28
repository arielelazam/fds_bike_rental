<!--
Source of report chapter 4 (task 7.4).
Owner: Doron (taking Chapter 4 by agreement with Or).
Readability pass on 2026-11-28 (shorter sentences, rounded numbers in running text), approved in advance by Doron
and Or by phone, for their review in the PR. Two corrections in the same pass: the Bayesian validation coverage now
comes from the saved predictions (71.15% / 83.61%) instead of the earlier comparison run in ai_log entry 8, and 4.4
no longer quotes a check count that had gone out of date.
Every number in 4.1–4.4 comes from artifacts/predictions.csv, artifacts/inputs.csv,
artifacts/models/coefficients.csv, artifacts/models/baseline_table.csv,
artifacts/metrics_residuals_by_hour.csv, artifacts/metrics_coverage.csv, artifacts/config.json,
data/raw/hour.csv, docs/checks_record.md and checks/. Secondary summary diagnostics computed over
artifacts/predictions.csv are reproduced by `python scripts/report_diagnostics.py` (PR #95); the
training-period humidity share is computed directly on data/raw/hour.csv via
`(train["hum"] >= 0.83).mean()`.
-->

# 4. Limitations and improvements

## 4.1 Three concrete large-error cases

In all three cases Ridge followed its history inputs, and they did not reflect the target hour: in Case 1 the
history was normal but the morning was not, and in Cases 2 and 3 a lag came from an unusual hour. The cases come
from Ridge's ten largest test errors (Table 3.6; **Inspect model behaviour → Largest errors**). Inputs and missing
flags are read from `artifacts/inputs.csv`, forecasts and residuals from `artifacts/predictions.csv`, and Ridge's
weights from `artifacts/models/coefficients.csv`. Fields the model does not receive, such as `weathersit` or the
calendar flags of a source hour, are read from `data/raw/hour.csv`. No input is missing in any of the three cases.

| Case | Rank | Target hour | Calendar (`workingday`, `holiday`) | Actual | Ridge forecast | Signed residual | `t-1h` cnt | `t-24h` cnt | `t-168h` cnt | `t-1h` temp / hum / wind |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | `2012-10-02 08:00` (Tue) | `1`, `0` | 134 | 547.80 | −413.80 | 260 | 784 | 805 | 0.58 / 0.83 / 0.1045 |
| 2 | 2 | `2012-09-25 17:00` (Tue) | `1`, `0` | 967 | 576.19 | +390.81 | 495 | 898 | 338 | 0.66 / 0.39 / 0.2985 |
| 3 | 5 | `2012-10-09 08:00` (Tue) | `1`, `0` | 713 | 365.78 | +347.22 | 362 | 397 | 134 | 0.38 / 0.83 / 0.2537 |

*Table 4.1 — Inputs and errors for three of Ridge's ten largest test errors (no missing history input in any
case). Sources: `artifacts/predictions.csv`, `artifacts/inputs.csv`.*

### Case 1: 2012-10-02 08:00 — over-forecast by 414 (actual 134, forecast 547.80)

**Observed evidence.** This is Ridge's largest test error, on a Tuesday working day. The history looked like a
normal morning: 784 rentals at 08:00 the day before and 805 a week before, and 260 at 07:00, above the training
mean for 07:00 on working days (231.38, `artifacts/models/baseline_table.csv`). The mean of the previous 24 hours
was 273.04.

In `data/raw/hour.csv`, `weathersit = 3` (the dataset's light rain / snow / thunderstorm category) is recorded from
06:00 through 11:00, including 07:00, which was already observable at 08:00. Counts were low all morning: 179 at
06:00, 260 at 07:00, 134 at 08:00 and 86 at 09:00 (`ai_log.md` entry 10). The model does not receive
`weathersit`; its previous-hour weather inputs were `temp` 0.58, `hum` 0.83 and `windspeed` 0.1045.

Humidity alone does not mark this morning as unusual. 20.22% of training hours have `hum` ≥ 0.83
(`(train["hum"] >= 0.83).mean()` on the training rows of `data/raw/hour.csv`), and the next morning
(2012-10-03 08:00) had `hum` 0.88, `weathersit = 2` and 809 rentals. The miss also runs against Ridge's
average bias at 08:00, which is an under-forecast of 45.86 (Section 3.6).

**Hypothesis on what the model missed.** The day-before count (+17.40 per standard deviation), the week-before
count (+38.89) and the 08:00 indicator (+83.84) all pointed to a routine Tuesday rush hour, and the continuous
weather inputs gave no clear warning. Ridge followed the usual ramp, while the condition recorded as
`weathersit = 3` coincided with a sharp drop. This does not show that rain caused the drop; a
`previous_hour_weathersit` input would have to be tested on validation first.

### Case 2: 2012-09-25 17:00 — under-forecast by 391 (actual 967, forecast 576.19)

**Observed evidence.** Rank 2, a Tuesday working day at 17:00. Demand almost doubled from 16:00 (495) to 17:00
(967), matching the previous day's 17:00 (898, `weathersit = 1`). At 16:00 the weather was `weathersit = 1`,
`temp` 0.66, `hum` 0.39 and `windspeed` 0.2985. The week-before count was only 338: in `data/raw/hour.csv` that
hour (2012-09-18 17:00) had `weathersit = 3` and `hum` 0.88. The miss has the same sign as Ridge's average bias at
17:00 (+36.34; hourly MAE 141.23, Section 3.6).

**Hypothesis on what the model missed.** Two things likely combined. First, Ridge weighs the week-before count
(+38.89) more than the day-before count (+17.40) and cannot discount a week-old hour that had `weathersit = 3`, so
the 338 pulled the forecast down. Second, the 17:00 weight (+71.40) is added the same way on every day, with no
`hour × workingday` interaction, so it averages two opposite shapes: on working days the training mean rises from
233.62 at 16:00 to 428.13 at 17:00, while on other days it falls from 296.20 to 268.74
(`artifacts/models/baseline_table.csv`).

### Case 3: 2012-10-09 08:00 — under-forecast by 347 (actual 713, forecast 365.78)

**Observed evidence.** Rank 5, a Tuesday working day at 08:00, exactly one week after Case 1. At 07:00 the file
shows `weathersit = 1` and 362 rentals (102 more than a week before), `temp` 0.38, `hum` 0.83 and `windspeed`
0.2537; at 08:00 demand reached 713 (`weathersit = 2`). Both longer lags were unusually low; the recorded fields for
those two hours show:

- the day-before hour, 2012-10-08 08:00 (397 rentals), is marked `holiday = 1, workingday = 0`;
- the week-before hour is Case 1 itself (134 rentals, `weathersit = 3`).

The miss has the same sign as Ridge's average bias at 08:00 (+45.86). Rank 7 (2012-09-10 08:00, a working Monday)
shows the same mismatch: its day-before hour is a Sunday (170 rentals) and its week-before hour a holiday Monday
(127).

**Hypothesis on what the model missed.** The linear model gives the day-before and week-before counts the same
weights whatever the calendar status or weather of those hours. When a holiday a day earlier meets a depressed
count a week earlier, both lags pull a normal Tuesday morning far below the real demand.

## 4.2 Concrete failure modes and proposed improvements

Three failure modes recur. Each was found in the test diagnostics (Section 3.6, **Inspect model behaviour**) and is
already visible on validation (`python scripts/report_diagnostics.py`). Each proposal is a future validation
exercise only: the submitted models, preprocessing and `artifacts/config.json` stay frozen.

### Mode 1: Commute-hour bias and lags from the wrong kind of day

**Observed failure.** Ridge's test residuals repeat at every commute transition: under-forecasts at 07:00
(+50.08), 08:00 (+45.86) and 17:00 (+36.34), then over-forecasts at 09:00 (−45.39), 18:00 (−19.22) and 19:00
(−34.31). The same pattern is already on validation (92 hours per clock hour): +64.69 at 07:00, +41.64 at 08:00,
−38.44 at 09:00, +65.23 at 17:00 and −22.66 at 19:00, with 18:00 near zero (+0.54). Cases 2 and 3 show that fixed
additive weights neither separate working-day from weekend shapes nor tell a lag from a holiday from a lag from a
working day. Case 1 shows that `weathersit` at t − 1 h is recorded before issue time but not given to the model.

**Proposed change.** Three time-available additions, tested one at a time:

1. 48 `hour × workingday` indicators, the grouping `SeasonalBaseline` already uses;
2. two calendar-match flags, `same_workingday_24h` and `same_workingday_168h`, saying whether a lag's source hour
   shares the target's `workingday` status;
3. one-hot `previous_hour_weathersit`, read only from t − 1 h, with its own missing flag.

**Affected code.** `features.py` (`calendar_features`, `build_raw_features`, `Preprocessor`), `config.json`
(feature rules), `app.py` (`known_at_issue_time`, `inputs_used_table`, so the dashboard builds the same inputs), and
`checks/test_leakage_and_missing.py`, `checks/test_preprocessor.py` (the prediction boundary and training-only fit
for the new columns).

**Validation exercise.** Fit the updated `Preprocessor` and tune Ridge on the 11,539 training hours, adding one
change at a time. Compare each on the 2,208 validation hours with the frozen Ridge (validation MAE 50.23), including
the hourly residuals at 07:00–09:00 and 16:00–19:00. Keep a change only if it lowers validation MAE, reduces the
commute-hour bias and passes every time-availability check.

### Mode 2: Poisson mean blow-up and under-coverage

**Observed failure.** Poisson's test RMSE is worse than the baseline's (174.70 vs 162.58), with 207 test forecasts
above 1,000, up to 2,531.51 (`python scripts/report_diagnostics.py`). Its negative log-probability is 25.71
nats/hour, and its 80% and 95% intervals cover only 23.46% and 34.77% of test hours. Validation shows the same:
MAE 83.96 (Ridge 50.23) and Pearson dispersion 37.66 (42.40 on test). Because the Pearson statistic rises both from
errors in the mean (e.g., working-day 18:00 validation mean forecast 1,147.01 vs actual 700.83) and from excess
variation beyond Var = μ, excess variation is a **possible cause** alongside log-link mean misspecification
(*hypothesis*).

**Proposed change and validation-only check.** Two changes, separated so mean errors are not confounded with interval
width:

1. replace the raw count lags (`previous_hour_count`, `previous_day_count`, `previous_week_count`) in the log-link
   design with `log(1 + count)` before the training-only standardisation, so a rise in recent counts scales μ
   proportionally rather than exponentially;
2. keeping those improved means fixed, compare Poisson intervals against negative binomial intervals
   (Var = μ + μ²/κ, with κ estimated on training data only).

Testing step 1 on validation only (penalty kept at α = 10⁻⁵, fitted on training, scored on the same 2,208 validation
hours; frozen models unchanged; `python scripts/revision_diagnostics.py`) shows that a better mean alone lowers the
Pearson statistic from 37.66 to 14.73; the remaining value still mixes both causes:

| Validation comparison (2,208 h, α = 10⁻⁵) | Mean absolute error | Pearson statistic | 95% coverage |
| --- | ---: | ---: | ---: |
| Original counts | 83.96 rentals | 37.66 | 34.78% |
| `log(1 + count)` on 1 h, 24 h, 168 h lags | 43.86 rentals | 14.73 | 48.69% |

*Table 4.2 — Validation-only comparison of original vs. log-transformed count lags for Poisson (`α = 10⁻⁵`, 2,208
validation hours; `python scripts/revision_diagnostics.py`). Cutting mean error by 48% drops the Pearson statistic
from 37.66 to 14.73, yet 95% Poisson intervals still miss over half the counts.*

**Affected code.** `features.py` (an option for log-transformed lags), `models.py` (`PoissonModel` and
`poisson_interval`, or a negative binomial class with its own quantiles), `metrics.py` (negative binomial
log-probability), `train_evaluate.py` (`candidate_grid`, `run_pipeline`), and `checks/test_models.py`,
`checks/test_numerical.py`.

**Validation exercise.** Fit on training and compare with the current Poisson (validation MAE 83.96). First verify
step 1 on validation MAE, discrete negative log-probability and the largest μ. Then, to test whether wider intervals
help after fixing the mean, hold the new `log(1 + count)` means fixed and compare Poisson and negative binomial
intervals on validation coverage (80% and 95%) and mean width.

### Mode 3: One noise variance for every hour in the Bayesian model

**Observed failure.** The Bayesian model uses one training noise variance (σ² = 2,349.13), which is over 97% of the
predictive variance on every test hour (largest coefficient share 2.64%, `python scripts/report_diagnostics.py`).
The mean 80% width therefore stays between 124.54 and 124.67 rentals all day. Test intervals cover 96.7–100% of
overnight hours (00:00–05:00) but only 13.25% at 09:00 and 17.76% at 17:00, and 878 test hours have a negative
lower endpoint at 80%. Validation shows the same: the residual variance is 5,297.01, 2.25 times σ² (5,387.59, 2.29 times, on
test), and the 80% and 95% intervals cover 71.15% and 83.61% of validation hours (validation rows of
`artifacts/predictions.csv`).

**Proposed change.** Estimate the noise variance per (hour, workingday) group from training residuals, falling back
to the overall training value for small groups, and fit a weighted Bayesian regression
(A = αI + ΦᵀWΦ with W = diag(1/σᵢ²)). The predictive variance σ²(h, workingday) + φᵀSφ then narrows overnight and
widens at the commute peaks.

**Affected code.** `train_evaluate.py` (`estimate_sigma2_base`, extended to group variances recorded in
`artifacts/config.json`), `models.py` (`bayesian_posterior`, `bayesian_predictive`, `BayesianLinearRegression`),
and `checks/test_bayesian.py`, `checks/test_pipeline.py` (training-only estimation, a symmetric positive
semi-definite posterior covariance, non-negative predictive variance).

**Validation exercise.** Fit on training and compare with the current Bayesian model (validation MAE 50.23). The
MAE should not get worse; check whether hourly 80% and 95% coverage moves toward nominal both overnight
(00:00–05:00) and at the peaks (07:00–09:00, 17:00); and track the mean width and the number of negative lower
endpoints.

## 4.3 Modelling assumptions

Four assumptions limit how the forecasts should be read.

1. **Immediate hourly availability (PDF p.3).** At the start of hour t (say 08:00), the count and weather of the
   hour just ended (07:00) are assumed to be available with no delay. In real operations, telemetry or weather-feed
   delays could make t − 1 h unavailable, forcing a longer minimum lag or more fallback to training medians. The data
   are also system-wide counts; the dashboard does not model station-level availability.
2. **Gaussian approximation of counts, with constant variance (PDF p.12).** Ridge, Lasso and the Bayesian model
   treat integer counts as a continuous linear mean, which needs clipping at zero on 160–161 test hours. The
   Bayesian intervals assume symmetric errors with one variance, N(μ*, σ² + φᵀSφ). Keeping the negative lower
   endpoints (878 test hours at 80%, 1,097 at 95%) avoids distorting the Gaussian intervals and shows where the
   constant-variance assumption fails: at low overnight counts and at high commute peaks (Section 3.2).
3. **Poisson variance equal to the mean, with μ treated as known (PDF pp.10, 14, 17).** The Poisson model forces
   Var(Y | x) = μ(x) and ignores the uncertainty in μ when computing quantiles and log-probabilities. The Pearson
   statistic is 37.66 on validation and 42.40 on test, and test coverage is 23.46% / 34.77%. Excess variation beyond
   Var(Y | x) = μ is one possible cause, but errors in the predicted mean also inflate the Pearson statistic and shift
   intervals off centre (Section 3.2; in Mode 2 above, log-transforming the count lags lowers the validation Pearson
   statistic from 37.66 to 14.73 while 95% coverage remains 48.69%).
4. **Training-only parameters while demand grows (PDF pp.5, 20).** Medians, scaling, regression weights and the
   Bayesian σ² all stay as fitted on 2011-01-01 to 2012-04-30, and the year is not an input. The lagged counts let
   point forecasts follow the higher 2012 demand without refitting, but the fixed error variance (training σ²
   2,349.13 against a test residual variance of 5,387.59) and the log-link weights do not rescale when demand grows.

## 4.4 Executed correctness checks

A dashboard that starts does not by itself show that inputs respect time, that choices stayed frozen, or that
the uncertainty arithmetic is right. That is established by the automated checks in `checks/` (all pass with
`-W error::UserWarning`, 0 failed and 0 skipped), a clean-environment run, a cross-machine run and a manual
browser check, all recorded in `docs/checks_record.md`.

### What the checks establish

| Property (PDF) | Established by | What the check does |
| --- | --- | --- |
| The target hour and later hours never reach a forecast (p.23 §1) | `test_leakage_and_missing.py::test_changing_target_hour_and_future_rows_does_not_change_inputs_or_forecast`; `test_runtime_forecast.py::test_changing_the_target_hour_or_later_hours_does_not_change_the_runtime_forecast` | changes the target hour's count and weather and every later hour: no input and no forecast of any model changes |
| An earlier hour does reach its input (p.23 §1) | `test_changing_earlier_hour_updates_matching_history_feature` | changes one eligible earlier hour: only its matching input changes |
| History by timestamp, not by row (p.4, p.23 §1) | `test_missing_previous_hour_is_flagged_not_shifted` and the other checks in `test_leakage_and_missing.py`, `test_data.py` | the PDF's gap at 2011-01-02 06:00 is flagged missing instead of taking 04:00's count of 3; a recorded zero stays zero; counts 1–24 give a mean of 12.5 and one removed hour makes it missing; `weekday` uses Sunday = 0; `load_hourly` drops `instant`, `casual`, `registered` and applies the cleaning rules; the PDF p.15 inputs are reproduced |
| Training-only fit, frozen choices (p.23 §2) | `test_leakage_and_missing.py::test_test_period_changes_do_not_alter_frozen_parameters`; `test_pipeline.py::test_changing_test_outcomes_does_not_change_any_choice`, `test_frozen_config_is_on_disk_before_test_replay`; `test_preprocessor.py`, `test_model_selection.py` | the whole pipeline runs twice on the real data, the second time with altered test counts and weather: no median, encoding, scaling value, weight, selected setting or default changes; `config.json` is on disk before the test replay |
| Saved models reproduce the saved forecasts (p.2, p.23 §2) | `test_runtime_forecast.py::test_runtime_forecast_equals_predictions_csv_for_every_test_hour_and_model`; `test_pipeline.py` | the app's runtime forecast equals `predictions.csv` within 1e-6 for every test hour and model; the reloaded `.joblib` objects and the readable CSV/JSON files reproduce it too |
| MAE, RMSE, coverage, width, TV (p.23 §3) | `test_numerical.py::test_mae_rmse`, `test_interval_coverage_inclusive_bounds`; `test_metrics.py::test_coverage_keeps_negative_gaussian_bounds_and_both_ends_inclusive`, `test_every_count_lands_in_exactly_one_bin`, `test_total_variation_pdf_example` | the PDF p.16 example gives MAE 2.0 and RMSE √(14/3) ≈ 2.160; coverage is 2/3 with an outcome on an endpoint and negative bounds kept; histogram bin counts `k` are checked directly on boundary and overflow probes; TV is 0.20 on the PDF p.20 example |
| Poisson uncertainty (p.23 §3) | `test_numerical.py::test_poisson_interval_matches_scipy`; `test_metrics.py::test_poisson_nll_equals_the_formula` | intervals verified independently against the discrete Poisson CDF definition (F(q) ≥ p and F(q − 1) < p by direct PMF sum across small and large means, plus `scipy.stats.poisson.ppf`); the log-probability equals the formula and stays finite at large counts |
| Bayesian uncertainty (p.23 §3) | `test_numerical.py::test_bayesian_posterior_and_predictive`; `test_bayesian.py::test_posterior_solves_the_normal_equations`, `test_gaussian_interval_z_values_and_negative_bounds_kept` | the PDF p.12 example (mean 4, coefficient variance 2, noise 1, total 3) with non-negative variance; a symmetric posterior covariance; negative endpoints kept |

All files are in `checks/`. `models.bayesian_posterior` also solves the linear systems with `np.linalg.solve`
rather than forming an inverse; that is a property of the code, not asserted by a check.

### Dashboard, reproduction and manual check

The screen checks (`checks/test_app_shell.py`, `test_data_overview.py`, `test_forecast_screen.py`,
`test_compare_models.py`, `test_inspect_screen.py`, `test_make_figures.py`, `test_period_labels.py`,
`test_app_never_fits.py`) verify that nothing is fitted while the app runs, that no outcome appears before
**Reveal**, that changing the hour or model clears the previous result, that missing hours cannot be selected,
that models without a distribution show **Unavailable**, and that CSV downloads equal the displayed and saved rows
exactly (`float_precision="round_trip"`).

In the clean-environment run (`docs/checks_record.md` §6.4, 2026-11-26, a fresh clone on Windows with Python
3.13.5), regenerating `artifacts/` took 7.64 s and reproduced every prediction, metric, coefficient, audit count and
frozen setting; only `train_seconds` differed. Three Windows setup problems found in that run were fixed in
`README.md`.

That run used the same computer, so the pipeline was also run on a second machine (`docs/checks_record.md`,
cross-machine section). The linear models agreed to within 1e-11, but Poisson forecasts differed by up to 0.0295,
because the default `PoissonRegressor` solver stops before the minimum at a point that depends on the
floating-point summation order. Refitting the training rows in shuffled orders on one computer reproduced the effect
(0.025); with an exact Newton solver the same test gives 3e-12. `artifacts/` was regenerated with that solver: apart
from training times only Poisson results changed, no forecast by more than 0.024, and no selection changed. With
this solver, runs on two other computers (2026-11-30, same record) agreed with `artifacts/` to within 5e-12 for Poisson
and 1e-11 for the other models, with no interval endpoint, default model or penalty changed. The number of BLAS threads
alone, on one computer, moves forecasts by up to 9e-12.

The manual browser check (`docs/checks_record.md` §6.5, PDF p.23 §4) repeated the chapter 1 replay, switched to the
Bayesian model, opened a large error (2012-09-25 17:00), downloaded the 168 displayed rows, and got a clear message
for a date with 23 missing hours (2012-10-29).
