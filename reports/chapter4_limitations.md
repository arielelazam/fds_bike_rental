<!--
DRAFT of report chapter 4 (task 7.4).
Owner: Doron (taking Chapter 4 by agreement with Or).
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

To see what drives the default model's worst misses, we inspect three cases from Ridge's ten largest
test errors (Table 3.6; **Inspect model behaviour → Largest errors**). Every input value and missing
flag below comes from `artifacts/inputs.csv`, every forecast and residual from
`artifacts/predictions.csv`, and Ridge's weights from `artifacts/models/coefficients.csv`. When
referring to `weathersit` or historical source rows' own calendar flags — fields that are not passed
to the model — we read them directly from `data/raw/hour.csv`. None of the ten largest test errors
has any missing history input (all seven `__missing` flags are `False` in all three cases).

| Case | Rank | Target hour | Calendar (`workingday`, `holiday`) | Actual | Ridge forecast | Signed residual | `t-1h` cnt | `t-24h` cnt | `t-168h` cnt | `t-1h` temp / hum / wind |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | `2012-10-02 08:00` (Tue) | `1`, `0` | 134 | 547.80 | −413.80 | 260 | 784 | 805 | 0.58 / 0.83 / 0.1045 |
| 2 | 2 | `2012-09-25 17:00` (Tue) | `1`, `0` | 967 | 576.19 | +390.81 | 495 | 898 | 338 | 0.66 / 0.39 / 0.2985 |
| 3 | 5 | `2012-10-09 08:00` (Tue) | `1`, `0` | 713 | 365.78 | +347.22 | 362 | 397 | 134 | 0.38 / 0.83 / 0.2537 |

*Table 4.1 — Inputs and errors for three cases from Ridge's ten largest test errors (no missing history
inputs in any case). Sources: `artifacts/predictions.csv` and `artifacts/inputs.csv`.*

### Case 1: `2012-10-02 08:00` — over-prediction of −413.80 (actual 134, forecast 547.80)

**Observed evidence.** This is Ridge's largest test error (rank 1). The target is a Tuesday working day
with zero missing inputs. Its 24-hour and 168-hour count lags are similar to typical weekday morning
peaks (`previous_day_count = 784` on 1 October 08:00; `previous_week_count = 805` on 25 September
08:00), while the preceding hour recorded `previous_hour_count = 260` at 07:00 (above the training
`(07:00, workingday=1)` mean of 231.38 in `artifacts/models/baseline_table.csv`), with
`previous_24_hour_mean = 273.04`. In
`data/raw/hour.csv`, `weathersit = 3` (the dataset's light-rain/snow/thunderstorm category) is recorded
continuously from 06:00 through 11:00 — including at 07:00 (`t − 1h`, already observable at issue time)
— alongside low counts throughout the morning (`179` at 06:00, `260` at 07:00, `134` at 08:00, `86` at
09:00; `ai_log.md` Entry 10). The model does not receive `weathersit`; its previous-hour weather inputs
are `temp = 0.58`, `hum = 0.83`, and `windspeed = 0.1045`. High humidity alone does not separate this
morning from normal mornings: 20.22% of training hours have `hum ≥ 0.83` (`(train["hum"] >= 0.83).mean()`
on `data/raw/hour.csv`), and the very next morning (`2012-10-03 08:00`) also
recorded `hum = 0.88` with `weathersit = 2` and 809 rentals. In terms of the hourly residual pattern
(Section 3.6), this over-prediction of −413.80 runs opposite to Ridge's average +45.86
under-prediction at 08:00.

**Hypothesis on what the model missed.** Because `previous_day_count` (+17.40 per std),
`previous_week_count` (+38.89 per std), and `hour=08` (+83.84) all pointed to a routine Tuesday rush
hour and the continuous weather inputs gave no clear adverse signal, Ridge followed the usual morning
ramp while the condition recorded in `weathersit = 3` coincided with a sharp drop in rentals. This does
not prove precipitation caused the drop; adding `previous_hour_weathersit` would need to be tested on
validation before making any claim.

### Case 2: `2012-09-25 17:00` — under-prediction of +390.81 (actual 967, forecast 576.19)

**Observed evidence.** Rank 2 overall is a Tuesday working day at 17:00 with zero missing inputs.
Recorded demand nearly doubled from 16:00 (`previous_hour_count = 495`) to 17:00 (`actual = 967`),
matching the previous day's 17:00 peak (`previous_day_count = 898` on 24 September, `weathersit = 1`).
At `t − 1h` (16:00), conditions were recorded as `weathersit = 1` with `temp = 0.66`, `hum = 0.39`, and
`windspeed = 0.2985`. In contrast, the 168-hour lag (`2012-09-18 17:00`) was only
`previous_week_count = 338`; in `data/raw/hour.csv`, that earlier Tuesday 17:00 row had
`weathersit = 3` and `hum = 0.88`. This +390.81 under-prediction aligns directly with Ridge's positive
mean residual at 17:00 (+36.34; hourly MAE 141.23, `python scripts/report_diagnostics.py`, Section 3.6).

**Hypothesis on what the model missed.** Two factors likely combined here. First, Ridge places a
larger positive weight on `previous_week_count` (+38.89 per std) than on `previous_day_count` (+17.40),
with no way to down-weight a week-old observation that occurred under `weathersit = 3`, so the 338
count from 18 September dragged the 25 September forecast down. Second, Ridge uses an additive
`hour=17` weight (+71.40) without an `hour × workingday` interaction, averaging over two opposite
16:00→17:00 shapes in `artifacts/models/baseline_table.csv`: the working-day training mean rises from
233.62 at 16:00 to 428.13 at 17:00, whereas the non-working-day training mean falls from 296.20 at
16:00 to 268.74 at 17:00.

### Case 3: `2012-10-09 08:00` — under-prediction of +347.22 (actual 713, forecast 365.78)

**Observed evidence.** Rank 5 overall is a Tuesday working day at 08:00 with zero missing inputs —
exactly one week after Case 1. At 07:00 (`t − 1h`), `hour.csv` shows `weathersit = 1`, `cnt = 362`
(102 rentals higher than at 07:00 on 2 October), `temp = 0.38`, `hum = 0.83`, and `windspeed = 0.2537`;
at 08:00, demand reached 713 (`weathersit = 2`). Both longer lags, however, were unusually low for a
working-day 08:00, and `hour.csv` shows both from recorded fields alone: `previous_day_count = 397`
comes from `2012-10-08 08:00`, which is marked `holiday = 1, workingday = 0` in `hour.csv`, and
`previous_week_count = 134` is Case 1 (`2012-10-02 08:00`, `weathersit = 3`) echoing seven days later.
This +347.22 miss lies in the same direction as Ridge's +45.86 average under-prediction at 08:00
(Section 3.6). (A similar lag-calendar mismatch appears in rank 7, `2012-09-10 08:00`, a working
Monday whose `t − 24h` source is a Sunday with `cnt = 170` and whose `t − 168h` source is a holiday
Monday with `cnt = 127`.)

**Hypothesis on what the model missed.** The linear model applies the same fixed weights to
`previous_day_count` and `previous_week_count` regardless of whether those historical source hours
shared the target's `workingday` / `holiday` status or weather regime. When a holiday at `t − 24h`
coincides with a depressed week-ago count at `t − 168h`, both long lags pull a normal Tuesday morning
forecast far below actual demand.

## 4.2 Concrete failure modes and proposed improvements

Three recurring failure modes were identified while inspecting the final-test diagnostics (Section 3.6
and **Inspect model behaviour**), and each is also visible on the validation period
(`python scripts/report_diagnostics.py` over `artifacts/predictions.csv`). Each proposal below is
defined for a future validation exercise only; per the chronological protocol, the submitted models,
preprocessing, and `artifacts/config.json` remain frozen when reporting final-test scores.

### Mode 1: Commute-hour residual bias and lag-calendar mismatch in linear models

**Observed failure.** Found on the final-test residual audit (Section 3.6), Ridge's test residuals
repeat at every commute transition: average under-prediction at 07:00 (+50.08), 08:00 (+45.86), and
17:00 (+36.34), followed by average over-prediction at 09:00 (−45.39), 18:00 (−19.22), and 19:00
(−34.31). The same diurnal pattern is already present on **validation** (`python scripts/report_diagnostics.py`,
$n = 92$ hours per clock hour): mean residuals are +64.69 at 07:00, +41.64 at 08:00, −38.44 at 09:00,
+65.23 at 17:00, and −22.66 at 19:00 (18:00 is near zero at +0.54). Cases 2 and 3 further show that
fixed additive weights neither separate working-day from weekend hour shapes nor distinguish a
`t − 24h` or `t − 168h` count taken from a holiday/weekend from one taken from a working day, while
Case 1 shows that `weathersit` at `t − 1h` is unavailable to the model even though it is recorded
before issue time.

**Proposed change.** Add three time-available feature extensions as separate ablations: (a) 48 binary
`hour × workingday` interaction indicators (matching the grouping already used by `SeasonalBaseline`),
(b) two calendar-match indicators (`same_workingday_24h`, `same_workingday_168h`) marking whether the
lag source hour shares the target's `workingday` status, and (c) one-hot `previous_hour_weathersit`
read strictly from `t − 1h` with its own missing flag.

**Affected code.** `features.py` (`calendar_features`, `build_raw_features`, `Preprocessor`),
`config.json` (feature rules), `app.py` (`known_at_issue_time` and `inputs_used_table` so single-hour
replay builds the exact same inputs), and `checks/test_leakage_and_missing.py` /
`checks/test_preprocessor.py` (to verify the prediction boundary and training-only fit on the new
columns).

**Validation exercise.** Fit the updated `Preprocessor` and tune Ridge over its penalty grid on the
11,539 training hours only, adding (a), (b), and (c) one at a time. Evaluate each variant on the 2,208
validation hours against the current frozen Ridge validation MAE (50.2284) and compare validation
per-hour signed residuals at 07:00–09:00 and 16:00–19:00. Keep a feature only if it lowers validation
MAE and reduces peak-hour residual bias without violating any time-availability check.

### Mode 2: Poisson mean blow-up and severe under-coverage from overdispersion

**Observed failure.** On the test audit (Sections 3.1–3.2), Poisson regression finishes worse than the
seasonal baseline in RMSE (174.7038 vs. 162.5811), producing 207 test forecasts above $\mu = 1{,}000$
(up to 2,531.51; `python scripts/report_diagnostics.py`). Its test discrete negative log-probability is
25.7144 nats/hour, and its 80%/95% intervals cover only 23.46% / 34.77% of test hours. The same issue
appears on **validation**: validation MAE is 83.9609 (vs. 50.2284 for Ridge) and Pearson dispersion is
37.66 (42.40 on test; `python scripts/report_diagnostics.py`). This under-coverage is consistent with
strong overdispersion relative to $\text{Var} = \mu$; a misspecified log-link mean likely contributes
as well (*hypothesis*).

**Proposed change.** Test two changes separately and together: (a) replace raw linear count lags in the
log-link design matrix with $\log(1 + \text{count})$ before training-only standardisation, so
increases in recent counts scale $\mu$ proportionally rather than exponentially; and (b) replace the
$\text{Poisson}(\mu)$ interval law with an overdispersed count model (Negative Binomial,
$\text{Var} = \mu + \mu^2 / \kappa$), estimating dispersion $\kappa$ from training data only.

**Affected code.** `features.py` (`Preprocessor` option for log-transformed count lags), `models.py`
(`PoissonModel` and `poisson_interval`, or a Negative Binomial model class with matching quantile
helper), `metrics.py` (Negative Binomial negative log-PMF), `train_evaluate.py` (`candidate_grid`,
`run_pipeline`), and `checks/test_models.py` / `checks/test_numerical.py`.

**Validation exercise.** Fit on the 11,539 training hours and compare on the 2,208 validation hours
against current Poisson (validation MAE 83.9609) across four validation metrics together: validation
MAE, validation discrete NLL, maximum validation $\mu$ (checking that extreme over-predictions
disappear), and validation 80%/95% coverage alongside mean interval width.

### Mode 3: Homoscedastic Bayesian noise causing overnight over-coverage and rush-hour under-coverage

**Observed failure.** Identified on the test interval audit (Section 3.2), Bayesian linear regression
uses one scalar training noise variance ($\sigma^2 = 2{,}349.13$), which accounts for more than 97% of
total predictive variance on every test hour (`max_coef_share = 2.64%`, `python scripts/report_diagnostics.py`).
Mean 80% interval width therefore stays nearly flat between 124.54 and 124.67 rentals all day: test
intervals cover 96.71%–100.00% of overnight hours (00:00–05:00) with 878 negative lower endpoints, yet
cover only 13.25% at 09:00 and 17.76% at 17:00. The mismatch is already present on **validation**:
Bayesian unclipped raw-residual variance (`ddof = 0`, `python scripts/report_diagnostics.py`) is
5,297.01 (2.255× training $\sigma^2$) on validation (5,387.59, or 2.293× training, on test), and
validation 80%/95% coverage is 71.2% / 83.7% (`ai_log.md` Entry 8).

**Proposed change.** Estimate a heteroscedastic observation-noise variance $\sigma^2(h, \text{workingday})$
from training residuals grouped by `(hour, workingday)` (falling back to overall training residual
variance for any small or unseen group), and update the posterior via weighted Bayesian linear
regression ($A = \alpha I + \Phi^\top W \Phi$ with $W = \text{diag}(1/\sigma^2_i)$), so predictive
variance $v_* = \sigma^2(h_*, w_*) + \phi^\top S \phi$ narrows overnight and widens at peak commute
hours.

**Affected code.** `train_evaluate.py` (`estimate_sigma2_base` extended to per-group training residual
variances, recorded in `artifacts/config.json`), `models.py` (`bayesian_posterior`,
`bayesian_predictive`, `BayesianLinearRegression`), and `checks/test_bayesian.py` /
`checks/test_pipeline.py` (checking training-only estimation, symmetric PSD posterior covariance, and
non-negative predictive variance).

**Validation exercise.** Fit on training only and evaluate on the 2,208 validation hours against the
current Bayesian model (validation MAE 50.2302): verify that validation MAE does not degrade, check
whether per-hour validation 80%/95% coverage moves closer to nominal at both overnight (00:00–05:00)
and peak hours (07:00–09:00, 17:00), and track both mean interval width and the count of negative
lower endpoints.

## 4.3 Modelling assumptions

Four core assumptions govern this system, and each limits how the forecasts should be interpreted:

1. **Immediate hourly availability (PDF p. 3).** Input construction assumes that at the start of hour
   $t$ (for example, 08:00), both the rental total and the weather summary of the just-completed hour
   $t - 1\text{h}$ (07:00) are immediately available with zero reporting delay. In live operations,
   docking telemetry or weather-feed latency could make $t - 1\text{h}$ unavailable at issue time,
   forcing either a longer minimum lag or frequent fallback to training medians. In addition, the data
   report system-wide counts only; the dashboard does not model station-level bike availability.
2. **Gaussian count approximation and homoscedasticity (PDF p. 12).** Ridge, Lasso, and Bayesian
   linear regression approximate non-negative integer counts with a continuous linear mean — requiring
   zero-clipping on 160–161 test hours — and Bayesian intervals assume symmetric constant-variance
   Gaussian errors $\mathcal{N}(\mu_*, \sigma^2 + \phi^\top S\phi)$. Keeping negative lower endpoints
   (878 test hours at 80%, 1,097 at 95%) avoids silently distorting the Gaussian interval definition,
   while making visible where constant-variance symmetry breaks down at low overnight counts and high
   commute peaks (Section 3.2).
3. **Poisson variance-equals-mean and fixed-$\mu$ intervals (PDF pp. 10, 14, 17).** The Poisson model
   forces $\text{Var}(Y \mid x) = \mu(x)$ and treats the fitted mean $\mu$ as known without parameter
   uncertainty when computing quantiles and negative log-probability. Actual hourly counts show strong
   overdispersion (Pearson dispersion 37.66 on validation and 42.40 on test,
   `python scripts/report_diagnostics.py`), which is consistent with the 23.46% / 34.77% test coverage;
   a misspecified log-link mean likely contributes as well (*hypothesis*).
4. **Fixed training-only parameters under shifting demand (PDF pp. 5, 20).** All learned parameters —
   imputation medians, scaling means and standard deviations, regression weights, and Bayesian
   $\sigma^2$ — remain frozen from `2011-01-01` – `2012-04-30`, and `yr` is excluded. Lagged counts
   allow point predictions to follow higher 2012 demand without retraining, but fixed training error
   variance ($\sigma^2 = 2{,}349.13$ vs. Bayesian unclipped test residual variance `5,387.59`,
   `ddof = 0`, `python scripts/report_diagnostics.py`) and log-link weights do not rescale
   automatically when demand grows.

## 4.4 Executed correctness checks

A successful dashboard launch alone does not establish time availability, frozen selection, or valid
uncertainty arithmetic. Correctness is verified through **214 automated pytest checks** across 16 test
modules in `checks/` (0 failed, 0 skipped on `main` with `-W error::UserWarning`), a clean-environment
reproduction run, and a manual browser verification (`docs/checks_record.md`).

### Time availability, missing hours, and frozen selection

- **Prediction boundary (`checks/test_leakage_and_missing.py`, `checks/test_runtime_forecast.py`):**
  Altering the target hour's count and weather, or any later hour's rows, produces zero change in raw
  inputs or forecasts across all five models
  (`test_changing_target_hour_and_future_rows_does_not_change_inputs_or_forecast`,
  `test_changing_the_target_hour_or_later_hours_does_not_change_the_runtime_forecast`). Altering an
  eligible earlier hour updates only its matching history column
  (`test_changing_earlier_hour_updates_matching_history_feature`).
- **Exact-timestamp lookup and data audit (`checks/test_data.py`, `checks/test_leakage_and_missing.py`):**
  Tests confirm that `data.load_hourly` removes `instant`, `casual`, and `registered` on load and
  enforces the documented invalid-target and duplicate rules. For the PDF p. 4 gap (`2011-01-02 06:00`),
  `previous_hour_count` is flagged missing rather than taking `04:00`'s count of 3
  (`test_missing_previous_hour_is_flagged_not_shifted`). A recorded zero stays zero with missing flag
  `False`; counts `1..24` give a 24-hour mean of `12.5` while removing one timestamp marks the mean
  missing; `weekday` follows UCI's `Sunday = 0` convention; and the PDF p. 15 worked replay
  (`2012-08-01 08:00`) reproduces every required input value and source timestamp.
- **Training-only fit and frozen reload parity (`checks/test_preprocessor.py`, `checks/test_pipeline.py`,
  `checks/test_model_selection.py`, `checks/test_runtime_forecast.py`):** Tests verify that changing
  test outcomes alters no training median, scaling statistic, fitted weight, or selected default
  (`test_changing_test_outcomes_does_not_change_any_choice`), that `artifacts/config.json` is written
  before test replay (`test_frozen_config_is_on_disk_before_test_replay`), that both reloaded `.joblib`
  objects and readable CSV/JSON companions reproduce `artifacts/predictions.csv`, and that the app's
  runtime forecast matches `artifacts/predictions.csv` within `prediction_tolerance = 1e-6` for every
  test hour and every model
  (`test_runtime_forecast_equals_predictions_csv_for_every_test_hour_and_model`).

### Numerical metrics and uncertainty calculations

- **Point scores, NLL, coverage, and TV (`checks/test_numerical.py`, `checks/test_metrics.py`):**
  Independent hand-checked examples confirm MAE = `2.0` and RMSE = $\sqrt{14/3} \approx 2.160$
  (PDF p. 16; `test_mae_rmse`), inclusive-bound coverage = `2/3` including an outcome equal to an
  endpoint while preserving negative Gaussian bounds (`test_interval_coverage_inclusive_bounds`,
  `test_coverage_keeps_negative_gaussian_bounds_and_both_ends_inclusive`), stable Poisson negative
  log-probability (`test_poisson_nll_equals_the_formula`, finite at large counts), and total variation
  distance `0.20` on the PDF p. 20 example (`test_total_variation_pdf_example`).
- **Poisson and Bayesian uncertainty (`checks/test_numerical.py`, `checks/test_bayesian.py`,
  `checks/test_models.py`):** Poisson intervals are verified against `scipy.stats.poisson.ppf`
  (`checks/test_numerical.py::test_poisson_interval_matches_scipy`). For the Bayesian model,
  `checks/test_numerical.py::test_bayesian_posterior_and_predictive` verifies the PDF p. 12 worked
  example (mean `4`, coefficient variance `2`, noise variance `1`, total variance `3`) and non-negative
  predictive variance; `checks/test_bayesian.py::test_posterior_solves_the_normal_equations` checks
  posterior covariance symmetry; and
  `checks/test_bayesian.py::test_gaussian_interval_z_values_and_negative_bounds_kept` verifies that
  negative Gaussian endpoints are kept without truncation. In code (not asserted by a unit test),
  `models.bayesian_posterior` solves the normal equations via `np.linalg.solve` rather than forming an
  explicit matrix inverse.

### Dashboard, clean-environment reproduction, and manual check

Automated screen tests (`checks/test_app_shell.py`, `test_data_overview.py`, `test_forecast_screen.py`,
`test_compare_models.py`, `test_inspect_screen.py`, `test_make_figures.py`) verify that no outcome is
shown before **Reveal**, changing hour or model clears previous state, missing hours cannot be
selected, non-distributional models show **Unavailable**, and CSV downloads equal the displayed and
saved rows exactly (`float_precision="round_trip"`).

In the clean-environment reproduction run (`docs/checks_record.md` §6.4, 2026-11-26, fresh clone on
Windows / Python 3.13.5), regenerating `artifacts/` from `data/raw/hour.csv` completed in **7.64 s**
and matched every committed prediction, metric, coefficient, audit count, and frozen setting (only
`train_seconds` differed); three Windows setup snags uncovered during the run were fixed directly in
`README.md`. That run used the same computer, so a second check ran the pipeline on another machine
(`docs/checks_record.md`, cross-machine section). The linear models agreed to within 1e-11, but Poisson forecasts
differed by up to 0.0295, because the default `PoissonRegressor` solver stops short of the minimiser at a point
that depends on the floating-point summation order. Refitting the training rows in shuffled orders reproduced the
effect (0.025). With an exact Newton solver it fell to 3e-12, and `artifacts/` was regenerated with that solver;
only Poisson numbers changed, no figure quoted in this report by more than 0.01, and no selection changed.
A manual browser walk-through (`docs/checks_record.md` §6.5, PDF p. 23 §4) then verified
single-hour replay and Reveal (`2012-08-01 08:00`, Ridge `664.38` vs. saved `664.377497`, actual `681`),
model switching to Bayesian (`[602.04, 726.69]` / `[569.05, 759.68]`), largest-error inspection (rank 2,
`2012-09-25 17:00`), exact CSV download parity (168 rows), and clear handling of an unavailable date
(`2012-10-29`, 23 missing hours unselectable).
