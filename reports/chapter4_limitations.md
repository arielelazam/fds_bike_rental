<!--
DRAFT of report chapter 4 (task 7.4).
Owner: Doron (taking Chapter 4 by agreement with Or).
Every number in 4.1 comes from artifacts/predictions.csv, artifacts/inputs.csv,
artifacts/models/coefficients.csv, artifacts/metrics_residuals_by_hour.csv and data/raw/hour.csv.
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
with zero missing inputs. Its 24-hour and 168-hour count lags look like a normal weekday morning peak
(`previous_day_count = 784` on 1 October 08:00; `previous_week_count = 805` on 25 September 08:00),
while `previous_hour_count = 260` at 07:00 is low for a weekday morning (`previous_24_hour_mean = 273.04`).
In `data/raw/hour.csv`, `weathersit = 3` (the dataset's light-rain/snow/thunderstorm category) is
recorded continuously from 06:00 through 11:00 — including at 07:00 (`t − 1h`, already observable at
issue time) — alongside low counts throughout the morning (`179` at 06:00, `260` at 07:00, `134` at
08:00, `86` at 09:00; `ai_log.md` Entry 10). The model does not receive `weathersit`; its previous-hour
weather inputs are `temp = 0.58`, `hum = 0.83`, and `windspeed = 0.1045`. High humidity alone does not
separate this morning from normal mornings: 20.2% of training hours have `hum ≥ 0.83`, and the very
next morning (`2012-10-03 08:00`) also recorded `hum = 0.88` with `weathersit = 2` and 809 rentals.
In terms of the hourly residual pattern (Section 3.6), this over-prediction of −413.80 runs opposite
to Ridge's average +45.86 under-prediction at 08:00.

**Hypothesis on what the model missed.** Because `previous_day_count` (+17.40 per std),
`previous_week_count` (+38.89 per std), and `hour=08` (+83.84) all pointed to a routine Tuesday rush
hour and the continuous weather inputs gave no clear adverse signal, Ridge followed the usual morning
ramp while the condition recorded in `weathersit = 3` coincided with a sharp drop in commuting. This
does not prove precipitation caused the drop; adding `previous_hour_weathersit` would need to be tested
on validation before making any claim.

### Case 2: `2012-09-25 17:00` — under-prediction of +390.81 (actual 967, forecast 576.19)

**Observed evidence.** Rank 2 overall is a Tuesday working day at 17:00 with zero missing inputs.
Recorded demand nearly doubled from 16:00 (`previous_hour_count = 495`) to 17:00 (`actual = 967`),
matching the previous day's 17:00 peak (`previous_day_count = 898` on 24 September, `weathersit = 1`).
At `t − 1h` (16:00), conditions were mild and dry (`temp = 0.66`, `hum = 0.39`, `windspeed = 0.2985`,
`weathersit = 1`). In contrast, the 168-hour lag (`2012-09-18 17:00`) was only `previous_week_count = 338`;
in `data/raw/hour.csv`, that earlier Tuesday 17:00 row had `weathersit = 3` and `hum = 0.88`. This
+390.81 under-prediction aligns directly with Ridge's positive mean residual at 17:00 (+36.34; hourly
MAE 141.23, Section 3.6).

**Hypothesis on what the model missed.** Two factors likely combined here. First, Ridge places a
larger positive weight on `previous_week_count` (+38.89 per std) than on `previous_day_count` (+17.40),
with no way to down-weight a week-old observation that occurred under `weathersit = 3`, so the 338
count from 18 September dragged the 25 September forecast down. Second, Ridge uses an additive
`hour=17` weight (+71.40) without an `hour × workingday` interaction, which averages working-day
evening commutes with much flatter weekend 17:00 curves and therefore under-predicts steep working-day
jumps from 16:00 to 17:00.

### Case 3: `2012-10-09 08:00` — under-prediction of +347.22 (actual 713, forecast 365.78)

**Observed evidence.** Rank 5 overall is a Tuesday working day at 08:00 with zero missing inputs —
exactly one week after Case 1. At 07:00 (`t − 1h`), `hour.csv` shows `weathersit = 1`, `cnt = 362`
(102 rentals higher than at 07:00 on 2 October), `temp = 0.38`, `hum = 0.83`, and `windspeed = 0.2537`;
at 08:00, demand reached 713 (`weathersit = 2`). Both longer lags, however, were unusually low for a
working-day 08:00, and `hour.csv` explains both from recorded fields alone: `previous_day_count = 397`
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

Across Chapter 3 and Section 4.1, three recurring failure modes stand out in the saved results. Each
proposal below is designed for a future validation experiment only; per the chronological protocol,
the submitted models, preprocessing, and `artifacts/config.json` remain frozen when reporting
final-test scores.

### Mode 1: Commute-hour residual bias and lag-calendar mismatch in linear models

**Observed failure.** Ridge's test residuals repeat at every commute transition: average
under-prediction at 07:00 (+50.08), 08:00 (+45.86), and 17:00 (+36.34), followed by average
over-prediction at 09:00 (−45.39), 18:00 (−19.22), and 19:00 (−34.31) (Section 3.6). Cases 2 and 3
further show that fixed additive weights neither separate working-day from weekend hour shapes nor
distinguish a `t − 24h` or `t − 168h` count taken from a holiday/weekend from one taken from a
working day, while Case 1 shows that `weathersit` at `t − 1h` is unavailable to the model even though
it is recorded before issue time.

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

**Validation test.** Fit the updated `Preprocessor` and tune Ridge over its penalty grid on the 11,539
training hours only, adding (a), (b), and (c) one at a time. Evaluate each variant on the 2,208
validation hours against the current frozen Ridge validation MAE (50.2284) and compare validation
per-hour signed residuals at 07:00–09:00 and 16:00–19:00. Keep a feature only if it lowers validation
MAE and reduces peak-hour residual bias without violating any time-availability check.

### Mode 2: Poisson mean blow-up and severe under-coverage from overdispersion

**Observed failure.** Poisson regression finishes worse than the seasonal baseline in test RMSE
(174.7027 vs. 162.5811), producing 207 test forecasts above $\mu = 1{,}000$ (up to 2,531.50;
Section 3.1). Its test discrete negative log-probability is 25.7143 nats/hour, and its 80%/95%
intervals cover only 23.46% / 34.77% of test hours because actual counts are heavily overdispersed
relative to $\text{Var} = \mu$ (Pearson dispersion 37.66 on validation and 42.40 on test; Section 3.2).

**Proposed change.** Test two changes separately and together: (a) replace raw linear count lags in the
log-link design matrix with $\log(1 + \text{count})$ before training-only standardisation, so
increases in recent counts scale $\mu$ proportionally rather than exponentially; and (b) replace the
$\text{Poisson}(\mu)$ interval law with an overdispersed count model (Negative Binomial,
$\text{Var} = \mu + \mu^2 / \kappa$), estimating dispersion $\kappa$ from training data only.

**Affected code.** `features.py` (`Preprocessor` option for log-transformed count lags), `models.py`
(`PoissonModel` and `poisson_interval`, or a Negative Binomial model class with matching quantile
helper), `metrics.py` (Negative Binomial negative log-PMF), `train_evaluate.py` (`candidate_grid`,
`run_pipeline`), and `checks/test_models.py` / `checks/test_numerical.py`.

**Validation test.** Fit on the 11,539 training hours and compare on the 2,208 validation hours against
current Poisson (validation MAE 83.9607) across four validation metrics together: validation MAE,
validation discrete NLL, maximum validation $\mu$ (checking that extreme over-predictions disappear),
and validation 80%/95% coverage alongside mean interval width.

### Mode 3: Homoscedastic Bayesian noise causing overnight over-coverage and rush-hour under-coverage

**Observed failure.** Bayesian linear regression assumes one scalar noise variance
($\sigma^2 = 2{,}349.13$, estimated on training residuals), which accounts for over 97% of total
predictive variance on every test hour. Mean 80% interval width therefore stays nearly flat between
124.54 and 124.67 rentals all day: intervals cover 96.71%–100.00% of overnight hours (00:00–05:00)
with 878 negative lower endpoints, yet cover only 13.25% at 09:00 and 17.76% at 17:00, while raw
residual variance grows to 2.255× training on validation and 2.293× on test (Section 3.2).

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

**Validation test.** Fit on training only and evaluate on the 2,208 validation hours against the
current Bayesian model (validation MAE 50.2302): verify that validation MAE does not degrade, check
whether per-hour validation 80%/95% coverage moves closer to nominal at both overnight (00:00–05:00)
and peak hours (07:00–09:00, 17:00), and track both mean interval width and the count of negative
lower endpoints.

## 4.3 Modelling assumptions

*[In progress.]*

## 4.4 Executed correctness checks

*[In progress.]*
