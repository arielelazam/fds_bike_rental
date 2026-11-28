<!--
DRAFT of report chapter 3 (task 7.3).
Owners: Doron (3.1–3.6, completing Chapter 3 by agreement with Ariel and Or).
Readability pass on 2026-11-28 (shorter sentences, rounded numbers in running text, tables unchanged), approved in
advance by Doron and Or by phone, for their review in the PR.
Every number comes from artifacts/metrics.csv, artifacts/metrics_coverage.csv,
artifacts/metrics_residuals_by_hour.csv, artifacts/predictions.csv, artifacts/inputs.csv,
artifacts/validation_results.csv, artifacts/lasso_path.csv, artifacts/config.json,
artifacts/data_audit.csv, artifacts/count_distribution.csv, artifacts/models/baseline_table.csv and
artifacts/models/preprocessing.json (secondary summaries over predictions.csv are reproduced by
`python scripts/report_diagnostics.py`).
-->

# 3. Results

## 3.1 Five-model point errors and validation vs. test ranking

The three linear models cut the baseline's test MAE by 58%, Poisson by 25%, and the test ranking repeats the
validation ranking. All five models were frozen after validation selection (`artifacts/config.json`) and replayed
without retraining on the same 3,632 observed test hours (2012-08-01 to 2012-12-31); the 40 missing hours are
excluded, never filled with zero. Point forecasts are not rounded. Ridge, Lasso and Bayesian point forecasts are
clipped at zero, which happens on 160 test hours for Ridge and Bayesian and 161 for Lasso; baseline and Poisson
means are never negative. The app shows both tables under **Compare models → 1 · Model selection on validation,
then the full test period**.

| Model | Selected setting (validation) | Validation MAE (2,208 h) | Test MAE (3,632 h) | Test RMSE (3,632 h) | $\Delta$ Test MAE vs. baseline | RMSE / MAE | Train time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal baseline | `—` | 123.8847 | 115.8183 | 162.5811 | — | 1.404 | 0.016 |
| **Ridge regression (default ★)** | `alpha=0.01` | **50.2284** | **48.9555** | **73.4153** | −66.8628 (−57.73%) | 1.500 | 0.022 |
| Lasso regression | `alpha=0.001` | 50.2313 | 48.9612 | 73.4192 | −66.8571 (−57.73%) | 1.500 | 1.504 |
| Poisson count forecast | `alpha=1e-05` | 83.9609 | 86.6303 | 174.7038 | −29.1880 (−25.20%) | 2.017 | 0.081 |
| Bayesian linear regression | `alpha=0.0001, sigma2=2349.13` | 50.2302 | 48.9569 | 73.4167 | −66.8614 (−57.73%) | 1.500 | 0.016 |

*Table 3.1 — Validation MAE (2012-05-01 – 2012-07-31) next to test MAE, RMSE, change against the baseline, RMSE/MAE
and training time (test 2012-08-01 – 2012-12-31), in fixed model order. Training time (`train_seconds`) is the
wall-clock time to fit the `Preprocessor` and the selected model on training hours (`artifacts/config.json →
training_time_definition`). Sources: `artifacts/validation_results.csv`, `artifacts/metrics.csv`.*

![Default model actual vs. predicted rentals during the first seven test days](figures/actual_vs_predicted_first_test_week.png)

*Figure 3.1 — Recorded hourly counts against Ridge (default) forecasts over the first seven test days
(2012-08-01 – 2012-08-07). Missing hours stay as gaps. Source: `artifacts/predictions.csv`; interactive in
**Compare models → 3 · Actual vs predicted**.*

### Performance relative to the seasonal baseline

Ridge, Lasso and Bayesian cut test MAE from 115.82 to 48.96 (−57.7%) and test RMSE from 162.58 to 73.42 (−54.8%).
The three are nearly identical: test MAE spans 0.0057 and test RMSE 0.0039 rentals/hour. That is expected, since
they share the same 59 inputs and validation chose small penalties for all three. In Figure 3.1, Ridge follows the
two weekday commute peaks and the single midday weekend curve (4–5 August), but still misses sharp peaks by tens to
hundreds of rentals.

Poisson cuts test MAE by 25% against the baseline (86.63), but stays about 38 above the linear models. Its RMSE is
worse than the baseline's (174.70 vs 162.58, +7.5%).

All five models fit in under two seconds. These are single-run wall-clock times on one Windows computer and vary
between runs: in the four runs of 2026-11-28, Lasso took 0.95–1.94 s with unchanged code (0.777 s in the run
committed before), and Poisson 0.08–0.16 s with the Newton solver (0.260 s with the previous lbfgs solver). Only
their order of magnitude is meaningful.

### Why MAE and RMSE differ, especially for Poisson

RMSE squares each error before averaging, so it reacts more to large misses than MAE does. For the baseline
(RMSE/MAE = 1.40) and the linear models (1.50), RMSE is 40–50% above MAE because of occasional large errors at
commute transitions (Section 3.6, Chapter 4).

For Poisson the ratio rises to 2.02: lower MAE than the baseline, but higher RMSE. In `artifacts/predictions.csv`,
Poisson forecasts μ > 1,000 on 207 test hours and misses by more than 500 on 109. Its three largest misses are
all over-forecasts at 18:00:

| Target hour | Poisson μ | Actual | Error |
| --- | ---: | ---: | ---: |
| `2012-09-11 18:00` | 2,531.51 | 877 | −1,654.51 |
| `2012-10-24 18:00` | 2,342.21 | 858 | −1,484.21 |
| `2012-09-20 18:00` | 2,328.53 | 900 | −1,428.53 |

*Hypothesis:* the standardised lagged counts enter linearly inside the log link μ(x) = exp(b + xᵀw). A 2012
rush-hour count above the training range is therefore extrapolated exponentially, which produces extreme forecasts
and large squared errors.

### Validation selection vs. test ranking

Ridge is the default only because it had the lowest validation MAE (50.2284), ahead of Bayesian by 0.0018 and Lasso
by 0.0029. All settings and the default were frozen in `artifacts/config.json` before any test score was computed.

On test the order happens to stay the same: Ridge < Bayesian < Lasso < Poisson < baseline. That is an observation
after the fact, not the reason Ridge was chosen. The 0.0014 test gap between Ridge and Bayesian is negligible, and
Bayesian adds prediction intervals (Section 3.2).

Test MAE is slightly lower than validation MAE for the baseline (115.82 vs 123.88) and the linear models (48.96 vs
50.23), while Poisson gets worse (86.63 vs 83.96). *Hypothesis:* validation covers May–July 2012, the summer peak,
while test runs August–December and includes quieter autumn and winter months. That lowers the error scale for
the baseline and linear models, while August–October peaks still cause large exponential misses for Poisson.

## 3.2 Poisson probability score and interval coverage

Neither model's intervals reach their nominal coverage on test: Bayesian comes close overall (72% at 80%), Poisson
does not (23%). Only Poisson and Bayesian produce predictive distributions; for the baseline, Ridge and Lasso the
interval fields are empty in `artifacts/predictions.csv` and marked **Unavailable** in the app.

### Two interval constructions

The two rest on different assumptions (Sections 2.4–2.5).

- **Poisson.** Y | x ~ Poisson(μ(x)) with the fitted μ held fixed. The intervals are discrete central quantiles
  (`scipy.stats.poisson.ppf` at 0.10/0.90 and 0.025/0.975), with integer endpoints. Because the variance equals μ,
  the width grows only like √μ, and neither overdispersion nor uncertainty in the coefficients enters.
- **Bayesian.** A Gaussian approximation N(μ*, v*) centred on the unclipped mean μ* = φᵀm, with
  v* = σ² + φᵀSφ. Here σ² = 2,349.13 is the noise variance estimated on training residuals (Decision 1) and φᵀSφ
  the input-dependent coefficient variance. The intervals are μ* ± 1.28155√v* (80%) and μ* ± 1.95996√v* (95%).
  Negative lower endpoints are kept, not truncated: on test this happens on 878 of 3,632 hours at 80% and 1,097
  at 95%.

### Poisson discrete probability score

Over the 3,632 test hours Poisson has a mean negative log-probability −log Pr(Y = y | μ) of **25.7144 nats/hour**
(`artifacts/metrics.csv`; **Compare models → 2 · Poisson probability score**), computed with the unrounded μ by
`-scipy.stats.poisson.logpmf(y, mu)`. It is a discrete score, so it is reported for Poisson alone and is not
comparable with a Gaussian density score. A loss this large means the fitted distribution usually gives the
recorded count very little probability, which matches the under-coverage below.

### Observed interval coverage and width

Coverage counts an outcome as covered when L ≤ y ≤ U (inclusive bounds) on the saved endpoints
(`artifacts/metrics_coverage.csv`; **Inspect model behaviour → Interval coverage**). No group is empty: 3,632 hours
overall, 1,175 with `workingday = 0`, 2,457 with `workingday = 1`, and 148–152 per hour of day.

| Model | Nominal level | Group | Hours | Observed coverage (%) | Mean width (rentals) |
| --- | :---: | --- | ---: | ---: | ---: |
| Poisson | 80% | All test hours | 3,632 | **23.46%** | 37.47 |
| Poisson | 80% | `workingday = 0` (weekend/holiday) | 1,175 | 17.96% | 35.63 |
| Poisson | 80% | `workingday = 1` (working day) | 2,457 | 26.09% | 38.34 |
| Poisson | 95% | All test hours | 3,632 | **34.77%** | 57.27 |
| Poisson | 95% | `workingday = 0` (weekend/holiday) | 1,175 | 26.13% | 54.42 |
| Poisson | 95% | `workingday = 1` (working day) | 2,457 | 38.91% | 58.63 |
| Bayesian | 80% | All test hours | 3,632 | **72.30%** | 124.58 |
| Bayesian | 80% | `workingday = 0` (weekend/holiday) | 1,175 | 70.98% | 124.59 |
| Bayesian | 80% | `workingday = 1` (working day) | 2,457 | 72.93% | 124.57 |
| Bayesian | 95% | All test hours | 3,632 | **83.65%** | 190.52 |
| Bayesian | 95% | `workingday = 0` (weekend/holiday) | 1,175 | 83.06% | 190.54 |
| Bayesian | 95% | `workingday = 1` (working day) | 2,457 | 83.92% | 190.51 |

*Table 3.2 — Test coverage (inclusive bounds) and mean interval width, overall and by `workingday`
(2012-08-01 – 2012-12-31). Source: `artifacts/metrics_coverage.csv`; same tables in **Inspect model behaviour →
Interval coverage**.*

![Observed interval coverage by hour of day for Poisson and Bayesian models](figures/coverage_by_hour.png)

*Figure 3.2 — Test coverage at 80% (left) and 95% (right) by target hour (148–152 hours per bar), against the
dashed nominal lines. Source: `artifacts/metrics_coverage.csv`; same data in **Inspect model behaviour →
Interval coverage**.*

### Poisson intervals against the Poisson variance assumption

Poisson under-covers everywhere: 23% at 80% and 35% at 95%, lower on weekends and holidays (18% / 26%) than on
working days (26% / 39%). It under-covers at every hour of the day (Figure 3.2). At 80% coverage is lowest at 06:00
(1.3%), 07:00 (2.0%), 17:00 (7.2%) and 08:00 (8.6%), and highest at 04:00 (60%). A single hour has only about 150
test hours, so these rates are noisier than the totals.

Two observed facts fit this. First, the counts are heavily overdispersed: the Pearson dispersion
(1/n)Σ(y − μ)²/μ is 37.66 on validation and 42.40 on test (`python scripts/report_diagnostics.py`; `ai_log.md`
entry 9), against about 1 for a well-specified Poisson model. Because the Poisson standard deviation is only √μ,
its mean 80% width (37.47) is under a third of the Bayesian width (124.58). Second, large errors in the mean move
the whole interval away from the outcome at rush hours: on 2012-08-01 08:00 Poisson forecasts 1,018.40 with an 80%
interval of [978, 1059], and 681 rentals were recorded. *Hypothesis:* both causes contribute; an overdispersed
count model (such as the negative binomial) with transformed lagged counts would address both, which Chapter 4
proposes as a validation exercise.

### Bayesian intervals against the Gaussian variance assumption

Overall the Bayesian intervals are much closer to nominal: 72.30% at 80% and 83.65% at 95%, similar on weekends
(70.98% / 83.06%) and working days (72.93% / 83.92%). By hour, however, the overall figure averages two opposite
errors of the constant-variance assumption.

The Bayesian width is almost the same at every hour (124.5–124.7 at 80%, 190.5–190.7 at 95%). The variance parts in
`artifacts/predictions.csv` explain why: the fixed noise variance σ² = 2,349.13 is over 97% of v* on every test hour,
while φᵀSφ ranges from 9.10 to 63.62 (median 12.09), as expected with 11,539 training rows. One constant width is
therefore:

- **too wide overnight:** 00:00–05:00 reach 96.7–100% coverage at 80% and 98.7–100% at 95%, with negative lower
  endpoints;
- **too narrow at commute hours:** 80% coverage falls to 13% at 09:00, 18% at 17:00, 27% at 07:00 and 30% at 08:00;
  95% coverage to 28% at 17:00 and 30% at 09:00.

Overall the shortfall is 7.7 percentage points at 80% and 11.4 at 95%. The variance of the unclipped residuals
(`ddof = 0`, `python scripts/report_diagnostics.py`) grows from the training estimate 2,349.13 to 5,297.01 on
validation (2.25×) and 5,387.59 on test (2.29×). *Hypothesis:* together with the repeated rush-hour bias in
Section 3.6, this growth in demand after the training period makes a fixed training σ² understate the spread at
busy hours in late 2012.

## 3.3 Lasso regularisation experiment

Validation selects the smallest penalty tested, α = 0.001: stronger L1 penalties remove inputs and raise the error
monotonically. Lasso was fitted on the 11,539 training hours with the shared 59-column input (Section 2.3) at seven
penalties, α ∈ {0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0}, and scored with zero-clipped forecasts on the 2,208
validation hours. A coefficient counts as non-zero when |w| > 10⁻¹⁰ (`artifacts/config.json →
lasso_zero_tolerance`); the intercept is reported separately. Results are in `artifacts/validation_results.csv`
(`experiment = lasso_path`) and `artifacts/lasso_path.csv`, and in **Inspect model behaviour → Regularisation**.

![Lasso validation MAE and non-zero coefficient count across tested penalties](figures/lasso_penalty.png)

*Figure 3.3 — Validation MAE (left) and non-zero inputs out of 59 (right) for the seven Lasso penalties; the star
marks the selected α = 0.001. Source: `artifacts/validation_results.csv` (`lasso_path` rows); same data in
**Inspect model behaviour → Regularisation**.*

### Selected penalty and error–sparsity trade-off

| Penalty $\alpha$ | Validation MAE (rentals/hour) | $\Delta$ MAE vs. selected | Non-zero predictors (of 59) | Intercept $b$ | Selected |
| ---: | ---: | ---: | ---: | ---: | :---: |
| `0.001` | 50.2313 | +0.0000 | 54 | 148.0176 | ✓ |
| `0.01` | 50.2596 | +0.0283 | 52 | 147.5858 | |
| `0.1` | 50.7278 | +0.4965 | 42 | 147.8447 | |
| `0.5` | 52.9919 | +2.7606 | 21 | 148.4412 | |
| `1.0` | 54.6216 | +4.3903 | 14 | 151.1647 | |
| `5.0` | 55.8923 | +5.6610 | 4 | 154.4400 | |
| `10.0` | 57.3421 | +7.1109 | 3 | 154.4400 | |

*Table 3.3a — Lasso validation MAE (2,208 hours), non-zero inputs (|w| > 10⁻¹⁰, intercept excluded) and intercept
for the seven penalties. Sources: `artifacts/validation_results.csv`, `artifacts/lasso_path.csv`.*

From α = 0.001 to 10, the error rises from 50.23 to 57.34 while the non-zero inputs fall from 54 to 3. (The error
need not rise monotonically with α in general; on this grid it does.) Going to α = 0.1 removes 12 more inputs for
only +0.50 in MAE. At α = 0.001 Lasso is within 0.0029 of Ridge (50.2284), so the L1 penalty does not improve
validation accuracy here. Even the three-input model at α = 10 (57.34) stays far below the baseline (123.88).

### Coefficients that change or become zero

| Encoded feature | Scale | $\alpha = 0.001$ | $\alpha = 0.1$ | $\alpha = 0.5$ | $\alpha = 1.0$ | $\alpha = 5.0$ | $\alpha = 10.0$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `previous_hour_count` | standardised | +87.0369 | +84.8760 | +76.8210 | +68.6043 | +58.4774 | +57.1522 |
| `previous_week_count` | standardised | +38.8888 | +39.4656 | +43.7466 | +48.5175 | +53.6605 | +51.7158 |
| `previous_day_count` | standardised | +17.4073 | +17.8411 | +21.8105 | +25.6529 | +29.9038 | +27.8774 |
| `previous_24_hour_mean` | standardised | −2.3280 | −1.2642 | 0 | 0 | 0 | 0 |
| `previous_hour_temp` | standardised | +11.5698 | +7.0552 | +2.9135 | +2.8156 | 0 | 0 |
| `previous_hour_hum` | standardised | −7.5132 | −7.4473 | −7.2831 | −7.2105 | −3.0647 | 0 |
| `previous_hour_windspeed` | standardised | −3.8845 | −3.5117 | −2.6796 | −2.3890 | 0 | 0 |
| `hour=08` | 0/1 indicator | +88.3255 | +86.5580 | +68.9081 | +46.3014 | 0 | 0 |
| `hour=09` | 0/1 indicator | −57.3573 | −51.4865 | −36.6007 | −21.7338 | 0 | 0 |
| `hour=17` | 0/1 indicator | +75.9299 | +77.7524 | +62.6080 | +39.8563 | 0 | 0 |
| `hour=19` | 0/1 indicator | −54.9022 | −46.6633 | −31.0248 | −17.3072 | 0 | 0 |
| `month=07` | 0/1 indicator | −18.8375 | −13.3618 | −0.8366 | 0 | 0 | 0 |
| `weekday=3` | 0/1 indicator | −1.0924 | −0.2522 | 0 | 0 | 0 | 0 |
| `holiday` | 0/1 indicator | −6.3532 | −0.7196 | 0 | 0 | 0 | 0 |
| `workingday` | 0/1 indicator | +0.7552 | +1.4024 | 0 | 0 | 0 | 0 |
| `previous_hour_count__missing` | 0/1 flag | −87.3937 | −43.4643 | 0 | 0 | 0 | 0 |
| `previous_hour_temp__missing` | 0/1 flag | −0.0212 | −19.4238 | 0 | 0 | 0 | 0 |
| `previous_hour_hum__missing` | 0/1 flag | 0 | 0 | 0 | 0 | 0 | 0 |

*Table 3.3b — Selected Lasso coefficients across six of the seven penalties (all seven, including α = 0.01, are in
`artifacts/lasso_path.csv` and the Regularisation panel); `0` means |w| ≤ 10⁻¹⁰.*

**Zeros at the selected penalty come from collinearity.** At α = 0.001 five inputs are zero: `hour=03`, `weekday=4`,
`month=10`, `previous_hour_hum__missing` and `previous_hour_windspeed__missing`. All five sit in exact linear
dependencies: each one-hot block sums to 1 like the intercept, `workingday + holiday` equals `weekday=1` + … +
`weekday=5`, and the four previous-hour missing flags are identical, because they come from the same t − 1 h row.
The identical flags show why a single coefficient in such a group cannot be interpreted: at α = 0.001 the weight
sits on `previous_hour_count__missing` (−87.39), at α = 0.1 it is split with `previous_hour_temp__missing`
(−43.46 and −19.42), and at α = 0.5 all four are zero.

**What drops out as α grows.** Calendar inputs go first: by α = 0.5 all `weekday=*` indicators, `holiday`,
`workingday`, `previous_24_hour_mean` and 11 of 12 `month=*` indicators are zero. Eight rush-hour indicators
(`hour=06, 07, 08, 09, 16, 17, 19, 20`) survive to α = 1.0, and every `hour=*` indicator is zero at α = 5.0. At
α = 5.0 temperature and wind are zero too, and at α = 10 humidity, which leaves only the three lagged counts.

**What grows.** As α rises from 0.001 to 5.0, `previous_day_count` grows from +17.41 to +29.90 and
`previous_week_count` from +38.89 to +53.66, while `previous_hour_count` shrinks from +87.04 to +58.48.
*Hypothesis:* once the 24 hour indicators are gone, the fit moves weight to the counts from the same hour 24 and
168 hours earlier, which carry part of the daily and weekly cycle.

### Reading signs, scale and zeros

The seven history inputs are standardised with training means and standard deviations (for example 146.26
rentals/hour for `previous_hour_count` and 0.2006 for `previous_hour_hum`; `artifacts/models/preprocessing.json`),
so their coefficients are rentals/hour per training standard deviation. Indicators and flags stay 0/1, so their
coefficients are rentals/hour when active. Because L1 penalises the raw |w|, this mixed scale also affects which
terms shrink first.

Correlated inputs explain signs that look odd on their own. At α = 0.001, `hour=08` and `hour=17` have large
positive weights (+88.33, +75.93), `hour=09` and `hour=19` large negative ones (−57.36, −54.90), and
`previous_24_hour_mean` a small negative one (−2.33). *Hypothesis:* `previous_hour_count` already carries a large
positive weight (+87.04), so hours that jump up from the previous hour (08:00, 17:00) get positive corrections and
hours that drop after a peak (09:00, 19:00) negative ones.

These signs are conditional weights inside this fitted model, not causal effects on rentals. A zero (such as
`month=10` at α = 0.001 or `previous_hour_temp` at α = 5.0) is a property of this penalised fit under collinear
inputs; it does not show that the calendar or weather quantity is unrelated to demand.

## 3.4 History experiment: calendar-only vs. full-input Ridge

Adding the history inputs lowers Ridge's validation MAE from 115.17 to 50.23, by **64.94 rentals/hour** (−56.4%).
Ridge was fitted twice on the same 11,539 training hours and scored on the same 2,208 validation hours with the same
zero clipping. The calendar-only variant uses the 45 calendar columns (one-hot `hour`, `weekday`, `month`, and
`holiday`, `workingday`) through its own training-only `Preprocessor` (`use_history=False`). The full variant uses
all 59 columns: the same 45 plus the seven standardised history inputs and the seven missing flags.

Each variant was tuned over the same five Ridge penalties, so the calendar-only model is not held back by the full
model's penalty. No test outcome was used (`checks/test_pipeline.py`), and the calendar-only fit stays outside the
five-model comparison and the default choice (`checks/test_model_selection.py`). Results are in
`artifacts/validation_results.csv` (`experiment = history`) and `artifacts/config.json` (`history_experiment`),
and in **Inspect model behaviour → History experiment**.

| Input set | Encoded predictors | Selected Ridge $\alpha$ | Validation hours | Validation MAE (rentals/hour) |
| --- | ---: | ---: | ---: | ---: |
| Calendar only | 45 | `0.01` | 2,208 | 115.1690 |
| Full required input set | 59 | `0.01` | 2,208 | 50.2284 |
| **Difference (calendar-only − full)** | — | — | 2,208 | **+64.9406** (−56.39%) |

*Table 3.4a — Selected validation MAE of calendar-only and full-input Ridge. Sources:
`artifacts/validation_results.csv` (`history` rows), `artifacts/config.json` (`history_experiment`); same table in
**Inspect model behaviour → History experiment**.*

| Ridge $\alpha$ | Calendar-only validation MAE | Full-input validation MAE |
| ---: | ---: | ---: |
| `0.01` | **115.1690** (selected) | **50.2284** (selected) |
| `0.1` | 115.1796 | 50.2291 |
| `1.0` | 115.2853 | 50.2363 |
| `10.0` | 116.3259 | 50.3087 |
| `100.0` | 125.5079 | 51.0513 |

*Table 3.4b — Both variants over the five penalties (2,208 validation hours). Source:
`artifacts/validation_results.csv` (`experiment = history`).*

The result does not depend on the penalty: the worst full-input setting (51.05 at α = 100) beats the best
calendar-only setting (115.17) by more than 64. Against the baseline (123.88), the calendar-only Ridge gains only
8.72; the other 64.94 of the 73.66 gap appears only when the history inputs are added.

*Hypothesis:* calendar-only Ridge stays above 115 because demand rose between the training window and May–July
2012 (Section 3.5, TV = 0.2846). With no year input and frozen weights, calendar indicators cannot follow a higher
demand level or day-to-day swings, while lagged counts move with recent demand during replay, without refitting.

### What this comparison does not establish

1. **Which history inputs matter.** The full set adds lagged counts and previous-hour weather together, so the
   experiment does not split the 64.94 between them; that would need separate fits (calendar + weather, calendar +
   counts). Section 3.3 shows the lagged counts are the last inputs Lasso keeps, but that is not an ablation.
2. **A test result.** This is a validation diagnostic; on test only the five full models are scored.
3. **A cause.** Lower validation MAE shows a predictive association in this data, not a causal effect of earlier
   counts or weather on later rentals.

## 3.5 Training vs. validation count distribution (total variation distance)

Demand moved upward from training to validation: half of the validation hours have 243.6 or more rentals, against
22% in training. The comparison uses the recorded counts of the full training period (2011-01-01 – 2012-04-30,
11,539 hours) and the full validation period (2012-05-01 – 2012-07-31, 2,208 hours); test counts are not used.
"Distribution" here means the share of hours in each count bin, not a model's forecast distribution (Section 3.2).

The bin edges were fitted on training counts only and frozen before validation was inspected (Decision 5,
`artifacts/config.json → count_histogram`): 20 equal-width bins [a, b) of 30.45 rentals from 0 to the training 99th
percentile (609), plus an overflow bin [609, ∞), 21 in all. Every count, zero and the maximum included, falls in
exactly one bin. Edges, counts, shares and TV are in `artifacts/count_distribution.csv` and in **Data overview →
3 · Count distribution: training vs validation**.

![Training vs. validation count distribution with shared training-fitted bins](figures/count_distribution.png)

*Figure 3.5 — Share of hours per training-fitted count bin, training (n = 11,539) and validation (n = 2,208);
TV = 0.2846. Source: `artifacts/count_distribution.csv`; same chart and 21-bin table in **Data overview →
3 · Count distribution**.*

### Total variation distance and the bins that shifted most

With training share $p_b$ and validation share $q_b$ in bin $b$, the binned total variation distance is

$$\text{TV} = \frac{1}{2} \sum_{b=0}^{20} |p_b - q_b| = \mathbf{0.2846}$$

on [0, 1], where 0 means identical shares and 1 no overlap. TV depends on the bin edges, so Table 3.5 gives the exact
bins with the largest changes, and the split at 243.6 (all 21 bins are in `artifacts/count_distribution.csv`).

| Bin | Count range (rentals/hour) | Training count ($n=11{,}539$) | Training share $p_b$ | Validation count ($n=2{,}208$) | Validation share $q_b$ | Shift $q_b - p_b$ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `[0, 30.45)` | 2,754 | 23.87% | 345 | 15.63% | −8.24 pp |
| 20 | `[609, inf) overflow` | 117 | 1.01% | 202 | 9.15% | +8.13 pp |
| 2 | `[60.9, 91.35)` | 1,107 | 9.59% | 83 | 3.76% | −5.83 pp |
| 3 | `[91.35, 121.8)` | 974 | 8.44% | 68 | 3.08% | −5.36 pp |
| 4 | `[121.8, 152.25)` | 903 | 7.83% | 94 | 4.26% | −3.57 pp |
| 8 | `[243.6, 274.05)` | 413 | 3.58% | 147 | 6.66% | +3.08 pp |
| 16 | `[487.2, 517.65)` | 89 | 0.77% | 75 | 3.40% | +2.63 pp |
| 1 | `[30.45, 60.9)` | 1,116 | 9.67% | 162 | 7.34% | −2.33 pp |
| — | All bins `< 243.6` (bins 0–7) | 8,980 | 77.82% | 1,107 | 50.14% | −27.69 pp |
| — | All bins `≥ 243.6` (bins 8–20) | 2,559 | 22.18% | 1,101 | 49.86% | +27.69 pp |

*Table 3.5 — The eight bins with the largest share changes, and the split at 243.6 rentals/hour. Source:
`artifacts/count_distribution.csv` (TV = 0.2846).*

Every bin below 213.15 (bins 0–6) loses share, most of all [0, 30.45) (from 23.9% to 15.6%) and the range
[60.9, 152.25) (bins 2–4 together: −14.8 percentage points). Every bin from 213.15 up (bins 7–20) gains. The largest
single rise is the overflow bin [609, ∞): from 1.0% of training hours (117, the top 1% by construction) to 9.2% of
validation hours (202), about nine times as many.

### Relation to validation performance, and the limits of TV

The shift helps read three validation results.

- **Baseline and calendar-only Ridge** (123.88 and 115.17) cannot follow a level that their training calendar cells
  never contained. Calendar-only Ridge has the 12 month indicators, so it can follow seasonal differences seen in
  training (May–July 2011), but it has no year input and no history. *Interpretation:* this is why both lag behind
  in a period where half the hours are at 243.6 or more and 9.2% above the training 99th percentile.
- **The full-input linear models** (50.23 for all three) receive updated lagged counts during replay and follow the
  higher level without refitting.
- **Poisson and the Bayesian noise.** *Hypothesis:* more hours above the training range also mean larger absolute
  fluctuations, which fits the Bayesian validation residual variance at 2.25× the training σ² (Section 3.2), and
  push Poisson's log-link predictor past its training range (validation MAE 83.96).

A high TV alone does not show a cause or a model failure. Training spans 16 months and two winters (January 2011 –
April 2012), validation three summer months, so the seasonal mix and any growth from 2011 to 2012 are mixed inside
the 0.2846. Whether a model suffers under the shift is judged from its errors and residuals (Sections 3.1, 3.2 and
3.6), not from TV.

## 3.6 Largest errors and hourly residuals

The default model's largest errors and its hourly bias both sit at the commute hours, and the bias reverses right
after each peak. The diagnostics use the validation-selected default, Ridge (α = 0.01), over the 3,632 test hours.
Errors come from `artifacts/predictions.csv` (**Inspect model behaviour → Largest errors**) and the hourly means from
`artifacts/metrics_residuals_by_hour.csv` (**Inspect model behaviour → Residuals by hour**).

### Ten largest absolute test errors

| Rank | Target hour | Actual count | Point forecast | Signed residual (actual − forecast) | Absolute error |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `2012-10-02 08:00` | 134 | 547.80 | −413.80 | 413.80 |
| 2 | `2012-09-25 17:00` | 967 | 576.19 | +390.81 | 390.81 |
| 3 | `2012-09-08 16:00` | 114 | 495.70 | −381.70 | 381.70 |
| 4 | `2012-09-06 09:00` | 123 | 473.81 | −350.81 | 350.81 |
| 5 | `2012-10-09 08:00` | 713 | 365.78 | +347.22 | 347.22 |
| 6 | `2012-11-30 08:00` | 729 | 389.07 | +339.93 | 339.93 |
| 7 | `2012-09-10 08:00` | 730 | 398.31 | +331.69 | 331.69 |
| 8 | `2012-10-07 17:00` | 157 | 485.21 | −328.21 | 328.21 |
| 9 | `2012-10-19 17:00` | 425 | 738.33 | −313.33 | 313.33 |
| 10 | `2012-08-20 19:00` | 299 | 603.56 | −304.56 | 304.56 |

*Table 3.6 — The default model's ten largest absolute test errors (Ridge, α = 0.01), by descending absolute error,
ties by earlier timestamp. Source: `artifacts/predictions.csv`; with each hour's inputs in **Inspect model
behaviour → Largest errors**.*

All ten exceed 304 rentals, more than six times Ridge's test MAE (48.96), and all fall at 08:00–09:00 or
16:00–19:00. Eight are on working days; the two others (2012-09-08 16:00, a Saturday, and 2012-10-07 17:00, a
Sunday; `artifacts/inputs.csv`) are both over-forecasts. None is overnight or at midday. Six are over-forecasts and
four under-forecasts, and both directions occur at the same clock hour: at 08:00 three under-forecasts of 332–347
and one over-forecast of 414; at 17:00 one under-forecast of 391 and two over-forecasts of 328 and 313. Chapter 4
examines three of these cases with their full inputs.

### Mean signed residuals by hour of day

Figure 3.6 shows the mean signed test residual for each hour h, $\bar{r}_h = \frac{1}{n_h}\sum_{\text{hour}(t_i)=h}(y_i - \hat{y}_i)$,
with 148–152 test hours per hour (none empty). A positive value means average under-forecasting.

![Mean signed test residual by hour of day for the default Ridge model](figures/residuals_by_hour.png)

*Figure 3.6 — Mean signed test residual (actual − forecast) by target hour for Ridge (α = 0.01, test
2012-08-01 – 2012-12-31, 148–152 hours per hour). Source: `artifacts/metrics_residuals_by_hour.csv`; same chart
and table in **Inspect model behaviour → Residuals by hour**.*

The overall mean residual is small (+2.90), but the hourly means follow a daily wave tied to the commute:

- **Near zero:** overnight (00:00–04:00) and early afternoon (13:00–14:00), within ±5.2.
- **Under-forecast while demand ramps up:** 07:00 (+50.08), 08:00 (+45.86), 17:00 (+36.34), 16:00 (+22.16) and
  06:00 (+20.78), with a smaller midday rise at 11:00 (+16.09) and 12:00 (+19.60).
- **Over-forecast right after each peak:** 09:00 (−45.39), 19:00 (−34.31), 20:00 (−21.89) and 18:00 (−19.22).

A signed mean lets opposite misses cancel, and the hourly MAE (`python scripts/report_diagnostics.py`) shows how
much: at 17:00 the mean is +36.34 but the MAE 141.23; at 09:00 −45.39 against 122.33; at 07:00 and 08:00 +50.08 and
+45.86 against 109.99 and 109.49; at 18:00 −19.22 against 60.80.

*Hypothesis:* Ridge adds `hour` and `workingday` without an `hour × workingday` interaction (Section 2.3), so each
hour coefficient averages two different daily shapes. In `artifacts/models/baseline_table.csv` the working-day
training means peak at 392.00 (08:00) and 428.13 (17:00), while non-working days have only 83.05 at 08:00 and
268.74 at 17:00 and peak at 305.19 at 13:00. That compromise would under-forecast sharp working-day ramps (07:00,
08:00, 17:00), over-forecast the drops right after them (09:00, 18:00–19:00), and over-forecast weekend afternoons,
as in the two weekend cases above. This pattern was found on test residuals; Chapter 4 proposes `hour × workingday`
interactions and the validation exercise that would test them, without changing the submitted model.
