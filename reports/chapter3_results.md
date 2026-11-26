<!--
DRAFT of report chapter 3 (task 7.3).
Owners: Doron (3.1–3.6, completing Chapter 3 by agreement with Ariel and Or).
Every number in 3.1–3.4 comes from artifacts/metrics.csv, artifacts/metrics_coverage.csv,
artifacts/predictions.csv, artifacts/validation_results.csv, artifacts/lasso_path.csv,
artifacts/config.json, artifacts/data_audit.csv, artifacts/count_distribution.csv and
artifacts/models/preprocessing.json.
-->

# 3. Results

## 3.1 Five-model point errors and validation vs. test ranking

All five selected models were frozen after validation selection (`artifacts/config.json`) and replayed
without retraining on the exact same **3,632 observed test hours** (`2012-08-01 00:00` –
`2012-12-31 23:00`; 40 missing calendar hours excluded and never imputed as zero). As required by the
scoring convention (Sections 2.4–2.5), point forecasts are unrounded; Ridge, Lasso, and Bayesian point
predictions are clipped at zero ($\hat{y} = \max(0, \text{raw mean})$, which activated on 160 test
hours for Ridge and Bayesian and 161 for Lasso), while Seasonal baseline and Poisson means are already
non-negative. Full-test scores are stored in `artifacts/metrics.csv`, per-hour forecasts in
`artifacts/predictions.csv`, and validation selection scores in `artifacts/validation_results.csv`; the
dashboard displays both tables side by side under **Compare models → 1 · Model selection on validation,
then the full test period**.

| Model | Selected setting (validation) | Validation MAE (2,208 h) | Test MAE (3,632 h) | Test RMSE (3,632 h) | $\Delta$ Test MAE vs. baseline | RMSE / MAE | Train time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal baseline | `—` | 123.8847 | 115.8183 | 162.5811 | — | 1.404 | 0.014 |
| **Ridge regression (default ★)** | `alpha=0.01` | **50.2284** | **48.9555** | **73.4153** | −66.8628 (−57.73%) | 1.500 | 0.018 |
| Lasso regression | `alpha=0.001` | 50.2313 | 48.9612 | 73.4192 | −66.8571 (−57.73%) | 1.500 | 0.777 |
| Poisson count forecast | `alpha=1e-05` | 83.9607 | 86.6299 | 174.7027 | −29.1884 (−25.20%) | 2.017 | 0.260 |
| Bayesian linear regression | `alpha=0.0001, sigma2=2349.13` | 50.2302 | 48.9569 | 73.4167 | −66.8614 (−57.73%) | 1.500 | 0.018 |

*Table 3.1 — Validation MAE (2012-05-01 – 2012-07-31) alongside full-test MAE, RMSE, improvement over
the seasonal baseline, RMSE/MAE ratio, and training time (2012-08-01 – 2012-12-31), shown in fixed
model order. Training time (`train_seconds` in `artifacts/metrics.csv`) measures wall-clock seconds to
fit the `Preprocessor` on training hours plus the selected model configuration, excluding data loading,
feature construction, candidate search, and prediction (`artifacts/config.json → training_time_definition`).
Sources: `artifacts/validation_results.csv` and `artifacts/metrics.csv`.*

![Default model actual vs. predicted rentals during the first seven test days](figures/actual_vs_predicted_first_test_week.png)

*Figure 3.1 — Recorded hourly counts versus Ridge (default) point forecasts over the first seven days
of the test period (`2012-08-01` – `2012-08-07`). Missing hours are left as gaps, never zero. Source:
`artifacts/predictions.csv`; same view with interactive model/date selectors in **Compare models →
3 · Actual vs predicted**.*

### Performance relative to the seasonal baseline

Every regression method reduces test MAE relative to the `(hour, workingday)` seasonal baseline
(115.8183 rentals/hour), but the methods split cleanly into two tiers:

- **The three linear models (Ridge, Bayesian, Lasso)** cut test MAE by **57.73%** (about 66.86
  rentals/hour, down to 48.96) and cut test RMSE by **54.84%** (about 89.16 rentals/hour, down from
  162.58 to 73.42). Across all 3,632 test hours their point scores are virtually indistinguishable:
  test MAE spans only 0.0057 rentals/hour (48.9555 to 48.9612) and test RMSE spans 0.0039
  rentals/hour (73.4153 to 73.4192). This near-tie is consistent with all three methods sharing the
  exact same 59 encoded predictors and selecting very small regularisation penalties on validation.
  Figure 3.1 shows that Ridge closely tracks both weekday twin-peak commutes and the single midday
  weekend dome (4–5 August 2012), while still under- or over-shooting sharp peaks.
- **Poisson regression** improves test MAE over the baseline by 29.1884 rentals/hour (−25.20%, to
  86.6299), yet trails the three linear models by 37.67 rentals/hour in MAE and performs **worse**
  than the seasonal baseline in test RMSE (174.7027 vs. 162.5811, an increase of +12.1216 rentals/hour
  or +7.46%).

All five models train in under one second under the documented timing definition: Baseline (0.014 s),
Ridge (0.018 s), and Bayesian (0.018 s) are fastest, followed by Poisson (0.260 s) and Lasso
(0.777 s, coordinate descent).

### Why MAE and RMSE diverge — especially for Poisson

MAE weights every error linearly, whereas RMSE squares errors before averaging and is therefore
dominated by large misses. For the seasonal baseline (`RMSE / MAE = 1.404`) and the three linear
models (`RMSE / MAE = 1.500`), RMSE sits roughly 40%–50% above MAE because occasional large errors
occur during sharp demand transitions (analysed in Section 3.6 and Chapter 4).

For Poisson regression, however, **`RMSE / MAE` jumps to 2.017**, reversing its standing against the
baseline (better on MAE, worse on RMSE). Inspection of `artifacts/predictions.csv` shows the cause in
the error tail: on the test period, Poisson emits **207** hourly forecasts with $\mu > 1{,}000$ and
**109** hours with $|\text{actual} - \mu| > 500$. Its three largest test misses are extreme
over-predictions at 18:00 rush hour: `2012-09-11 18:00` ($\mu = 2{,}531.50$ vs. actual `877`, error
$-1{,}654.50$), `2012-10-24 18:00` ($\mu = 2{,}342.19$ vs. actual `858`, error $-1{,}484.19$), and
`2012-09-20 18:00` ($\mu = 2{,}328.53$ vs. actual `900`, error $-1{,}428.53$).

*Hypothesis:* Under the log link $\mu(x) = \exp(b + x^\top w)$, the standardised lagged counts enter
linearly inside the exponent. When late-2012 rush-hour counts exceed the typical 2011–early-2012
training range, the exponential link extrapolates multiplicatively rather than linearly, inflating
peak predictions well beyond observed system capacity and inflating squared errors disproportionately.

### Validation selection vs. test ranking

The dashboard's default model is **Ridge regression (`alpha=0.01`)** solely because it achieved the
lowest validation MAE (50.2284 across 2,208 validation hours), edging out Bayesian linear regression
(50.2302, difference 0.0018) and Lasso (50.2313, difference 0.0029). That choice and all five models'
hyperparameters were frozen in `artifacts/config.json` before any test score was computed.

On the subsequent test period, the full five-model ranking is unchanged:
Ridge (48.9555) < Bayesian (48.9569) < Lasso (48.9612) < Poisson (86.6299) < Baseline (115.8183).
That agreement is an observed post-hoc outcome, not the basis for choosing Ridge: test scores are
never used to select or re-order the default model, and the 0.0014 MAE gap between Ridge and
Bayesian on test is negligible in operational terms (in practice, choosing Bayesian over Ridge trades
essentially zero point-error cost for explicit predictive intervals; see Section 3.2).

Finally, test MAE is slightly lower than validation MAE for Baseline (115.82 vs. 123.88), Ridge
(48.96 vs. 50.23), Bayesian (48.96 vs. 50.23), and Lasso (48.96 vs. 50.23), whereas Poisson worsens
from 83.96 to 86.63. *Hypothesis:* Validation covers May–July 2012 (sustained summer peak demand),
whereas test runs from August through December 2012 and includes lower-volume autumn and winter
months, reducing average absolute error scales for the baseline and linear models while August–October
rush hours still trigger extreme exponential forecasts in Poisson.

## 3.2 Poisson probability score and interval coverage

Point error alone cannot determine whether a model's predictive distribution reflects actual outcome
uncertainty. Among the five models, only **Poisson regression** and **Bayesian linear regression**
supply predictive distributions and central 80%/95% prediction intervals; Seasonal baseline, Ridge, and
Lasso provide no predictive distribution and are explicitly labelled **Unavailable** in both the
dashboard and `artifacts/predictions.csv`.

### Two distinct interval constructions

The two uncertainty models are **not** interchangeable and rest on fundamentally different variance
assumptions (Sections 2.4–2.5):

- **Poisson count forecast:** treats the target count as $Y \mid x \sim \text{Poisson}(\mu(x))$ with
  the fitted mean $\mu(x)$ held fixed. Intervals use discrete central quantiles
  (`scipy.stats.poisson.ppf` at 0.10/0.90 for 80% and 0.025/0.975 for 95%), yielding integer endpoints.
  Because a Poisson law forces $\text{Var}(Y \mid x) = \mu(x)$, its interval width grows only as
  $\sqrt{\mu}$ and ignores both overdispersion and uncertainty in estimating the regression weights.
- **Bayesian linear regression:** uses a continuous Gaussian approximation
  $Y \mid \phi, y \sim \mathcal{N}(\mu_*, v_*)$ around the **unclipped** raw mean $\mu_* = \phi^\top m$,
  with total predictive variance $v_* = \sigma^2 + \phi^\top S \phi$. Here $\sigma^2 = 2{,}349.1329$ is
  the homoscedastic observation-noise variance estimated on training residuals only (Decision 1), and
  $\phi^\top S \phi$ is the input-dependent coefficient-uncertainty variance. Intervals are
  $\mu_* \pm 1.28155\sqrt{v_*}$ (80%) and $\mu_* \pm 1.95996\sqrt{v_*}$ (95%). Negative lower endpoints
  are retained unchanged in `artifacts/predictions.csv`, the app, and the coverage audit — occurring on
  **878** of 3,632 test hours at 80% and **1,097** at 95% — rather than silently truncated.

### Poisson discrete probability score

Across all **3,632** observed test hours (`artifacts/metrics.csv`; **Compare models → 2 · Poisson
probability score**), the Poisson model records a mean negative log-probability
$-\log \Pr(Y = y \mid \mu)$ of **25.7143 nats/hour** (natural logarithm, computed with unrounded $\mu$
via `-scipy.stats.poisson.logpmf(y, mu)`). Because this is a **discrete count-probability score** and
not a continuous Gaussian log-density score, it is reported for the Poisson model alone and is not
directly comparable to Gaussian density scores. A mean loss of 25.71 nats/hour indicates that the
fitted $\text{Poisson}(\mu)$ distribution routinely assigns very small probability mass to the recorded
hourly count, matching the severe under-coverage documented next.

### Observed interval coverage and width (overall and by `workingday`)

Coverage is evaluated on the saved endpoints in `artifacts/predictions.csv` using inclusive bounds
$\mathbb{1}\{L_i \le y_i \le U_i\}$ and stored in `artifacts/metrics_coverage.csv` (**Inspect model
behaviour → Interval coverage**). No test group is empty ($n = 3{,}632$ overall; $n = 1{,}175$ for
`workingday = 0`; $n = 2{,}457$ for `workingday = 1`; $n = 148\text{–}152$ per hour of day).

| Model | Nominal level | Group | Hours ($n$) | Observed coverage (%) | Mean width (rentals) |
| --- | :---: | --- | ---: | ---: | ---: |
| Poisson | 80% | All test hours | 3,632 | **23.46%** | 37.47 |
| Poisson | 80% | `workingday = 0` (weekend/holiday) | 1,175 | 17.96% | 35.63 |
| Poisson | 80% | `workingday = 1` (working day) | 2,457 | 26.09% | 38.35 |
| Poisson | 95% | All test hours | 3,632 | **34.77%** | 57.27 |
| Poisson | 95% | `workingday = 0` (weekend/holiday) | 1,175 | 26.13% | 54.42 |
| Poisson | 95% | `workingday = 1` (working day) | 2,457 | 38.91% | 58.63 |
| Bayesian | 80% | All test hours | 3,632 | **72.30%** | 124.58 |
| Bayesian | 80% | `workingday = 0` (weekend/holiday) | 1,175 | 70.98% | 124.59 |
| Bayesian | 80% | `workingday = 1` (working day) | 2,457 | 72.93% | 124.57 |
| Bayesian | 95% | All test hours | 3,632 | **83.65%** | 190.52 |
| Bayesian | 95% | `workingday = 0` (weekend/holiday) | 1,175 | 83.06% | 190.54 |
| Bayesian | 95% | `workingday = 1` (working day) | 2,457 | 83.92% | 190.51 |

*Table 3.2 — Test-period observed interval coverage (inclusive bounds) and mean interval width overall
and by `workingday` (`2012-08-01` – `2012-12-31`). Source: `artifacts/metrics_coverage.csv`; same
tables in **Inspect model behaviour → Interval coverage**.*

![Observed interval coverage by hour of day for Poisson and Bayesian models](figures/coverage_by_hour.png)

*Figure 3.2 — Observed 80% (left) and 95% (right) test-period interval coverage by target hour of day
($n = 148\text{–}152$ hours per bar) against the dashed nominal reference lines. Source:
`artifacts/metrics_coverage.csv`; same data in **Inspect model behaviour → Interval coverage**.*

### Interpreting Poisson intervals: severe under-coverage and narrow widths

Poisson intervals are far too narrow and fail to meet nominal coverage in every subset of the test
period: overall coverage is **23.46%** instead of 80% (mean width **37.47** rentals) and **34.77%**
instead of 95% (mean width **57.27** rentals). Coverage is even lower on weekends and holidays
(`workingday = 0`: 17.96% at 80%, 26.13% at 95%) than on working days (`workingday = 1`: 26.09% and
38.91%), even though mean widths differ by only 2.7–4.2 rentals.

By hour of day (Figure 3.2; note each hourly bar rests on $n = 148\text{–}152$ hours, so single-hour
rates are less precise than the 3,632-hour aggregate), Poisson under-covers at **all 24 hours**:
80% coverage drops to **1.32%** at 06:00 (mean width 21.87), **1.99%** at 07:00 (width 39.04),
**7.24%** at 17:00 (width 70.92), and **8.61%** at 08:00 (width 58.66), peaking at only **60.00%**
at 04:00 (width 6.07). At 95%, coverage is still only 1.99% at 07:00, 5.30% at 06:00, and 13.16% at
17:00, reaching 82.00% only at 04:00 (width 9.19).

Two observed mechanisms explain why Poisson intervals are inadequate here:

1. **Strong overdispersion relative to $\text{Var} = \mu$:** Evaluating the saved forecasts in
   `artifacts/predictions.csv` (reproducible via the Pearson dispersion statistic
   $\frac{1}{n}\sum (y_i - \mu_i)^2 / \mu_i$, documented in `ai_log.md` Entry 9) gives **37.66** on
   validation and **42.40** on test, versus approximately 1 for a well-specified Poisson law. Real
   hourly bike counts vary far more widely than $\sqrt{\mu}$ permits, so fixed-$\mu$ Poisson intervals
   are several times too narrow (mean 80% width 37.47 vs. Bayesian 124.58).
2. **Large mean errors at peak hours:** Because the log-link mean $\mu$ frequently overshoots rush-hour
   counts by hundreds of rentals (Section 3.1; for instance, on `2012-08-01 08:00` the Poisson forecast
   is $\mu = 1{,}018.40$ with 80% interval `[978, 1059]` against actual `681`), narrow intervals centred
   at a biased mean miss almost every rush-hour outcome. *Hypothesis:* replacing the Poisson variance
   law with an overdispersed count model (e.g., negative binomial) and transforming lagged counts before
   the log link would address both sources of failure (proposed for validation testing in Chapter 4).

### Interpreting Bayesian intervals: moderate overall under-coverage masking strong hourly heteroscedasticity

Bayesian intervals come much closer to nominal overall — **72.30%** vs. 80% (mean width **124.58**
rentals) and **83.65%** vs. 95% (mean width **190.52** rentals) — with virtually identical results on
weekends/holidays (70.98% / 83.06%) and working days (72.93% / 83.92%). Reading coverage together with
width across hours (Figure 3.2), however, exposes two structural limitations of the homoscedastic
Gaussian model:

1. **Nearly constant interval width across all 24 hours:** In `artifacts/metrics_coverage.csv`, Bayesian
   mean width varies by less than 0.2 rentals across the entire day — **124.54 to 124.67** at 80% and
   **190.46 to 190.66** at 95%. Inspecting the variance decomposition in `artifacts/predictions.csv`
   shows why: the fixed observation-noise variance $\sigma^2 = 2{,}349.13$ accounts for more than 97%
   of $v_*$ on every test hour, while coefficient uncertainty $\phi^\top S \phi$ ranges from only
   **9.10** (median **12.09**) to **63.62** (at most **2.64%** of $v_*$, as expected with 11,539
   training observations). Because the model assumes one constant noise variance for quiet nights and
   busy rush hours alike, its intervals are **overly wide overnight** — reaching **96.71%–100.00%**
   coverage at 80% (and **98.68%–100.00%** at 95%) during 00:00–05:00 while extending into negative
   counts — yet **far too narrow at peak commute hours**, falling to **13.25%** at 09:00, **17.76%** at
   17:00, **27.15%** at 07:00, and **30.46%** at 08:00 at the 80% level (and **28.29%** at 17:00,
   **29.80%** at 09:00 at the 95% level).
2. **Higher post-training residual variance and peak-hour bias:** Even overall, Bayesian intervals
   under-cover by 7.70 percentage points at 80% and 11.35 percentage points at 95%. Evaluating
   `var(actual - raw_mean)` on `artifacts/predictions.csv` shows that raw residual variance grew from
   the training estimate $\sigma^2 = 2{,}349.13$ to **5,297.01** on validation (**2.255×** training)
   and **5,387.59** on test (**2.293×** training). *Hypothesis:* combined with the systematic
   peak-hour residual bias documented in Section 3.6 (under-prediction at 07:00, 08:00, and 17:00;
   over-prediction at 09:00), this demand-scale growth after training causes a training-estimated
   constant $\sigma^2$ to understate late-2012 error spread during high-volume hours.

## 3.3 Lasso regularisation experiment

To measure the trade-off between validation accuracy and sparsity, Lasso regression was fitted on all
11,539 observed training hours (`2011-01-01 00:00` – `2012-04-30 23:00`) using the shared full-input
transformation (59 encoded predictor columns; Section 2.3) across seven positive penalties spanning four
orders of magnitude: $\alpha \in \{0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0\}$. Each fitted model was
scored with zero-clipped point predictions $\max(0, b + x^\top w)$ on the same 2,208 observed validation
hours (`2012-05-01 00:00` – `2012-07-31 23:00`). Following the frozen rule in `artifacts/config.json`
(`lasso_zero_tolerance = 1e-10`), a predictor coefficient is counted as non-zero when $|w_j| > 10^{-10}$;
the intercept $b$ is excluded from the count and reported separately. All results are saved in
`artifacts/validation_results.csv` (`experiment = lasso_path`) and `artifacts/lasso_path.csv`, and are
displayed in the dashboard under **Inspect model behaviour → Regularisation**.

![Lasso validation MAE and non-zero coefficient count across tested penalties](figures/lasso_penalty.png)

*Figure 3.3 — Validation MAE (left) and number of non-zero predictor coefficients out of 59 (right)
across the seven tested Lasso penalties, with the validation-selected penalty ($\alpha = 0.001$) marked
by a star. Source: `artifacts/validation_results.csv` (`lasso_path` rows); same data in **Inspect model
behaviour → Regularisation**.*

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

*Table 3.3a — Lasso validation MAE (2,208 hours), non-zero predictor count ($|w_j| > 10^{-10}$, intercept
excluded), and intercept across the seven tested penalties. Sources: `artifacts/validation_results.csv`
and `artifacts/lasso_path.csv`.*

The selected penalty is $\alpha = 0.001$ — the smallest value in the tested grid — with a validation MAE
of **50.2313** rentals/hour and **54** non-zero predictors. Across this grid, validation MAE increases
monotonically from 50.2313 at $\alpha = 0.001$ to 57.3421 at $\alpha = 10.0$, while the non-zero count
drops from 54 to 3 (note that validation error need not behave monotonically with $\alpha$ in general;
the monotone increase is simply what occurred on this grid).

Two regimes stand out in the observed trade-off:

- **Mild regularisation ($\alpha = 0.001$ to $0.1$):** Increasing $\alpha$ by two orders of magnitude
  eliminates 12 additional coefficients (54 down to 42) at a modest cost of +0.4965 rentals/hour in
  validation MAE (50.2313 to 50.7278). At $\alpha = 0.001$, Lasso's validation MAE is within 0.0029
  rentals/hour of the selected Ridge model (50.2284), indicating that heavier L1 shrinkage does not
  improve validation accuracy here.
- **Strong regularisation ($\alpha = 0.5$ to $10.0$):** Pushing the penalty further removes most or all
  calendar indicators and increases validation MAE by +2.7606 to +7.1109 rentals/hour relative to
  $\alpha = 0.001$. Even so, the three-predictor model at $\alpha = 10.0$ (57.3421) remains far below the
  seasonal baseline's validation MAE of 123.8847.

### How individual coefficients change across penalties

Table 3.3b tracks representative encoded features from `artifacts/lasso_path.csv` across six of the
seven tested penalties (all seven, including $\alpha = 0.01$, appear in `artifacts/lasso_path.csv` and
in the dashboard's Regularisation panel).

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

*Table 3.3b — Selected Lasso coefficients across tested penalties (`0` denotes $|w_j| \le 10^{-10}$).
Source: `artifacts/lasso_path.csv`.*

Four patterns appear in the saved coefficient path:

1. **Five predictors are already zero at $\alpha = 0.001$:** `hour=03`, `weekday=4`, `month=10`,
   `previous_hour_hum__missing`, and `previous_hour_windspeed__missing` (the last two have numerical
   values $-3.08 \times 10^{-14}$ and $-1.03 \times 10^{-15}$, within the $10^{-10}$ zero tolerance).
   Every one of these belongs to an exact linear dependency in the required input set: each one-hot
   block (`hour`, `weekday`, `month`) sums to 1 like the intercept, `workingday + holiday` equals the
   sum of `weekday=1` through `weekday=5`, and the four `previous_hour_*__missing` flags are identical
   binary columns because all four come from the same $t - 1\text{h}$ row. The four missing flags make
   this non-identifiability concrete: at $\alpha = 0.001$ the weight sits almost entirely on
   `previous_hour_count__missing` (−87.3937) and `previous_hour_temp__missing` (−0.0212), while at
   $\alpha = 0.1$ it splits between them (−43.4643 and −19.4238), before all four reach zero at
   $\alpha = 0.5$.
2. **Calendar blocks other than peak hours drop out first ($\alpha = 0.1$ to $1.0$):** Six of the seven
   `weekday=*` indicators are already zero at $\alpha = 0.1$ (only `weekday=3` remains at −0.2522). By
   $\alpha = 0.5$, all `weekday=*` indicators, `holiday`, `workingday`, `previous_24_hour_mean`, and 11
   of the 12 `month=*` indicators are zero (only `month=07` remains at −0.8366, and it reaches zero at
   $\alpha = 1.0$). Among calendar inputs, eight rush-hour transition indicators survive to
   $\alpha = 1.0$ (`hour=06, 07, 08, 09, 16, 17, 19, 20`) before every `hour=*` indicator becomes zero
   at $\alpha = 5.0$.
3. **Only lagged counts and previous-hour humidity remain at $\alpha = 5.0$; only the three count lags
   remain at $\alpha = 10.0$:** Previous-hour temperature (+11.5698 at `0.001` → +2.8156 at `1.0`) and
   wind speed (−3.8845 → −2.3890) become zero at $\alpha = 5.0$, leaving four predictors
   (`previous_hour_count`, `previous_week_count`, `previous_day_count`, `previous_hour_hum`). At
   $\alpha = 10.0$, `previous_hour_hum` also drops to zero, leaving just the three lagged counts.
4. **Two lagged counts grow in magnitude as calendar indicators are zeroed out:** Between
   $\alpha = 0.001$ and $\alpha = 5.0$, `previous_day_count` increases from +17.4073 to +29.9038 and
   `previous_week_count` increases from +38.8888 to +53.6605, even while `previous_hour_count` shrinks
   from +87.0369 to +58.4774. *Hypothesis:* as L1 regularisation eliminates the 24 one-hot `hour=*`
   indicators, the linear fit transfers weight onto the same-hour-of-day counts from 24 and 168 hours
   earlier, which partially carry the diurnal and weekly cycle in a smaller number of predictors.

### Interpreting signs, scale, and zeros

Coefficients must be read in light of the saved preprocessing (`artifacts/models/preprocessing.json`)
and feature correlation:

- **Mixed input scales:** The seven numerical history inputs are standardised using their training
  mean and standard deviation (for example, training standard deviations of 146.26 rentals/hour for
  `previous_hour_count` and 0.2006 for `previous_hour_hum`), so their coefficients measure rentals/hour
  per one training standard deviation. The one-hot calendar indicators and binary flags remain on the
  0/1 scale, so their coefficients measure rentals/hour when active; because L1 penalises raw coefficient
  magnitude $|w_j|$, this scaling also affects which features shrink first.
- **Correlated predictors explain seemingly counter-intuitive signs:** At $\alpha = 0.001$,
  `previous_24_hour_mean` has a negative coefficient (−2.3280) and `hour=09` / `hour=19` have large
  negative coefficients (−57.3573 and −54.9022), while `hour=08` and `hour=17` have large positive
  coefficients (+88.3255 and +75.9299). *Hypothesis:* because `previous_hour_count` carries a strong
  positive weight (+87.0369), hours that jump up relative to the preceding hour (such as 08:00 after
  07:00, or 17:00 after 16:00) receive positive adjustments, whereas hours that drop sharply after a
  peak (09:00 after 08:00, 19:00 after 18:00) receive negative adjustments; similarly,
  `previous_24_hour_mean` acts as a small linear offset once the three individual count lags are already
  in the model.
- **No causal interpretation and what a zero means:** Coefficient signs describe conditional linear
  adjustments inside this fitted model and do not establish causal effects of calendar time or weather
  on demand. Likewise, a zero coefficient (such as `month=10` at $\alpha = 0.001$ or `previous_hour_temp`
  at $\alpha = 5.0$) is a property of this L1-penalised fit under correlated and collinear inputs; it
  does not show that the underlying calendar period or weather variable has no relationship with rentals.

## 3.4 History experiment: calendar-only vs. full-input Ridge

To test whether completed-hour history and previous-hour weather improve validation accuracy over
calendar information alone without changing the regression method, Ridge regression was fitted twice on
the same 11,539 training hours (`2011-01-01 00:00` – `2012-04-30 23:00`) and evaluated on the same
2,208 validation hours (`2012-05-01 00:00` – `2012-07-31 23:00`) using the same zero-clipping rule
$\max(0, b + x^\top w)$:

- **Calendar only (45 encoded predictors):** one-hot `hour` (24), `weekday` (7), and `month` (12), plus
  binary `holiday` and `workingday`, through a separate training-only `Preprocessor` with
  `use_history=False`.
- **Full required input set (59 encoded predictors):** the same 45 calendar columns plus the seven
  standardised historical inputs (counts at $t - 1\text{h}$, $t - 24\text{h}$, $t - 168\text{h}$,
  previous-24-hour mean, and previous-hour `temp`, `hum`, `windspeed`) and their seven binary missing
  flags.

Each input set was tuned **separately** over the same five-point Ridge penalty grid
$\alpha \in \{0.01, 0.1, 1.0, 10.0, 100.0\}$ so that the comparison does not penalise the calendar-only
variant with a regularisation strength chosen for the full model. No test-period outcomes were used
(verified in `checks/test_pipeline.py`). The calendar-only Ridge is an additional diagnostic fit and is
excluded from the five-model comparison and default-model selection (`checks/test_model_selection.py`).
All candidate and selected rows are stored in `artifacts/validation_results.csv` (`experiment = history`)
and summarised in `artifacts/config.json` (`history_experiment`), and are shown in the dashboard under
**Inspect model behaviour → History experiment**.

### Validation results

| Input set | Encoded predictors | Selected Ridge $\alpha$ | Validation hours | Validation MAE (rentals/hour) |
| --- | ---: | ---: | ---: | ---: |
| Calendar only | 45 | `0.01` | 2,208 | 115.1690 |
| Full required input set | 59 | `0.01` | 2,208 | 50.2284 |
| **Difference (calendar-only − full)** | — | — | 2,208 | **+64.9406** (−56.39%) |

*Table 3.4a — Selected validation MAE of calendar-only vs. full-input Ridge on the 2,208 validation
hours. Sources: `artifacts/validation_results.csv` (`history` rows) and `artifacts/config.json`
(`history_experiment`); same table in **Inspect model behaviour → History experiment**.*

| Ridge $\alpha$ | Calendar-only validation MAE | Full-input validation MAE |
| ---: | ---: | ---: |
| `0.01` | **115.1690** (selected) | **50.2284** (selected) |
| `0.1` | 115.1796 | 50.2291 |
| `1.0` | 115.2853 | 50.2363 |
| `10.0` | 116.3259 | 50.3087 |
| `100.0` | 125.5079 | 51.0513 |

*Table 3.4b — Full five-penalty validation grid for both Ridge variants (2,208 validation hours).
Source: `artifacts/validation_results.csv` (`experiment = history`).*

Adding the historical inputs reduces validation MAE substantially: from **115.1690** to **50.2284**
rentals/hour — an improvement of **+64.9406** rentals/hour, or **56.39%** of the calendar-only error.
Both variants independently select $\alpha = 0.01$, and the gap is insensitive to the penalty: even the
weakest full-input candidate (`51.0513` at $\alpha = 100.0$) outperforms the best calendar-only
candidate (`115.1690` at $\alpha = 0.01$) by more than 64 rentals/hour.

### Comparison with the seasonal baseline and full model

Relating this diagnostic fit to the principal validation results (`artifacts/validation_results.csv`,
`experiment = model_selection`, 2,208 validation hours):

- **Seasonal baseline** (training mean by `(hour, workingday)`): validation MAE **123.8847**.
- **Calendar-only Ridge** (45 calendar predictors): validation MAE **115.1690**, improving on the
  seasonal baseline by **8.7157** rentals/hour.
- **Full-input Ridge** (59 predictors, the validation-selected default model): validation MAE
  **50.2284**, improving on the seasonal baseline by **73.6563** rentals/hour.

In other words, moving from the `(hour, workingday)` lookup table to an additive calendar-only Ridge
model (which adds `month`, `weekday`, and `holiday`, though without explicit `hour × workingday`
interactions) captures only 8.7157 rentals/hour of the total 73.6563 rentals/hour reduction relative to
the baseline; the remaining **64.9406** rentals/hour reduction appears only when the completed-hour
historical inputs are included.

*Hypothesis:* A likely reason calendar-only Ridge still suffers over 115 rentals/hour of validation MAE
is the upward shift in demand between the 2011–early-2012 training period and the May–July 2012
validation period (documented in Section 3.5 via `artifacts/count_distribution.csv`, TV = 0.2846).
Because `yr` is not an input and the fitted coefficients stay fixed after training, calendar indicators
alone cannot track a higher overall level of rentals in 2012 or day-to-day weather-driven swings; by
contrast, lagged counts (`previous_hour_count`, `previous_day_count`, `previous_week_count`) evolve
with recent demand during replay without retraining.

### What this experiment does not establish

Three boundaries apply to interpreting this result:

1. **Rental history and previous-hour weather are added together.** The full input set adds both the
   four lagged-count features and the three previous-hour weather features (plus their seven missing
   flags) in one step. This experiment therefore does **not** separately identify how much of the
   +64.9406 rentals/hour gain comes from lagged counts versus previous-hour weather (separating the two
   would require an ablation fitting calendar + weather and calendar + lagged counts independently;
   while Section 3.3 shows that under strong L1 penalties the three lagged counts are the last
   predictors retained, that is not a separate ablation of weather versus rental history).
2. **Validation diagnostic only.** These figures are measured on the validation period
   (`2012-05-01` – `2012-07-31`) and remain distinct from final-test evaluation
   (`2012-08-01` – `2012-12-31`), where only the five full-protocol models are scored.
3. **Predictive association, not causality.** The lower validation MAE shows that historical counts and
   earlier weather carry strong predictive information for the next hour's rentals in this dataset; it
   does not establish a causal effect of earlier rentals or weather on subsequent demand.

## 3.5 Training vs. validation count distribution (total variation distance)

To check whether hourly demand shifted between model fitting and validation selection, we compare the
empirical distribution of recorded counts over the fixed full training period (`2011-01-01` –
`2012-04-30`, $n = 11{,}539$ hours) and the fixed full validation period (`2012-05-01` – `2012-07-31`,
$n = 2{,}208$ hours). Test counts are not used here. In this section, "distribution" means the share
of observed hours in each rental-count bin, distinct from a model's forecast distribution for a single
hour (Section 3.2).

Under Decision 5 (`artifacts/config.json → count_histogram`), common bin edges were fitted on training
counts only and frozen before inspecting validation: 20 equal-width left-closed bins $[a, b)$ of width
30.45 rentals/hour from 0 to the training 99th percentile (`609.0`), plus one overflow bin
$[609, \infty)$ (21 bins total). Every count, including zero and the maximum, lands in exactly one
bin. The bin edges, counts, proportions, and total variation distance are stored in
`artifacts/count_distribution.csv` and shown in **Data overview → 3 · Count distribution: training vs
validation**, separately from the date-filtered overview plot.

![Training vs. validation count distribution with shared training-fitted bins](figures/count_distribution.png)

*Figure 3.5 — Share of observed hours per training-fitted rental-count bin in training ($n = 11{,}539$)
and validation ($n = 2{,}208$), with $\text{TV} = 0.2846$. Source: `artifacts/count_distribution.csv`;
same chart and 21-bin table in **Data overview → 3 · Count distribution**.*

### Total variation distance and bins that shifted most

With training proportion $p_b$ and validation proportion $q_b$ in bin $b$, the binned total variation
distance is

$$\text{TV} = \frac{1}{2} \sum_{b=0}^{20} |p_b - q_b| = \mathbf{0.2846}$$

on $[0, 1]$ (0 = identical binned proportions, 1 = disjoint). Because TV depends on the bin edges,
Table 3.5 reports the exact boundaries of the eight bins with the largest absolute share changes,
along with the combined split at 243.6 rentals/hour (all 21 bins appear in
`artifacts/count_distribution.csv`).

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

*Table 3.5 — The eight individual bins with the largest absolute share changes between training and
validation, plus the aggregate split at 243.6 rentals/hour. Source: `artifacts/count_distribution.csv`
($\text{TV} = 0.2846$).*

Demand shifts upward across the board in validation. Every bin below 213.15 rentals/hour (bins 0–6)
loses share, led by `[0, 30.45)` (−8.24 percentage points, from 23.87% to 15.63%) and the `[60.9, 152.25)`
range (bins 2–4 combined: −14.76 pp). Every bin from 213.15 upward (bins 7–20) gains share. Overall,
hours below 243.6 rentals fall from 77.82% in training to 50.14% in validation, while hours at or
above 243.6 more than double from 22.18% to 49.86%. The single largest upward move is in the overflow
bin `[609, ∞)`, which rises ninefold (9.02×) from 1.01% (117 training hours, by definition the top 1%)
to 9.15% (202 validation hours).

### Relation to validation performance and limits of TV

This upward shift puts three validation results from earlier sections in context. Calendar-only models
with fixed training weights and no year predictor — the seasonal baseline (validation MAE 123.8847)
and calendar-only Ridge (115.1690, Section 3.4) — have no way to follow a period in which almost half
of all hours exceed 243.6 rentals and 9.15% exceed the training 99th percentile. By contrast,
full-input Ridge (50.2284), Bayesian (50.2302), and Lasso (50.2313) receive updated lagged counts
during replay and adapt to the higher demand level without refitting. *Hypothesis:* placing 9.15% of
validation hours above the training 99th percentile also widens absolute count fluctuations —
consistent with Bayesian validation residual variance rising to 2.255× the training $\sigma^2$
estimate (Section 3.2) — and pushes Poisson's log-link linear predictor beyond its training range
(validation MAE 83.9607).

A high TV distance alone does not establish a cause or prove model failure. The training period covers
16 months spanning two winters (`Jan 2011` – `Apr 2012`), whereas validation covers three summer
months (`May` – `Jul 2012`), so seasonal mix and multi-year system growth are confounded inside
$\text{TV} = 0.2846$. Whether any model degrades under the shift has to be assessed from forecast
errors and residual diagnostics (Sections 3.1–3.2 and 3.6), not from TV by itself.

## 3.6 Largest errors and hourly residuals

*[Or (proposed): pattern of the ten largest test errors and mean signed residuals by hour for the default model (Ridge); three individual cases analysed in Chapter 4. Sources: `artifacts/predictions.csv`, `artifacts/metrics_residuals_by_hour.csv`; **Inspect model behaviour → Largest errors** and **Residuals by hour**.]*
