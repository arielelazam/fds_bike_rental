<!--
DRAFT of report chapter 3 (task 7.3).
Owners: Doron (3.1–3.6, completing Chapter 3 by agreement with Ariel and Or).
Every number comes from artifacts/metrics.csv, artifacts/metrics_coverage.csv,
artifacts/metrics_residuals_by_hour.csv, artifacts/predictions.csv, artifacts/inputs.csv,
artifacts/validation_results.csv, artifacts/lasso_path.csv, artifacts/config.json,
artifacts/data_audit.csv, artifacts/count_distribution.csv, artifacts/models/baseline_table.csv and
artifacts/models/preprocessing.json (secondary summaries over predictions.csv are reproduced by
`python scripts/report_diagnostics.py`).
-->

# 3. Results

## 3.1 Five-model point errors and validation vs. test ranking

All five selected models were frozen after validation selection (`artifacts/config.json`) and replayed
without retraining on the same 3,632 observed test hours (`2012-08-01 00:00` – `2012-12-31 23:00`;
40 missing calendar hours are excluded and never filled as zero). Point forecasts are left unrounded.
Ridge, Lasso, and Bayesian point predictions are clipped at zero ($\hat{y} = \max(0, \text{raw mean})$,
which triggers on 160 test hours for Ridge and Bayesian and 161 for Lasso), while the seasonal
baseline and Poisson means are already non-negative. Full-test scores are stored in
`artifacts/metrics.csv`, per-hour forecasts in `artifacts/predictions.csv`, and validation scores in
`artifacts/validation_results.csv`. The dashboard shows both summary tables side by side under
**Compare models → 1 · Model selection on validation, then the full test period**.

| Model | Selected setting (validation) | Validation MAE (2,208 h) | Test MAE (3,632 h) | Test RMSE (3,632 h) | $\Delta$ Test MAE vs. baseline | RMSE / MAE | Train time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal baseline | `—` | 123.8847 | 115.8183 | 162.5811 | — | 1.404 | 0.016 |
| **Ridge regression (default ★)** | `alpha=0.01` | **50.2284** | **48.9555** | **73.4153** | −66.8628 (−57.73%) | 1.500 | 0.022 |
| Lasso regression | `alpha=0.001` | 50.2313 | 48.9612 | 73.4192 | −66.8571 (−57.73%) | 1.500 | 1.504 |
| Poisson count forecast | `alpha=1e-05` | 83.9609 | 86.6303 | 174.7038 | −29.1880 (−25.20%) | 2.017 | 0.081 |
| Bayesian linear regression | `alpha=0.0001, sigma2=2349.13` | 50.2302 | 48.9569 | 73.4167 | −66.8614 (−57.73%) | 1.500 | 0.016 |

*Table 3.1 — Validation MAE (2012-05-01 – 2012-07-31) alongside full-test MAE, RMSE, change relative to
the seasonal baseline, RMSE/MAE ratio, and training time (2012-08-01 – 2012-12-31), in fixed model
order. Training time (`train_seconds` in `artifacts/metrics.csv`) is wall-clock seconds to fit the
`Preprocessor` on training hours plus the selected model configuration, excluding loading, feature
construction, candidate search, and prediction (`artifacts/config.json → training_time_definition`).
Sources: `artifacts/validation_results.csv` and `artifacts/metrics.csv`.*

![Default model actual vs. predicted rentals during the first seven test days](figures/actual_vs_predicted_first_test_week.png)

*Figure 3.1 — Recorded hourly counts versus Ridge (default) point forecasts over the first seven test
days (`2012-08-01` – `2012-08-07`). Missing hours stay as gaps, never zero. Source:
`artifacts/predictions.csv`; interactive view with model and date selectors in **Compare models →
3 · Actual vs predicted**.*

### Performance relative to the seasonal baseline

Every regression model lowers test MAE relative to the `(hour, workingday)` seasonal baseline
(115.8183 rentals/hour), with a clear gap between the three linear models and Poisson.

Ridge, Bayesian linear regression, and Lasso cut test MAE by 57.73% (about 66.86 rentals/hour, down to
48.96) and cut test RMSE by 54.84% (about 89.16 rentals/hour, from 162.58 to 73.42). Across all 3,632
test hours their point errors are nearly identical: test MAE spans 0.0057 rentals/hour (48.9555 to
48.9612) and test RMSE spans 0.0039 (73.4153 to 73.4192). That closeness is expected, because all
three use the same 59 encoded predictors and selected small regularisation penalties on validation. In
Figure 3.1, Ridge follows both the weekday twin-peak commute shape and the single midday weekend curve
(4–5 August 2012), while still missing sharp peaks by tens to hundreds of rentals.

Poisson regression reduces test MAE relative to the baseline by 29.1880 rentals/hour (−25.20%, to
86.6303), yet stays 37.67 rentals/hour above the linear models in MAE and finishes worse than the
seasonal baseline in test RMSE (174.7038 vs. 162.5811, +12.1227 rentals/hour or +7.46%). Under the
documented timing definition, all five models fit in under two seconds: Baseline (0.016 s), Bayesian
(0.016 s) and Ridge (0.022 s) are fastest, followed by Poisson (0.081 s) and Lasso (1.504 s). These are
single-run wall-clock times on one Windows computer and vary between runs: in the four runs of 2026-11-28 Lasso
took 0.95–1.94 s with unchanged code, against 0.777 s in the run committed before, and Poisson took 0.08–0.16 s
with the Newton solver, against 0.260 s with the previous lbfgs solver. Only their order of magnitude is meaningful.

### Why MAE and RMSE differ, especially for Poisson

MAE weights errors linearly, whereas RMSE squares each error before averaging and is therefore much
more sensitive to large misses. For the seasonal baseline (`RMSE / MAE = 1.404`) and the three linear
models (`RMSE / MAE = 1.500`), RMSE sits 40%–50% above MAE because occasional large errors occur
during commute transitions (Section 3.6 and Chapter 4).

For Poisson regression, `RMSE / MAE` rises to 2.017, which flips its comparison against the baseline
(lower MAE, higher RMSE). In `artifacts/predictions.csv`, Poisson produces 207 test hours with
predicted mean $\mu > 1{,}000$ and 109 test hours with $|\text{actual} - \mu| > 500$. Its three
largest test misses are all evening rush-hour over-predictions at 18:00: `2012-09-11 18:00`
($\mu = 2{,}531.50$ vs. actual `877`, error $-1{,}654.50$), `2012-10-24 18:00` ($\mu = 2{,}342.19$ vs.
actual `858`, error $-1{,}484.19$), and `2012-09-20 18:00` ($\mu = 2{,}328.53$ vs. actual `900`, error
$-1{,}428.53$).

*Hypothesis:* Because standardised lagged counts enter linearly inside the log link
$\mu(x) = \exp(b + x^\top w)$, high 2012 rush-hour counts above the 2011–early-2012 training range are
extrapolated exponentially rather than linearly, generating extreme forecasts that heavily penalise
squared error.

### Validation selection vs. test ranking

Ridge (`alpha=0.01`) is the dashboard's default model solely because it achieved the lowest validation
MAE (50.2284 over 2,208 hours), ahead of Bayesian linear regression (50.2302, gap 0.0018) and Lasso
(50.2313, gap 0.0029). All hyperparameters and the default choice were frozen in `artifacts/config.json`
before any test score was computed.

On the test period, the five-model ordering happens to stay the same: Ridge (48.9555) < Bayesian
(48.9569) < Lasso (48.9612) < Poisson (86.6303) < Baseline (115.8183). That match is an observed
post-hoc outcome, not the reason Ridge was chosen; test results never enter selection, and the 0.0014
test MAE gap between Ridge and Bayesian has no practical effect on point accuracy (Bayesian trades
that negligible gap for explicit prediction intervals; Section 3.2).

Test MAE is slightly lower than validation MAE for Baseline (115.82 vs. 123.88), Ridge (48.96 vs.
50.23), Bayesian (48.96 vs. 50.23), and Lasso (48.96 vs. 50.23), while Poisson worsens from 83.96 to
86.63. *Hypothesis:* validation covers May–July 2012 (peak summer volume), whereas test runs from
August through December 2012 and includes lower-volume autumn and winter months, lowering average
error scale for the baseline and linear models while August–October peaks still produce large
exponential misses in Poisson.

## 3.2 Poisson probability score and interval coverage

Point error alone does not show whether a model's predictive distribution matches observed outcome
spread. Among the five methods, only Poisson regression and Bayesian linear regression produce
predictive distributions and central 80%/95% intervals; Seasonal baseline, Ridge, and Lasso have no
predictive distribution and are marked **Unavailable** in the app and left empty in
`artifacts/predictions.csv`.

### Two distinct interval constructions

The two uncertainty models rest on different assumptions and are not interchangeable (Sections 2.4–2.5).
Poisson regression models the target count as $Y \mid x \sim \text{Poisson}(\mu(x))$ with the fitted
mean $\mu(x)$ held fixed, taking discrete central quantiles (`scipy.stats.poisson.ppf` at 0.10/0.90
and 0.025/0.975) with integer endpoints. Because a Poisson distribution forces
$\text{Var}(Y \mid x) = \mu(x)$, interval width grows only as $\sqrt{\mu}$ and omits both
overdispersion and coefficient estimation uncertainty.

Bayesian linear regression instead uses a continuous Gaussian approximation
$Y \mid \phi, y \sim \mathcal{N}(\mu_*, v_*)$ centred on the unclipped raw mean $\mu_* = \phi^\top m$,
with total predictive variance $v_* = \sigma^2 + \phi^\top S \phi$. Here $\sigma^2 = 2{,}349.1329$ is
the constant observation-noise variance estimated on training residuals only (Decision 1), and
$\phi^\top S \phi$ is the input-dependent coefficient variance. Central intervals are
$\mu_* \pm 1.28155\sqrt{v_*}$ (80%) and $\mu_* \pm 1.95996\sqrt{v_*}$ (95%). Negative lower endpoints
are kept unchanged in `artifacts/predictions.csv`, the app, and the coverage audit rather than
truncated; on the test period this occurs on 878 of 3,632 hours at 80% and 1,097 at 95%.

### Poisson discrete probability score

Over all 3,632 test hours (`artifacts/metrics.csv`; **Compare models → 2 · Poisson probability score**),
Poisson achieves a mean negative log-probability $-\log \Pr(Y = y \mid \mu)$ of **25.7144 nats/hour**
(natural log, computed with unrounded $\mu$ via `-scipy.stats.poisson.logpmf(y, mu)`). This is a
discrete count-probability score, not a continuous Gaussian log-density score, so it is reported for
Poisson alone and cannot be compared numerically to Gaussian density scores. An average loss of 25.71
nats/hour means the fitted $\text{Poisson}(\mu)$ distribution routinely assigns very little probability
to the observed count, consistent with the under-coverage below.

### Observed interval coverage and width

Coverage is evaluated on the saved endpoints in `artifacts/predictions.csv` using inclusive bounds
$\mathbb{1}\{L_i \le y_i \le U_i\}$ and saved in `artifacts/metrics_coverage.csv` (**Inspect model
behaviour → Interval coverage**). No group is empty ($n = 3{,}632$ overall; $n = 1{,}175$ for
`workingday = 0`; $n = 2{,}457$ for `workingday = 1`; $n = 148\text{–}152$ per hour of day).

| Model | Nominal level | Group | Hours ($n$) | Observed coverage (%) | Mean width (rentals) |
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

*Table 3.2 — Test-period observed interval coverage (inclusive bounds) and mean interval width overall
and by `workingday` (`2012-08-01` – `2012-12-31`). Source: `artifacts/metrics_coverage.csv`; same
tables in **Inspect model behaviour → Interval coverage**.*

![Observed interval coverage by hour of day for Poisson and Bayesian models](figures/coverage_by_hour.png)

*Figure 3.2 — Observed 80% (left) and 95% (right) test coverage by target hour ($n = 148\text{–}152$
hours per bar) against the dashed nominal reference lines. Source: `artifacts/metrics_coverage.csv`;
same data in **Inspect model behaviour → Interval coverage**.*

### Reading Poisson intervals against its variance assumption

Poisson under-covers across every slice of the test period: overall coverage is 23.46% against 80%
nominal (mean width 37.47 rentals) and 34.77% against 95% nominal (mean width 57.27 rentals). Coverage
is lower on weekends and holidays (`workingday = 0`: 17.96% at 80%, 26.13% at 95%) than on working
days (`workingday = 1`: 26.09% and 38.91%), while mean widths differ by only 2.7–4.2 rentals. Across
the 24 hourly groups (Figure 3.2; each bar has $n = 148\text{–}152$ hours, so single-hour rates are
noisier than the 3,632-hour total), Poisson under-covers at every hour: 80% coverage falls to 1.32% at
06:00 (width 21.87), 1.99% at 07:00 (width 39.04), 7.24% at 17:00 (width 70.91), and 8.61% at 08:00
(width 58.66), reaching a maximum of 60.00% at 04:00 (width 6.07). At 95%, coverage stays at 1.99% at
07:00, 5.30% at 06:00, and 13.16% at 17:00, reaching 82.00% only at 04:00 (width 9.20).

Two observed facts are consistent with why Poisson intervals miss so often. First, the counts are
heavily overdispersed relative to $\text{Var} = \mu$: computing the Pearson dispersion
$\frac{1}{n}\sum (y_i - \mu_i)^2 / \mu_i$ on `artifacts/predictions.csv` (`python scripts/report_diagnostics.py`;
also `ai_log.md` Entry 9) gives 37.66 on validation and 42.40 on test, compared with about 1 for a
well-specified Poisson distribution. Because the Poisson law restricts standard deviation to
$\sqrt{\mu}$, its mean 80% width (37.47) is less than a third of the Bayesian width (124.58). Second,
large log-link mean errors shift the intervals away from actual counts at rush hours (Section 3.1; for
example, on `2012-08-01 08:00`, Poisson predicts $\mu = 1{,}018.40$ with 80% interval `[978, 1059]`
when the recorded count is 681). *Hypothesis:* both overdispersion and a misspecified mean likely
contribute to the 23.46% / 34.77% under-coverage; replacing Poisson with an overdispersed count model
(such as negative binomial) and transforming lagged counts before the log link would address both
defects (proposed as a validation exercise in Chapter 4).

### Reading Bayesian intervals against its Gaussian variance assumption

Bayesian intervals are much closer to nominal overall — 72.30% vs. 80% (mean width 124.58 rentals) and
83.65% vs. 95% (mean width 190.52 rentals) — with similar rates on weekends/holidays (70.98% / 83.06%)
and working days (72.93% / 83.92%). Looking at coverage and width by hour (Figure 3.2), however, shows
that the aggregate figure averages out two opposite errors caused by the constant-variance Gaussian
assumption.

In `artifacts/metrics_coverage.csv`, Bayesian mean width is almost identical at every hour of the day:
124.54 to 124.67 rentals at 80% and 190.46 to 190.66 at 95%. Checking the variance components in
`artifacts/predictions.csv` explains why: the fixed training noise variance $\sigma^2 = 2{,}349.13$
makes up more than 97% of $v_*$ on every test hour, while coefficient uncertainty $\phi^\top S \phi$
ranges from 9.10 (median 12.09) to 63.62 — at most 2.64% of $v_*$, as expected with 11,539 training
rows. A single constant width is therefore too wide overnight (00:00–05:00 reaches 96.71%–100.00%
coverage at 80% and 98.68%–100.00% at 95%, with negative lower endpoints) and too narrow during busy
commute hours (80% coverage drops to 13.25% at 09:00, 17.76% at 17:00, 27.15% at 07:00, and 30.46% at
08:00; 95% coverage drops to 28.29% at 17:00 and 29.80% at 09:00).

Even overall, Bayesian under-covers by 7.70 percentage points at 80% and 11.35 percentage points at
95%. Evaluating Bayesian unclipped raw-residual variance (`ddof = 0`, `python scripts/report_diagnostics.py`
on `artifacts/predictions.csv`) shows an increase from the training estimate $\sigma^2 = 2{,}349.13$ to
5,297.01 on validation (2.255× training) and 5,387.59 on test (2.293× training). *Hypothesis:*
together with the repeated rush-hour bias documented in Section 3.6 (under-prediction at 07:00, 08:00,
and 17:00; over-prediction at 09:00), this growth in demand scale after training causes a fixed
training-estimated $\sigma^2$ to understate late-2012 spread at high-volume hours.

## 3.3 Lasso regularisation experiment

To measure how L1 regularisation trades validation error against sparsity, Lasso was fitted on all
11,539 observed training hours (`2011-01-01 00:00` – `2012-04-30 23:00`) using the shared full-input
transformation (59 encoded predictor columns; Section 2.3) at seven positive penalties spanning four
orders of magnitude: $\alpha \in \{0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0\}$. Each fit was scored with
zero-clipped point predictions $\max(0, b + x^\top w)$ on the same 2,208 observed validation hours
(`2012-05-01 00:00` – `2012-07-31 23:00`). Under the frozen rule in `artifacts/config.json`
(`lasso_zero_tolerance = 1e-10`), a predictor coefficient counts as non-zero when $|w_j| > 10^{-10}$;
the intercept $b$ is excluded from the count and reported separately. Results are saved in
`artifacts/validation_results.csv` (`experiment = lasso_path`) and `artifacts/lasso_path.csv`, and
shown in **Inspect model behaviour → Regularisation**.

![Lasso validation MAE and non-zero coefficient count across tested penalties](figures/lasso_penalty.png)

*Figure 3.3 — Validation MAE (left) and non-zero predictor count out of 59 (right) across the seven
tested Lasso penalties, with the validation-selected penalty ($\alpha = 0.001$) marked by a star.
Source: `artifacts/validation_results.csv` (`lasso_path` rows); same data in **Inspect model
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

Validation selects $\alpha = 0.001$, the smallest tested value, with a validation MAE of 50.2313
rentals/hour and 54 non-zero predictors. Across these seven penalties, validation MAE rises
monotonically from 50.2313 to 57.3421 while the non-zero count drops from 54 to 3 (validation error
need not change monotonically with $\alpha$ in general; the monotone rise is simply what occurs on
this grid).

Between $\alpha = 0.001$ and $\alpha = 0.1$, removing 12 more predictors (54 down to 42) adds 0.4965
rentals/hour to validation MAE (50.2313 to 50.7278). At $\alpha = 0.001$, Lasso is within 0.0029
rentals/hour of selected Ridge (50.2284), so stronger L1 shrinkage does not improve validation
accuracy here. Pushing $\alpha$ to 0.5–10.0 removes most or all calendar indicators and raises
validation MAE by +2.7606 to +7.1109 rentals/hour, though even the three-predictor model at
$\alpha = 10.0$ (57.3421) remains far below the seasonal baseline's validation MAE of 123.8847.

### Coefficient path across penalties

Table 3.3b tracks representative encoded features from `artifacts/lasso_path.csv` across six of the
seven tested penalties (all seven, including $\alpha = 0.01$, appear in `artifacts/lasso_path.csv` and
in the Regularisation panel).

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

*Table 3.3b — Representative Lasso coefficients across tested penalties (`0` denotes $|w_j| \le 10^{-10}$).
Source: `artifacts/lasso_path.csv`.*

Five predictors are already zero at $\alpha = 0.001$: `hour=03`, `weekday=4`, `month=10`,
`previous_hour_hum__missing`, and `previous_hour_windspeed__missing` (the last two equal
$-3.08 \times 10^{-14}$ and $-1.03 \times 10^{-15}$, within the $10^{-10}$ tolerance). All five belong
to exact linear dependencies in the required inputs: each one-hot block (`hour`, `weekday`, `month`)
sums to 1 like the intercept, `workingday + holiday` equals the sum of `weekday=1` through `weekday=5`,
and the four `previous_hour_*__missing` flags are identical binary columns because all four come from
the same $t - 1\text{h}$ row. Those identical flags show why single coefficients inside a collinear
group are not identifiable: at $\alpha = 0.001$, weight sits on `previous_hour_count__missing`
(−87.3937) and `previous_hour_temp__missing` (−0.0212), while at $\alpha = 0.1$ it splits between them
(−43.4643 and −19.4238) before all four vanish at $\alpha = 0.5$.

As $\alpha$ grows from 0.1 to 1.0, calendar blocks other than peak hours drop out first. Six of seven
`weekday=*` indicators are already zero at $\alpha = 0.1$ (only `weekday=3` remains at −0.2522). By
$\alpha = 0.5$, all `weekday=*` indicators, `holiday`, `workingday`, `previous_24_hour_mean`, and 11
of 12 `month=*` indicators are zero (`month=07` is last at −0.8366, reaching zero at $\alpha = 1.0$).
Eight rush-hour transition indicators survive to $\alpha = 1.0$ (`hour=06, 07, 08, 09, 16, 17, 19, 20`)
before every `hour=*` indicator drops to zero at $\alpha = 5.0$. At $\alpha = 5.0$, previous-hour
temperature (+11.5698 at `0.001` → +2.8156 at `1.0`) and wind speed (−3.8845 → −2.3890) are also zero,
leaving four predictors (`previous_hour_count`, `previous_week_count`, `previous_day_count`,
`previous_hour_hum`). At $\alpha = 10.0$, `previous_hour_hum` becomes zero too, leaving only the three
lagged counts.

Notably, `previous_day_count` grows from +17.4073 at $\alpha = 0.001$ to +29.9038 at $\alpha = 5.0$,
and `previous_week_count` grows from +38.8888 to +53.6605, even as `previous_hour_count` shrinks from
+87.0369 to +58.4774. *Hypothesis:* once L1 regularisation zeroes out the 24 `hour=*` indicators, the
linear fit shifts weight onto same-hour-of-day counts from 24 and 168 hours earlier, which carry part
of the diurnal and weekly cycle in two predictors.

### Interpreting signs, scale, and zeros

Coefficients must be read together with the saved preprocessing (`artifacts/models/preprocessing.json`)
and correlated inputs. The seven historical numeric predictors are standardised by their training mean
and standard deviation (for example, training standard deviations of 146.26 rentals/hour for
`previous_hour_count` and 0.2006 for `previous_hour_hum`), so their coefficients are in rentals/hour
per training standard deviation. One-hot calendar indicators and binary flags stay on the 0/1 scale,
so their coefficients are in rentals/hour when active; because L1 penalises raw $|w_j|$, this mixed
scaling also influences which terms shrink first.

Correlation across predictors also explains signs that would look counter-intuitive in isolation. At
$\alpha = 0.001$, `previous_24_hour_mean` has a negative weight (−2.3280), `hour=09` and `hour=19`
have large negative weights (−57.3573 and −54.9022), and `hour=08` and `hour=17` have large positive
weights (+88.3255 and +75.9299). *Hypothesis:* because `previous_hour_count` already carries a large
positive weight (+87.0369), hours that jump up from the previous hour (08:00 after 07:00, 17:00 after
16:00) get positive adjustments, whereas hours that drop sharply after a peak (09:00 after 08:00,
19:00 after 18:00) get negative adjustments, and `previous_24_hour_mean` acts as a small linear offset
once the three individual count lags are present.

In every case, coefficient signs describe conditional linear weights within this fitted model rather
than causal effects on bike rentals. Likewise, a zero coefficient (such as `month=10` at $\alpha = 0.001$
or `previous_hour_temp` at $\alpha = 5.0$) is a property of this penalised fit under correlated and
collinear inputs; it does not prove that the underlying calendar or weather quantity has no
relationship with demand.

## 3.4 History experiment: calendar-only vs. full-input Ridge

To test whether historical counts and previous-hour weather improve validation accuracy over calendar
inputs alone while holding the regression method fixed, Ridge regression was fitted twice on the same
11,539 training hours (`2011-01-01 00:00` – `2012-04-30 23:00`) and evaluated on the same 2,208
validation hours (`2012-05-01 00:00` – `2012-07-31 23:00`) with the same zero-clipping rule
$\max(0, b + x^\top w)$. The calendar-only variant uses the 45 encoded calendar columns (one-hot
`hour`, `weekday`, `month`, plus binary `holiday` and `workingday`) via a separate training-only
`Preprocessor` (`use_history=False`). The full variant uses all 59 encoded columns (the same 45
calendar columns plus the seven standardised history inputs and seven binary missing flags).

Each input set was tuned separately over the same five-point Ridge grid
$\alpha \in \{0.01, 0.1, 1.0, 10.0, 100.0\}$ so the calendar-only model is not handicapped by the full
model's penalty. No test outcomes were used (`checks/test_pipeline.py`), and the calendar-only fit is
kept strictly as a diagnostic outside the five-model comparison and default selection
(`checks/test_model_selection.py`). Candidate and selected rows are saved in
`artifacts/validation_results.csv` (`experiment = history`), summarised in `artifacts/config.json`
(`history_experiment`), and shown in **Inspect model behaviour → History experiment**.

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

Adding the historical inputs reduces validation MAE from 115.1690 to 50.2284 rentals/hour, a gain of
**+64.9406 rentals/hour** (−56.39%). Both variants independently pick $\alpha = 0.01$, and the result
does not depend on penalty choice: even the weakest full-input setting (51.0513 at $\alpha = 100.0$)
beats the best calendar-only setting (115.1690 at $\alpha = 0.01$) by more than 64 rentals/hour.

### Comparison with the seasonal baseline and full model

In `artifacts/validation_results.csv` (`model_selection`, 2,208 validation hours), the seasonal
baseline reaches 123.8847 MAE, calendar-only Ridge reaches 115.1690 (an improvement of 8.7157 over the
baseline), and full-input Ridge reaches 50.2284 (an improvement of 73.6563 over the baseline). Switching
from the `(hour, workingday)` lookup table to additive calendar-only Ridge (which adds `month`,
`weekday`, and `holiday`, without `hour × workingday` interactions) accounts for only 8.7157
rentals/hour of the 73.6563 gap; the remaining 64.9406 rentals/hour appears only when the historical
inputs are added.

*Hypothesis:* calendar-only Ridge likely stays above 115 MAE because demand shifted upward between the
2011–early-2012 training window and the May–July 2012 validation window (Section 3.5; $\text{TV} = 0.2846$).
Without a year predictor and with frozen training weights, calendar indicators alone cannot follow a
higher 2012 demand level or day-to-day weather swings, whereas lagged counts evolve with recent demand
during replay without retraining.

### What this comparison does not establish

First, the full input set adds both rental history (four lagged-count features) and previous-hour
weather (three fields, plus seven missing flags) together, so this experiment does not separate how
much of the +64.9406 MAE gain comes from lagged counts versus previous-hour weather (disentangling
them would require fitting calendar + weather and calendar + lagged counts separately; while Section
3.3 shows the three lagged counts are the last features retained under strong L1 penalties, that is not
a separate ablation). Second, this is a validation diagnostic (`2012-05-01` – `2012-07-31`) kept
distinct from final-test evaluation (`2012-08-01` – `2012-12-31`), where only the five full-protocol
models are scored. Third, lower validation MAE reflects predictive association on this dataset, not a
causal effect of earlier counts or weather on subsequent rentals.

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
bin `[609, ∞)`, which rises ninefold (9.02×) from 1.01% (117 training hours — about the top 1%, since
the bin starts at the training 99th percentile `609.0`) to 9.15% (202 validation hours).

### Relation to validation performance and limits of TV

This upward shift puts three validation results from earlier sections in context. Calendar-only Ridge
includes the 12 `month=*` indicators so it can follow seasonal differences already present in training
(May–July 2011), but with no year predictor and no history inputs it cannot follow a level shift that
the training calendar cells did not contain; *interpretation:* this upward shift helps explain why both
the seasonal baseline (validation MAE 123.8847) and calendar-only Ridge (115.1690, Section 3.4) lag
behind a validation period where nearly half of all hours are at or above 243.6 rentals and 9.15% are
at or above the training 99th percentile (`609`). By contrast, full-input Ridge (50.2284), Bayesian
(50.2302), and Lasso (50.2313) receive updated lagged counts during replay and adapt to the higher
demand level without refitting. *Hypothesis:* placing 9.15% of validation hours at or above the
training 99th percentile also widens absolute count fluctuations — consistent with Bayesian validation
unclipped residual variance (`ddof = 0`, `scripts/report_diagnostics.py`) rising to 2.255× the training
$\sigma^2$ estimate (Section 3.2) — and pushes Poisson's log-link linear predictor beyond its training
range (validation MAE 83.9609).

A high TV distance alone does not establish a cause or prove model failure. The training period covers
16 months spanning two winters (`Jan 2011` – `Apr 2012`), whereas validation covers three summer
months (`May` – `Jul 2012`), so seasonal mix and possible growth between 2011 and 2012 are confounded
inside $\text{TV} = 0.2846$. Whether any model degrades under the shift has to be assessed from
forecast errors and residual diagnostics (Sections 3.1–3.2 and 3.6), not from TV by itself.

## 3.6 Largest errors and hourly residuals

The error diagnostics use the validation-selected default model — Ridge regression (`alpha = 0.01`),
not a model chosen on test scores — over all 3,632 observed test hours (`2012-08-01` – `2012-12-31`).
Individual error rows are read from `artifacts/predictions.csv` (**Inspect model behaviour → Largest
errors**), and the 24 hourly residual means are read from `artifacts/metrics_residuals_by_hour.csv`
(**Inspect model behaviour → Residuals by hour**).

### Ten largest absolute test errors

Table 3.6 lists the ten largest absolute errors of Ridge on the test period, ordered by descending
absolute error with ties broken by earlier timestamp.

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

*Table 3.6 — Ten largest absolute test errors of the default model (Ridge, `alpha = 0.01`). Source:
`artifacts/predictions.csv`; same table with per-row input details in **Inspect model behaviour →
Largest errors**.*

All ten misses exceed 304 rentals/hour (304.56 to 413.80, more than six times Ridge's overall test MAE
of 48.96), and all ten fall at 08:00–09:00 or 16:00–19:00 (`08:00` four times, `09:00` once, `16:00`
once, `17:00` three times, `19:00` once). Eight are on working days, and the two non-working-day cases
(`2012-09-08 16:00` Saturday and `2012-10-07 17:00` Sunday, both `workingday = 0` in
`artifacts/inputs.csv`) are both over-predictions. None occur overnight or at midday. Signs are mixed —
six over-predictions and four under-predictions — and both directions occur at the same clock hour. At
`08:00`, three cases under-predict by +331.69 to +347.22 rentals while `2012-10-02 08:00` over-predicts
by −413.80; at `17:00`, `2012-09-25` under-predicts by +390.81 while `2012-10-07` and `2012-10-19`
over-predict by −328.21 and −313.33. Three individual cases from this table are examined with their
full input rows from `artifacts/inputs.csv` in Chapter 4.

### Mean signed residuals by hour of day

To separate isolated misses from repeated hourly bias, Figure 3.6 plots the mean signed test residual
$\bar{r}_h = \frac{1}{n_h}\sum_{i:\text{hour}(t_i)=h}(y_i - \hat{y}_i)$ for each hour $h = 0, \dots, 23$
($n_h = 148\text{–}152$ observed test hours per bin; no hour is empty). Positive values indicate
average under-prediction and negative values indicate average over-prediction.

![Mean signed test residual by hour of day for the default Ridge model](figures/residuals_by_hour.png)

*Figure 3.6 — Mean signed test residual ($\text{actual} - \text{forecast}$) by target hour for Ridge
(`alpha = 0.01`, test period `2012-08-01` – `2012-12-31`, $n = 148\text{–}152$ per hour). Source:
`artifacts/metrics_residuals_by_hour.csv`; same chart and table in **Inspect model behaviour →
Residuals by hour**.*

Although the overall mean signed residual across all 3,632 test hours is small (+2.90 rentals/hour),
the hourly averages follow a clear diurnal wave tied to commute transitions. Overnight (`00:00`–`04:00`)
and early afternoon (`13:00`–`14:00`) stay within $\pm 5.2$ rentals/hour of zero. During demand
ramp-up hours, Ridge under-predicts on average: `07:00` (+50.08, $n=151$), `08:00` (+45.86, $n=151$),
`17:00` (+36.34, $n=152$), `16:00` (+22.16, $n=152$), and `06:00` (+20.78, $n=151$), with a smaller
midday rise at `11:00` (+16.09) and `12:00` (+19.60). Immediately after both peaks, the bias flips to
over-prediction: `09:00` (−45.39, $n=151$), `19:00` (−34.31, $n=152$), `20:00` (−21.89, $n=152$), and
`18:00` (−19.22, $n=152$).

Because $\bar{r}_h$ is a signed average, opposite-sign misses cancel inside each hour. Comparing
$\bar{r}_h$ with per-hour MAE computed from `artifacts/predictions.csv` (`python scripts/report_diagnostics.py`)
shows how large the cancelled errors are: at `17:00`, the signed mean is +36.34 while hourly MAE is
141.23; at `09:00`, the signed mean is −45.39 while MAE is 122.33; at `07:00` and `08:00`, signed
means are +50.08 and +45.86 while MAE reaches 109.99 and 109.49; and at `18:00`, a signed mean of
−19.22 sits beneath an hourly MAE of 60.80.

*Hypothesis:* Ridge encodes `hour` and `workingday` additively without `hour × workingday` interaction
terms (Section 2.3), so each `hour=*` coefficient averages over two distinct daily shapes seen in
`artifacts/models/baseline_table.csv`: working-day training means peak at 392.00 (08:00) and 428.13
(17:00), whereas non-working-day training means are only 83.05 at 08:00 and 268.74 at 17:00, peaking
instead at 305.19 at 13:00. That additive compromise would naturally under-predict sharp working-day
ramp-ups (`07:00`, `08:00`, `17:00`) and over-predict the steep drop-offs immediately after (`09:00`,
`18:00`–`19:00`), while over-predicting non-working-day afternoon hours (as in the two weekend cases
above). This pattern was found on test residuals; Chapter 4 proposes `hour × workingday` interactions
and describes how a validation exercise would test them while keeping the submitted model unchanged.
