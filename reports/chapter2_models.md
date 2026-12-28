<!--
Source of report chapter 2, modeling part (task 7.2, sections 2.4–2.6).
Owner: Doron (taken from Ariel by agreement on 2026-11-26).
Continues sections 2.1–2.3 in reports/chapter2_data_and_modelling.md (which points to this file at
the end of 2.3); scripts/build_report.py joins them in sequence when assembling reports/report.pdf.
Readability pass on 2026-11-28 (shorter sentences, rounded numbers in running text, tables unchanged), approved in
advance by Doron and Or by phone, for their review in the PR; it includes the three edits of Doron's review-polish
PR to this file.
Every number comes from artifacts/config.json, artifacts/validation_results.csv,
artifacts/predictions.csv, artifacts/inputs.csv, artifacts/models/baseline_table.csv,
artifacts/models/preprocessing.json, artifacts/models/bayesian_posterior_mean.csv and
artifacts/models/bayesian_posterior_cov.csv (secondary summaries reproduced by
`python scripts/report_diagnostics.py`).
-->

## 2.4 The five models

All five models are fitted only on the 11,539 observed training hours (2011-01-01 00:00 to 2012-04-30 23:00), in
`models.py`. The four regression models receive the same frozen 59-column input matrix X from
`features.Preprocessor` (Section 2.3); the seasonal baseline uses only the target hour's (hour, workingday) pair.
Point forecasts are never rounded before scoring.

### Seasonal baseline (`models.SeasonalBaseline`)

The baseline groups the training hours by (hour, workingday) and saves the mean count and the group size for each
pair (`artifacts/models/baseline_table.csv`). All 48 pairs occur in training, with 145–154 hours per non-working-day
hour and 305–332 per working-day hour. For example, 08:00 on a working day has mean 392.00 (330 hours), and 08:00 on
other days 83.05 (154 hours). A pair never seen in training would fall back to the overall training mean, 154.44
(11,539 hours). The table stays fixed through validation and test. The forecast is a point value only
(`raw_mean = point`); with no predictive distribution, its interval fields are empty in
`artifacts/predictions.csv` and shown as **Unavailable** in the app.

### Ridge and Lasso regression (`models.RidgeModel`, `models.LassoModel`)

Both predict a raw mean μ̂ = b + xᵀw from the 59 inputs x, with an unpenalised intercept b and weights w:

- **Ridge** adds an L2 penalty λ Σ wⱼ² (`sklearn.linear_model.Ridge(alpha=...)`), which shrinks correlated weights
  smoothly without setting them to zero.
- **Lasso** adds an L1 penalty λ Σ |wⱼ| (`sklearn.linear_model.Lasso(alpha=..., max_iter=100_000)`), which can set
  weights to zero (counted with tolerance |wⱼ| ≤ 10⁻¹⁰, intercept excluded, in Section 3.3).

scikit-learn scales the data-fit term differently in `Ridge` and `Lasso`, so the same numeric `alpha` does not mean
the same amount of regularisation in the two. A negative raw forecast is clipped to zero for display and for MAE
and RMSE, ŷ = max(0, μ̂), and the unclipped `raw_mean` is kept in the exports. Neither model gives intervals
(**Unavailable**).

The 59 inputs contain exact linear dependencies (`docs/outputs.md`): each one-hot block (`hour`, `weekday`,
`month`) sums to 1, as the intercept does; `workingday + holiday` equals `weekday=1` + … + `weekday=5`; and the four
`previous_hour_*__missing` flags are identical. Penalised forecasts are still unique, but a single weight inside such
a group cannot be identified, and no weight should be read as a causal effect.

### Poisson count forecast (`models.PoissonModel`)

Poisson regression fits a log-linear mean with an L2 penalty
(`sklearn.linear_model.PoissonRegressor(alpha=..., solver="newton-cholesky", tol=1e-10, max_iter=10_000)`). With
α > 0 the objective is strictly convex, so it has a single minimum. This solver converges to it instead of stopping
short: refitting the real training rows in reverse order must change no validation forecast by 1e-8 or more
(`test_poisson_fit_does_not_depend_on_the_row_order_on_the_real_data`).

$$\mu(x) = \exp(b + x^\top w) > 0, \qquad \Pr[Y = k \mid x] = \frac{\exp(-\mu)\,\mu^k}{k!}, \quad k = 0, 1, 2, \dots$$

The unrounded mean μ(x) is both the point forecast (`raw_mean = point`) and the parameter of the count law, which
assumes Var(Y | x) = μ(x). The 80% and 95% intervals are central discrete quantiles (`scipy.stats.poisson.ppf` at
0.10/0.90 and 0.025/0.975), with integer endpoints, and treat the fitted μ as fixed, without coefficient
uncertainty. The probability score is the mean negative log-probability −log Pr(Y = y | μ),
`-scipy.stats.poisson.logpmf(y, mu)` (Section 3.2).

### Bayesian linear regression (`models.BayesianLinearRegression`)

The Bayesian model adds a column of ones to the 59-column matrix, giving the design matrix Φ = [1, X] of size
11,539 × 60 and 60 coefficients β, intercept first. It puts a zero-mean Gaussian prior with precision α > 0 on all
60 coefficients, the intercept included (this α is not the scikit-learn `alpha` of Ridge and Lasso), and assumes
independent Gaussian noise with variance σ² > 0:

$$\beta \sim \mathcal{N}(0, \alpha^{-1} I_d), \qquad y \mid \beta \sim \mathcal{N}(\Phi \beta, \sigma^2 I_n).$$

For fixed α and σ² the posterior is β | y ~ N(m, S). `models.bayesian_posterior` computes it by solving the linear
systems

$$A = \alpha I_d + \frac{\Phi^\top \Phi}{\sigma^2}, \qquad A m = \frac{\Phi^\top y}{\sigma^2}, \qquad A S = I_d$$

with `np.linalg.solve`, then symmetrises S as (S + Sᵀ)/2; no inverse is formed. For a new input φ = (1, x),
`models.bayesian_predictive` gives

$$Y \mid \phi, y \sim \mathcal{N}(\mu_*, v_*), \qquad \mu_* = \phi^\top m, \qquad v_* = \sigma^2 + \phi^\top S \phi,$$

which adds the observation noise σ² to the coefficient uncertainty φᵀSφ of that input. The scored forecast is
clipped at zero, max(0, μ*). The 80% and 95% intervals, μ* ± 1.28155√v* and μ* ± 1.95996√v*, use the **unclipped**
μ* and keep negative lower endpoints in the exports, the app and the coverage audit. This is a Gaussian
approximation of non-negative counts; Sections 3.2 and 4.3 assess what it costs.

## 2.5 Hyperparameter search and the default model

Every candidate was fitted on the 11,539 training hours and scored by MAE, with the same zero clipping, on the
same 2,208 validation hours (2012-05-01 to 2012-07-31; `artifacts/validation_results.csv`,
`experiment = model_selection`).

### Candidate grids and the Bayesian noise variance (Decision 1)

- **Seasonal baseline:** no settings.
- **Ridge:** five penalties, α ∈ {0.01, 0.1, 1, 10, 100}.
- **Lasso:** seven penalties, α ∈ {0.001, 0.01, 0.1, 0.5, 1, 5, 10}, also used in the experiment of Section 3.3.
- **Poisson:** five penalties, α ∈ {10⁻⁵, 10⁻⁴, 10⁻³, 10⁻², 0.1}.
- **Bayesian:** five prior precisions, α ∈ {0.0001, 0.001, 0.01, 0.1, 1}, with the **noise variance σ² estimated
  on training data only** (Decision 1, revised 2026-11-19; `PROJECT_PLAN.md` §7, `ai_log.md` entry 8).
  `train_evaluate.estimate_sigma2_base` fits a Ridge with a fixed α = 1 (not the validation-selected one) on the
  training hours and takes the variance of its residuals (`ddof = 0`): σ² = **2,349.132948**.

*Why σ² is estimated rather than searched by MAE.* In the posterior mean, m = (ασ²I + ΦᵀΦ)⁻¹Φᵀy, the two parameters
appear only as the product ασ². Validation MAE therefore cannot tell σ² apart from α. An earlier version searched
σ² ∈ {0.5, 1, 2} × base by MAE: the candidates differed by only 0.028 (50.238 vs 50.266), the smallest was chosen,
and validation 80% coverage fell from 71.2% to 59.8% (`ai_log.md` entry 8). Following PDF p.11 §3 ("Choose
candidate α/noise configurations or estimate their values from training data"), we estimate σ² on training and
search only α on validation. The small α values are included because the prior also pulls the intercept toward
zero.

*How the change was found.* The problem was noticed when the first full run was reviewed, after it had already
printed its test coverage (61.54% at 80%, 74.56% at 95%; `ai_log.md` entry 8). In the same revision (`commit d968a4d`,
PR #75, 2026-11-19), because every regularised family had also selected the smallest penalty in its initial grid on
validation, all four penalty grids were extended downward by one decade (`Ridge` 0.1 → 0.01, `Lasso` 0.01 → 0.001,
`Poisson` 10⁻⁴ → 10⁻⁵, `Bayesian` 0.001 → 0.0001) to check that validation MAE was flat at that boundary (`Ridge` 0.01
vs 0.1: 50.2284 vs 50.2291). Both changes rest on validation arguments and were fixed before the **second** test run;
however, because the same 3,632 test hours had already been scored in the original run, they cannot independently
confirm the revised settings. We therefore report the two runs separately below and label the revised test run as
**exploratory** until it can be tested on unseen hours.

| Bayesian 95% intervals (test, 3,632 h) | Counts covered | Coverage | Mean width (rentals) | Status |
| --- | ---: | ---: | ---: | --- |
| Original rule (`alpha=0.001`, σ² = 0.5 × base) | 2,708 / 3,632 | 74.56% | 134.72 | Original test run |
| Revised rule (`alpha=0.0001`, σ² = base) | 3,038 / 3,632 | 83.65% | 190.52 | Exploratory (revised run) |

*Table 2.5b — Separate test results for the original Bayesian selection rule and the revised rule (2012-08-01 –
2012-12-31; `python scripts/revision_diagnostics.py`). The revised 95% intervals covered 330 more counts, but were
also 55.80 rentals wider on average (at 80%: 2,235 → 2,626 covered, 61.54% → 72.30%, width 88.09 → 124.58).*

Extending the four penalty grids in `commit d968a4d` barely moved point test MAE (`python scripts/revision_diagnostics.py`):
Ridge (`α = 0.1 → 0.01`) moved from 48.9561 to 48.9555, Lasso (`0.01 → 0.001`) from 49.0157 to 48.9612, Poisson
(`10⁻⁴ → 10⁻⁵`, exact Newton solver) from 86.6325 to 86.6303, and Bayesian (`0.001, 0.5σ² → 0.0001, σ²`) from
48.9628 to 48.9569. The seasonal baseline (115.8183) and the ranking of all five models did not change.

### Validation selection, tie rule and frozen default

Each family keeps its configuration with the lowest validation MAE, and the lowest of the five becomes the
dashboard's default. Ties are broken by the fixed order `[baseline, ridge, lasso, poisson, bayesian]`, then by the
smaller penalty (Bayesian: smaller α, then smaller σ²; `artifacts/config.json → tie_break_rule`).

| Model | Candidate count | Selected setting | Validation MAE (2,208 h) | Validation rank | Test MAE (3,632 h) |
| --- | ---: | --- | ---: | :---: | ---: |
| Seasonal baseline | 1 | `—` | 123.8847 | 5 | 115.8183 |
| **Ridge regression (default ★)** | 5 | `alpha=0.01` | **50.2284** | **1** | **48.9555** |
| Lasso regression | 7 | `alpha=0.001` | 50.2313 | 3 | 48.9612 |
| Poisson count forecast | 5 | `alpha=1e-05` | 83.9609 | 4 | 86.6303 |
| Bayesian linear regression | 5 | `alpha=0.0001, sigma2=2349.1329` | 50.2302 | 2 | 48.9569 |

*Table 2.5 — Selected configuration and validation MAE per family (2012-05-01 – 2012-07-31), with the revised test MAE
(2012-08-01 – 2012-12-31, exploratory) for reference. The revised settings were frozen in `artifacts/config.json`
before the second test run (see Table 2.5b for the separate original run). Sources: `artifacts/validation_results.csv`,
`artifacts/config.json`, `artifacts/metrics.csv`; shown in **Compare models → 1 · Model selection on validation, then
the full test period**.*

**Ridge (α = 0.01) is the default** because it has the lowest validation MAE, 50.2284, ahead of Bayesian by 0.0018
and Lasso by 0.0029. These margins are far too small to matter for point accuracy: on validation the three linear
models are practically equivalent, and Ridge wins under the fixed rule.

**Every selected penalty is the smallest one tested** (Ridge 0.01, Lasso 0.001, Poisson 10⁻⁵, Bayesian 10⁻⁴).
Validation MAE is nearly flat at that end of each grid: the two smallest values differ by 0.0007 for Ridge, 0.0283
for Lasso, 0.0019 for Poisson and 0.0169 for Bayesian (`artifacts/validation_results.csv`). Smaller penalties were
measured later, on validation only (`python scripts/penalty_sensitivity.py`: Ridge down to 10⁻⁵, Lasso 10⁻⁴, Poisson
10⁻⁷, Bayesian 10⁻⁶). They would lower the validation MAE by at most 0.0001, 0.0027, 0.0002 and 0.0019, and Ridge
(50.2283) would still be the lowest. After the one-time revision of `commit d968a4d` was frozen and regenerated, no
further setting was changed when this later sensitivity check was run.

The five models and the `Preprocessor` were written to `artifacts/models/` and the frozen selection to
`artifacts/config.json`, and all were reloaded before the test replay. On the real `hour.csv`,
`test_test_period_changes_do_not_alter_frozen_parameters` (`checks/test_leakage_and_missing.py`) shows that changing
test counts and weather leaves every frozen parameter and choice unchanged; the synthetic
`test_changing_test_outcomes_does_not_change_any_choice` (`checks/test_pipeline.py`) checks the same. On test the
ranking stayed the same: Ridge 48.9555, Bayesian 48.9569, Lasso 48.9612 (Section 3.1).

## 2.6 Worked Bayesian forecast on an actual input (`2012-08-01 08:00`)

For 2012-08-01 08:00 the Bayesian model forecasts 664.37 with predictive variance 2,365.02, almost all of it
observation noise. The calculation below is rebuilt from the saved files
(`artifacts/models/bayesian_posterior_mean.csv`, `bayesian_posterior_cov.csv`, `preprocessing.json`,
`artifacts/inputs.csv`) and matches `artifacts/predictions.csv` and the **Forecast one hour** screen.

The hour is a working Wednesday in August, the PDF p.15 example. All seven history inputs are observed: 487 at
07:00, 760 a day earlier, 788 a week earlier, a 24-hour mean of 300.4167, and the 07:00 weather (temp 0.64, hum
0.83, wind speed 0.1343). After adding the intercept, encoding `hour=08`, `weekday=3` and `month=08`, keeping
`workingday = 1`, and standardising each history input as (x − training mean) / training standard deviation, 12 of
the 60 entries of φ are non-zero:

| Term in $\phi$ | Raw / source value | Transformed $\phi_j$ | Posterior mean $m_j$ | Posterior SD $\sqrt{S_{jj}}$ | Contribution $\phi_j m_j$ |
| --- | --- | ---: | ---: | ---: | ---: |
| `(intercept)` | constant 1 | +1.0000 | +107.1165 | 54.2357 | +107.1165 |
| `hour=08` | hour 8 | +1.0000 | +88.2457 | 20.2488 | +88.2457 |
| `weekday=3` | Wednesday | +1.0000 | +7.4324 | 40.2364 | +7.4324 |
| `month=08` | August | +1.0000 | −3.5592 | 28.0809 | −3.5592 |
| `workingday` | 1 | +1.0000 | +24.8479 | 51.0989 | +24.8479 |
| `previous_hour_count` | 487 (`07:00`) | +2.2691 | +87.0305 | 0.9169 | +197.4779 |
| `previous_day_count` | 760 (`t − 24h`) | +4.1486 | +17.4148 | 0.8557 | +72.2475 |
| `previous_week_count` | 788 (`t − 168h`) | +4.4077 | +38.8973 | 0.8558 | +171.4480 |
| `previous_24_hour_mean` | 300.4167 | +2.5873 | −2.3359 | 0.6382 | −6.0438 |
| `previous_hour_temp` | 0.64 (`07:00`) | +0.9389 | +11.6170 | 1.0914 | +10.9077 |
| `previous_hour_hum` | 0.83 (`07:00`) | +1.0244 | −7.5143 | 0.5634 | −7.6975 |
| `previous_hour_windspeed` | 0.1343 (`07:00`) | −0.4996 | −3.8890 | 0.4947 | +1.9431 |
| **Total $\mu_* = \phi^\top m$** | — | — | — | — | **664.3661** |

*Table 2.6 — The non-zero terms of φᵀm for 2012-08-01 08:00, from `artifacts/models/preprocessing.json` and
`artifacts/models/bayesian_posterior_mean.csv`. The sum, 664.366097, equals `raw_mean` and `point` in
`artifacts/predictions.csv` to machine precision.*

### Predictive variance and intervals

With the saved 60 × 60 posterior covariance S (`artifacts/models/bayesian_posterior_cov.csv`) and the training
noise variance:

1. **Observation noise:** σ² = **2,349.13**, 99.33% of the predictive variance.
2. **Coefficient uncertainty:** φᵀSφ = **15.89**, 0.67% (a standard deviation of about 3.99). The calendar and
   intercept coefficients have large marginal standard deviations (20.25 to 54.24) because of the exact
   collinearity, but their negative covariances in S cancel along φ, so with 11,539 training hours the total
   coefficient uncertainty stays small.
3. **Total:**
   $$v_* = \sigma^2 + \phi^\top S \phi = 2{,}349.1329 + 15.8909 = \mathbf{2{,}365.0239}, \qquad \sqrt{v_*} = \mathbf{48.6315}\text{ rentals/hour}.$$
4. **Intervals** around the unclipped μ* = 664.3661 (the values in parentheses use the exact normal quantiles of
   `scipy.stats.norm.ppf`, not the rounded z shown):
   - **80%:** 664.3661 ± 1.28155 × 48.6315 = **[602.04, 726.69]** (`[602.0423, 726.6899]`);
   - **95%:** 664.3661 ± 1.95996 × 48.6315 = **[569.05, 759.68]** (`[569.0501, 759.6821]`).

The recorded count, revealed afterwards, is **681** (signed error +16.63), inside both intervals.

### Do the Gaussian assumptions match the test results?

Only partly. Over the whole test period the intervals cover 72.30% of hours at 80% and 83.65% at 95%, because the
residual variance after training (5,387.59, `python scripts/report_diagnostics.py`) is 2.29 times the training σ².
And since σ² dominates v*, the width is almost the same at every hour (124.54–124.67 at 80%), which over-covers at
night and under-covers at the commute peaks (Section 3.2). Section 4.2 proposes a noise variance per hour group as a
validation exercise.
