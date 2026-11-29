<!--
DRAFT of report chapter 2, modeling part (task 7.2, sections 2.4–2.6).
Owner: Doron (taken from Ariel by agreement on 2026-11-26).
Continues sections 2.1–2.3 in reports/chapter2_data_and_modelling.md (which points to this file at
the end of 2.3); include in sequence when assembling reports/report.pdf.
Every number comes from artifacts/config.json, artifacts/validation_results.csv,
artifacts/predictions.csv, artifacts/inputs.csv, artifacts/models/baseline_table.csv,
artifacts/models/preprocessing.json, artifacts/models/bayesian_posterior_mean.csv and
artifacts/models/bayesian_posterior_cov.csv (secondary summaries reproduced by
`python scripts/report_diagnostics.py`).
-->

## 2.4 The five models

All five models are fitted strictly on the 11,539 observed training hours (`2011-01-01 00:00` –
`2012-04-30 23:00`) in `models.py`. The four regression models receive the exact same frozen
59-column transformed input matrix $X$ from `features.Preprocessor` (Section 2.3), while the seasonal
baseline uses only the target hour's `(hour, workingday)` lookup key. Point predictions are never
rounded before scoring.

### Seasonal baseline (`models.SeasonalBaseline`)

The reference model groups training observations by `(hour, workingday)` and records the sample mean
and group size $n$ for each pair (`artifacts/models/baseline_table.csv`). All 48 pairs appear in
training, with $n = 145\text{–}154$ training hours per weekend/holiday hour (`workingday = 0`) and
$n = 305\text{–}332$ hours per working-day hour (`workingday = 1`) — for instance, `(08:00, workingday=1)`
has mean `392.0030` ($n = 330$) while `(08:00, workingday=0)` has mean `83.0519` ($n = 154$). If a
pair were ever unseen during training, prediction falls back to the overall training mean
`154.4400` ($n = 11{,}539$). The lookup table stays fixed throughout validation and test replay. The
baseline produces an unrounded point forecast only (`raw_mean = point`); it has no predictive
distribution, so interval fields are left empty in `artifacts/predictions.csv` and displayed as
**Unavailable** in the app.

### Ridge and Lasso regression (`models.RidgeModel`, `models.LassoModel`)

Both linear models predict a raw mean $\hat{\mu} = b + x^\top w$ from the 59 transformed predictors
$x$, where $b$ is an unpenalised intercept and $w \in \mathbb{R}^{59}$ are the feature weights:

- **Ridge** adds an L2 penalty $\lambda \sum_{j=1}^{59} w_j^2$ (`sklearn.linear_model.Ridge(alpha=...)`),
  shrinking correlated weights smoothly without setting them to zero.
- **Lasso** adds an L1 penalty $\lambda \sum_{j=1}^{59} |w_j|$ (`sklearn.linear_model.Lasso(alpha=..., max_iter=100_000)`),
  which can set weights to zero (assessed at tolerance $|w_j| \le 10^{-10}$, intercept excluded, in
  Section 3.3).

Because scikit-learn scales the data-fit term differently in `Ridge` and `Lasso`, equal numeric values
of `alpha` do not represent equal regularisation strength across the two methods. For both models,
negative raw predictions are clipped to zero for display and MAE/RMSE scoring
($\hat{y} = \max(0, \hat{\mu})$), while the unclipped `raw_mean` is preserved in exports. Neither model
provides prediction intervals (**Unavailable**).

As documented in `docs/outputs.md`, the required 59-column input set contains exact linear
dependencies: each one-hot block (`hour`, `weekday`, `month`) sums to 1 like the intercept,
`workingday + holiday` equals the sum of `weekday=1` through `weekday=5`, and the four
`previous_hour_*__missing` flags are identical columns. Penalised predictions remain unique and
unaffected, but individual weights within a collinear block are not identifiable on their own and
should not be interpreted as causal effects.

### Poisson count forecast (`models.PoissonModel`)

To model non-negative integer counts with a count distribution, Poisson regression fits a log-linear
mean with an L2 penalty (`sklearn.linear_model.PoissonRegressor(alpha=..., solver="newton-cholesky", tol=1e-10, max_iter=10_000)`;
with $\alpha > 0$ the objective is strictly convex, and this solver reaches its single minimiser, so the
fit does not depend on the machine's floating-point summation order):

$$\mu(x) = \exp(b + x^\top w) > 0, \qquad \Pr[Y = k \mid x] = \frac{\exp(-\mu)\,\mu^k}{k!}, \quad k = 0, 1, 2, \dots$$

The unrounded positive mean $\mu(x)$ serves as both the point forecast (`raw_mean = point`) and the
parameter of the predictive count law, which assumes $\text{Var}(Y \mid x) = \mu(x)$. Central 80% and
95% prediction intervals are computed from discrete quantiles (`scipy.stats.poisson.ppf` at
0.10/0.90 and 0.025/0.975), giving integer endpoints while treating the fitted $\mu$ as fixed (no
coefficient uncertainty). Probabilistic accuracy is scored separately via the mean discrete negative
log-probability $-\log \Pr(Y = y \mid \mu)$ using `-scipy.stats.poisson.logpmf(y, mu)` (Section 3.2).

### Bayesian linear regression (`models.BayesianLinearRegression`)

Bayesian linear regression prepends a column of ones to the shared 59-column matrix, giving design
matrix $\Phi = [1, X]$ of shape $n \times d = 11{,}539 \times 60$ and coefficient vector
$\beta \in \mathbb{R}^{60}$ (intercept first). It places a zero-mean isotropic Gaussian prior on all
60 coefficients — including the intercept — with prior precision $\alpha > 0$ (distinct from the
scikit-learn `alpha` penalty in Ridge/Lasso) and assumes independent homoscedastic Gaussian noise
with variance $\sigma^2 > 0$:

$$\beta \sim \mathcal{N}(0, \alpha^{-1} I_d), \qquad y \mid \beta \sim \mathcal{N}(\Phi \beta, \sigma^2 I_n).$$

Given training data $(\Phi, y)$ and fixed $(\alpha, \sigma^2)$, the exact conjugate posterior is
$\beta \mid y \sim \mathcal{N}(m, S)$, computed in `models.bayesian_posterior` by solving the linear
systems

$$A = \alpha I_d + \frac{\Phi^\top \Phi}{\sigma^2}, \qquad A m = \frac{\Phi^\top y}{\sigma^2}, \qquad A S = I_d$$

with `np.linalg.solve` (plus symmetrisation $(S + S^\top)/2$) rather than forming an explicit matrix
inverse. For a new transformed row $\phi = (1, x)$, `models.bayesian_predictive` gives the posterior
predictive distribution

$$Y \mid \phi, y \sim \mathcal{N}(\mu_*, v_*), \qquad \mu_* = \phi^\top m, \qquad v_* = \sigma^2 + \phi^\top S \phi,$$

combining observation-noise variance $\sigma^2$ with input-specific coefficient uncertainty
$\phi^\top S \phi$. The scored point forecast is clipped at zero ($\max(0, \mu_*)$), while the central
80% and 95% intervals ($\mu_* \pm 1.28155\sqrt{v_*}$ and $\mu_* \pm 1.95996\sqrt{v_*}$) use the
**unclipped** raw mean $\mu_*$ and retain negative lower endpoints unchanged in exports, the app, and
the coverage audit. This is explicitly a continuous Gaussian approximation to non-negative counts; its
consequences are evaluated in Sections 3.2 and 4.3.

## 2.5 Hyperparameter search and the default model

All candidate configurations were fitted on the 11,539 training hours and scored on the same 2,208
observed validation hours (`2012-05-01 00:00` – `2012-07-31 23:00`) using validation MAE with the
zero-clipping rule applied consistently (`artifacts/validation_results.csv`, `experiment = model_selection`).

### Candidate grids and Bayesian $\sigma^2$ estimation (Decision 1)

- **Seasonal baseline:** no hyperparameters (`{}`).
- **Ridge:** five penalties $\alpha \in \{0.01, 0.1, 1.0, 10.0, 100.0\}$.
- **Lasso:** seven penalties $\alpha \in \{0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0\}$ (also used in the
  Section 3.3 regularisation experiment).
- **Poisson:** five penalties $\alpha \in \{10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 0.1\}$.
- **Bayesian linear regression:** prior precision $\alpha \in \{0.0001, 0.001, 0.01, 0.1, 1.0\}$ (five
  candidates), with **observation-noise variance $\sigma^2$ estimated from training data only**
  (Decision 1, revised 2026-11-19; `PROJECT_PLAN.md` §7, `ai_log.md` Entry 8). Specifically,
  `train_evaluate.estimate_sigma2_base` fits a Ridge regression on training hours with fixed
  $\alpha = 1.0$ (not the validation-selected Ridge) and takes its training residual variance
  (`ddof = 0`), yielding $\sigma^2 = \mathbf{2{,}349.132948}$.

*Why $\sigma^2$ is estimated on training rather than searched by validation MAE.* In the posterior mean
$m = (\alpha \sigma^2 I + \Phi^\top \Phi)^{-1} \Phi^\top y$, the two parameters enter only through
their product $\alpha \sigma^2$. Validation point MAE therefore cannot identify $\sigma^2$ separately
from $\alpha$. In an earlier trial that searched $\sigma^2 \in \{0.5, 1, 2\} \times \text{base}$ by
validation MAE, the three candidates differed by only 0.028 MAE (50.238 vs. 50.266) and selected
$0.5\times$, collapsing validation 80% coverage from 71.2% to 59.8% (`ai_log.md` Entry 8). Following
PDF p. 11 §3 ("Choose candidate $\alpha$/noise configurations or estimate their values from training
data"), we rejected MAE-based selection of $\sigma^2$, estimated $\sigma^2$ strictly on training, and
searched only $\alpha$ on validation (small $\alpha$ values are included because the prior also shrinks
the intercept toward zero).

*How the change was found.* The earlier procedure was noticed when the first full pipeline run was
reviewed, after that run had already printed its test coverage (61.5% at 80% nominal, 74.6% at 95%;
`ai_log.md` Entry 8). The change rests on the identifiability argument above and was compared on
validation only; no setting was chosen with test values, and the coverage reported in Section 3.2 is
what the revised procedure delivers.

### Validation selection, tie rule, and frozen default

Within each family, the configuration with the lowest validation MAE is kept; across the five winners,
the lowest validation MAE becomes the dashboard's default model. Ties are broken deterministically
(`artifacts/config.json → tie_break_rule`) by fixed model order
`[baseline, ridge, lasso, poisson, bayesian]`, then smaller penalty (for Bayesian: smaller $\alpha$,
then smaller $\sigma^2$).

| Model | Candidate count | Selected setting | Validation MAE (2,208 h) | Validation rank | Test MAE (3,632 h) |
| --- | ---: | --- | ---: | :---: | ---: |
| Seasonal baseline | 1 | `—` | 123.8847 | 5 | 115.8183 |
| **Ridge regression (default ★)** | 5 | `alpha=0.01` | **50.2284** | **1** | **48.9555** |
| Lasso regression | 7 | `alpha=0.001` | 50.2313 | 3 | 48.9612 |
| Poisson count forecast | 5 | `alpha=1e-05` | 83.9609 | 4 | 86.6303 |
| Bayesian linear regression | 5 | `alpha=0.0001, sigma2=2349.1329` | 50.2302 | 2 | 48.9569 |

*Table 2.5 — Selected configuration per model family and validation MAE (2012-05-01 – 2012-07-31),
shown alongside subsequent test MAE (2012-08-01 – 2012-12-31) for reference. All selections and the
default model were frozen in `artifacts/config.json` before any test hour was scored. Sources:
`artifacts/validation_results.csv`, `artifacts/config.json`, `artifacts/metrics.csv`; displayed in
**Compare models → 1 · Model selection on validation, then the full test period**.*

**Ridge (`alpha = 0.01`)** is frozen as the default model because it achieved the lowest validation
MAE (`50.2284`), ahead of Bayesian (`50.2302`, margin `0.0018`) and Lasso (`50.2313`, margin `0.0029`).
These margins are far below any difference that matters for point accuracy: on validation the three
linear models are practically equivalent, and Ridge has the lowest value under the fixed rule.
In every regression family the selected value is the **smallest one tested** (Ridge $\alpha = 0.01$,
Lasso $0.001$, Poisson $10^{-5}$, Bayesian $10^{-4}$). Validation MAE is nearly flat at that end of each
grid: the two smallest values differ by 0.0007 for Ridge, 0.0283 for Lasso, 0.0019 for Poisson and
0.0169 for Bayesian (`artifacts/validation_results.csv`). Smaller values were not tested, so we cannot
say from measurement whether they would score lower; the flat curves suggest that any gain would be
small (*hypothesis*).
All five fitted models and the `Preprocessor` were written to `artifacts/models/`, and the frozen
selection to `artifacts/config.json`; all were reloaded before test replay
(`test_test_period_changes_do_not_alter_frozen_parameters` in `checks/test_leakage_and_missing.py`
confirms on the real `hour.csv` that altering test counts and weather leaves every frozen parameter
and selection unchanged, alongside the synthetic check
`test_changing_test_outcomes_does_not_change_any_choice` in `checks/test_pipeline.py`). On the
subsequent test period, the five-model ranking stayed identical, with Ridge at `48.9555` vs.
Bayesian `48.9569` and Lasso `48.9612` (full test analysis in Section 3.1).

## 2.6 Worked Bayesian forecast on an actual input (`2012-08-01 08:00`)

To illustrate the Bayesian predictive calculation on a real test hour, we trace **`2012-08-01 08:00`**
(Wednesday, working day; the worked example of PDF p. 15) directly from the saved posterior files
`artifacts/models/bayesian_posterior_mean.csv`, `artifacts/models/bayesian_posterior_cov.csv`,
`artifacts/models/preprocessing.json`, and `artifacts/inputs.csv`, and compare with
`artifacts/predictions.csv` (also shown in **Forecast one hour** when Bayesian is selected).

At `2012-08-01 08:00`, all seven historical inputs are observed (no missing flags active):
`previous_hour_count = 487` (`07:00`), `previous_day_count = 760` (`2012-07-31 08:00`),
`previous_week_count = 788` (`2012-07-25 08:00`), `previous_24_hour_mean = 300.4167`,
`previous_hour_temp = 0.64`, `previous_hour_hum = 0.83`, and `previous_hour_windspeed = 0.1343`.
After prepending the intercept `1`, one-hot encoding `hour=08`, `weekday=3`, `month=08`, keeping
`workingday = 1` (`holiday = 0`), and standardising each historical input as
$(x_{\text{raw}} - \bar{x}_{\text{train}}) / s_{\text{train}}$, exactly 12 of the 60 entries of $\phi$
are non-zero:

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

*Table 2.6 — Exact non-zero terms of $\phi^\top m$ for `2012-08-01 08:00` reconstructed from
`artifacts/models/preprocessing.json` and `artifacts/models/bayesian_posterior_mean.csv`. The sum
`664.366097` matches `raw_mean` and `point` in `artifacts/predictions.csv` to machine precision.*

### Predictive variance decomposition and intervals

Using the saved $60 \times 60$ posterior covariance matrix $S$ (`artifacts/models/bayesian_posterior_cov.csv`)
and training noise variance $\sigma^2$:

1. **Observation-noise variance:** $\sigma^2 = \mathbf{2{,}349.1329}$ (rentals/hour)$^2$ — **99.33%**
   of total predictive variance.
2. **Coefficient-uncertainty variance:** $\phi^\top S \phi = \mathbf{15.8909}$ (rentals/hour)$^2$ —
   **0.67%** of total predictive variance (standard deviation $\sqrt{15.8909} \approx 3.99$ rentals/hour).
   Notice that even though individual calendar and intercept coefficients have large marginal posterior
   SDs (`20.25` to `54.24`) because of exact collinearity, their negative off-diagonal covariances in
   $S$ cancel along the linear combination $\phi$, keeping total parameter uncertainty small with
   $n = 11{,}539$ training hours.
3. **Total predictive variance and SD:**
   $$v_* = \sigma^2 + \phi^\top S \phi = 2{,}349.1329 + 15.8909 = \mathbf{2{,}365.0239}, \qquad \sqrt{v_*} = \mathbf{48.6315}\text{ rentals/hour}.$$
4. **Central Gaussian intervals** (around unclipped $\mu_* = 664.3661$; parenthesised endpoints use the
   exact normal quantiles `scipy.stats.norm.ppf` rather than the 5-decimal rounded $z$ shown):
   - **80% interval:** $664.3661 \pm 1.28155 \times 48.6315 = \mathbf{[602.04,\; 726.69]}$ (`[602.0423, 726.6899]`).
   - **95% interval:** $664.3661 \pm 1.95996 \times 48.6315 = \mathbf{[569.05,\; 759.68]}$ (`[569.0501, 759.6821]`).

When revealed, the recorded count is **681** rentals (signed error `+16.63` rentals/hour), which falls
comfortably inside both intervals.

### Do the Gaussian assumptions match test results overall?

While this single hour is well covered, the full test audit (Section 3.2) shows that the homoscedastic
Gaussian assumption does not match hourly bike-rental data uniformly across the day. Overall test
coverage is 72.30% at 80% and 83.65% at 95% because post-training Bayesian unclipped raw-residual
variance (`5,387.59`, `ddof = 0`, reproduced by `python scripts/report_diagnostics.py`) is 2.293× the
training estimate $\sigma^2 = 2{,}349.13$. More importantly, because $\sigma^2$ dominates $v_*$,
interval width stays nearly constant across all 24 hours (`124.54`–`124.67` at 80%), causing
over-coverage overnight (`96.71%`–`100.00%` during 00:00–05:00, with 878 negative lower endpoints at
80% and 1,097 at 95%, `scripts/report_diagnostics.py`) alongside sharp under-coverage during busy
commute transitions (`13.25%` at 09:00 and `17.76%` at 17:00). Section 4.2 proposes heteroscedastic
group-level noise estimation as a validation exercise.
