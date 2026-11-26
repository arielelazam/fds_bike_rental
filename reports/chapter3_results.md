<!--
DRAFT of report chapter 3 (task 7.3).
Owners (reports/OUTLINE.md): Ariel (3.1–3.2, proposed), Doron (3.3–3.4), Or (3.5–3.6, proposed).
Every number in 3.3 comes from artifacts/validation_results.csv, artifacts/lasso_path.csv,
artifacts/config.json, artifacts/data_audit.csv and artifacts/models/preprocessing.json.
-->

# 3. Results

## 3.1 Five-model point errors and validation vs. test ranking

*[Ariel (proposed): five-model MAE/RMSE against the seasonal baseline, MAE vs. RMSE, validation selection vs. test ranking. Sources: `artifacts/metrics.csv`, `artifacts/validation_results.csv`, `artifacts/predictions.csv`; **Compare models**.]*

## 3.2 Poisson probability score and interval coverage

*[Ariel (proposed): Poisson mean negative log probability, 80%/95% coverage and mean width overall, by hour and by `workingday` for Poisson and Bayesian models, read against each model's variance assumption. Sources: `artifacts/metrics.csv`, `artifacts/metrics_coverage.csv`; **Compare models → Poisson probability score** and **Inspect model behaviour → Interval coverage**.]*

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

*[Doron: in progress.]*

## 3.5 Training vs. validation count distribution (total variation distance)

*[Or (proposed): training-fitted histogram bins, TV = 0.2846, ranges that shifted most and relation to validation performance. Source: `artifacts/count_distribution.csv`; **Data overview → 3 · Count distribution**.]*

## 3.6 Largest errors and hourly residuals

*[Or (proposed): pattern of the ten largest test errors and mean signed residuals by hour for the default model (Ridge); three individual cases analysed in Chapter 4. Sources: `artifacts/predictions.csv`, `artifacts/metrics_residuals_by_hour.csv`; **Inspect model behaviour → Largest errors** and **Residuals by hour**.]*
