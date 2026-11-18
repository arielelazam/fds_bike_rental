<!--
DRAFT of report chapter 2 (task 7.2). Owners: Or (2.1–2.3, data and preprocessing), Doron (2.4–2.6, models).
Every number in 2.1–2.3 comes from data.audit / features.build_raw_features on the real hour.csv
(code in PRs #63–#65); re-check them against artifacts/data_audit.csv once the pipeline runs end to end.
-->

# 2. Data and modelling

## 2.1 The data and its audit

The source is `hour.csv` from the UCI Bike Sharing dataset (Capital Bikeshare, Washington D.C., 2011–2012):
17,379 rows, one per recorded hour. `data.load_hourly` combines `dteday` and `hr` into a timestamp that marks
the start of the hour, sorts by it, and removes `instant`, `casual` and `registered` before any other code sees
the data.

`data.audit` compares the recorded timestamps with a continuous hourly calendar for each period and writes
`data_audit.csv`:

| Period | Dates | Calendar hours | Recorded hours | Missing hours |
| --- | --- | ---: | ---: | ---: |
| Training | 2011-01-01 00:00 – 2012-04-30 23:00 | 11,664 | 11,539 | 125 |
| Validation | 2012-05-01 00:00 – 2012-07-31 23:00 | 2,208 | 2,208 | 0 |
| Test | 2012-08-01 00:00 – 2012-12-31 23:00 | 3,672 | 3,632 | 40 |
| All | 2011-01-01 00:00 – 2012-12-31 23:00 | 17,544 | 17,379 | 165 |

**Quality rules.** Two rules are applied, in this order, and every removed row is counted in `data_audit.csv`
with its reason:

1. A row whose `cnt` is missing, negative or not an integer is removed.
2. If a timestamp appears more than once, the first row in file order is kept.

Rule 1 runs first so that a valid row is never discarded in favour of an invalid duplicate. In the UCI file
neither rule removes anything (0 duplicates, 0 invalid counts). Both rules are still tested on synthetic data
(`checks/test_data.py`), because the assignment requires a documented, deterministic rule even when the archive
is clean.

**Missing hours are not zeros.** No row is ever created for a missing hour. It is not forecast, not scored, and
it appears as a gap in every plot. It does, however, matter as *history*: an hour whose previous hour is missing
gets that history input flagged as missing (2.3).

**Where the gaps are.** The 165 missing hours form 75 separate gaps:

| Gap length | Number of gaps |
| --- | ---: |
| 1 hour | 64 |
| 2 hours | 6 |
| 6, 12, 13, 22, 36 hours | 1 each |

Observed facts:
- Single missing hours are concentrated at night: 68 of the 165 missing hours fall at 03:00 or 04:00, and
  49 fall in the 17 hours from 07:00 to 23:00.
- The smallest recorded count in the whole file is 1. No hour is recorded with `cnt = 0`.
- The five longest gaps are 2012-10-29 01:00 – 10-30 12:00 (36 h, test), 2011-01-26 18:00 – 01-27 15:00
  (22 h), 2011-08-27 18:00 – 08-28 06:00 (13 h), 2011-01-18 00:00 – 11:00 (12 h) and 2011-02-22 00:00 – 05:00
  (6 h), all in training except the first.

Hypotheses (not verified from the data):
- Since no recorded hour has zero rentals, the short night gaps are probably hours with no rentals that were
  never written to the file. We still do not treat them as zeros: the data cannot confirm it, and the
  assignment forbids it.
- The three longest gaps coincide with known severe-weather events in Washington: Hurricane Sandy (29–30
  October 2012), the snowstorm of 26 January 2011 and Hurricane Irene (27–28 August 2011). The system may have
  been shut down, or the recording interrupted.

## 2.2 Chronological periods, fixed parameters and rolling history

The periods are strictly chronological and never shuffled. Everything that is *learned* is fitted on training
hours only and then frozen: the imputation medians, the one-hot categories, the scaling means and standard
deviations, the histogram bins and the model weights. Validation hours are used only to choose hyperparameters
and the default model. Test hours are touched only after `artifacts/config.json` has been written.

*History* inputs are different: they are not parameters but observations. For a test hour at 08:00, the
previous hour's count is the recorded count at 07:00 on that same test day. History therefore rolls forward
through validation and test, but it only ever reads hours that ended before the target hour, and it never
changes a frozen parameter.

## 2.3 Inputs, missing history and preprocessing

**Calendar inputs** are known in advance for the target hour: `hour`, `weekday`, `month`, `holiday` and
`workingday`. `weekday` follows the dataset's convention (Sunday = 0 … Saturday = 6). It is derived from the
timestamp and converted from pandas' Monday = 0, and it matches the source column on all 17,379 rows.

**History inputs** are read by exact timestamp lookup, never by row position:

| Input | Source |
| --- | --- |
| `previous_hour_count` | `cnt` at exactly t − 1 h |
| `previous_day_count` | `cnt` at exactly t − 24 h |
| `previous_week_count` | `cnt` at exactly t − 168 h |
| `previous_24_hour_mean` | mean of `cnt` at t − 24 h … t − 1 h; missing unless all 24 hours are recorded |
| `previous_hour_temp`, `_hum`, `_windspeed` | the weather value at exactly t − 1 h |

Example from the specification: on 2011-01-02, 04:00 is recorded (`cnt = 3`), 05:00 is missing and 06:00 is
recorded. For the target 06:00, `previous_hour_count` is *missing*, not 3. Reading the previous row of the file
would silently use a value from two hours earlier.

**How often history is missing** (share of target hours with the input missing):

| Input | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| previous hour (count and weather) | 0.6% (71) | 0% | 0.1% (5) |
| previous day | 1.1% (132) | 0% | 0.8% (28) |
| previous week | 2.3% (265) | 0% | 1.1% (39) |
| previous 24-hour mean | 13.9% (1,604) | 0% | 3.2% (118) |

The 24-hour mean is missing most often because one gap anywhere in the previous 24 hours is enough. Training
also includes the first week of the data, where no week-back history exists at all.

**Preprocessing**, fitted on training hours only (`features.Preprocessor`):

1. *Imputation.* A missing history value is replaced by the median of that input's observed training values
   (for example 117 rentals for `previous_hour_count`, 171.04 for `previous_24_hour_mean`). A separate 0/1 flag
   per input records that the value was missing, so a model can tell an observed value from a filled one.
   A recorded value of 0 would be kept as 0 with its flag off.
2. *Encoding.* `hour`, `weekday` and `month` are one-hot encoded on the categories seen in training, with
   readable names (`hour=08`). A category never seen in training would get all-zero columns.
3. *Scaling.* The seven history inputs are standardised with the training mean and standard deviation, computed
   **after** imputation. A column with zero training spread would be centred only. `holiday`, `workingday` and
   the seven flags stay 0/1.

The result is one matrix with 59 columns in a fixed order, shared by Ridge, Lasso, Poisson and the Bayesian
model. The calendar-only variant used in the history experiment keeps the 45 calendar columns. The fitted
preprocessing is saved with the models and reloaded unchanged by the dashboard.

## 2.4 The five models

*[Doron: model definitions and settings.]*

## 2.5 Hyperparameter search and the default model

*[Doron: validation results, winners per family, tie rule, the chosen default. From `validation_results.csv`
and `artifacts/config.json`.]*

## 2.6 A Bayesian forecast worked by hand

*[Doron: predictive mean and variance, with the variance split into its three components, for one real input
from the trained model.]*
