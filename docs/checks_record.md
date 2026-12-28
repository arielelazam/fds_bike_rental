# Checks record

What was run to check the project, when, by whom, and what came out. Failures and workarounds are recorded as
they happened. Tasks: 6.4 (clean-environment run) and 6.5 (this record, including the manual app check of PDF p.23 §4).

---

## 6.4 Clean-environment run (2026-11-26)

- **Who:** Doron, who did not write the pipeline, following only `README.md`. Pair session at Ariel's machine.
- **Machine:** Windows 11 Pro 10.0.26300, Windows PowerShell 5.1, Python 3.13.5 (from the `py` launcher).
- **Starting point:** a new `git clone` of `main` into an empty folder (`C:\dev\fds_clean_check`), a new `.venv`,
  no `data/raw/hour.csv`.

### Results

| Step | Command | Outcome |
| --- | --- | --- |
| Clone | `git clone https://github.com/arielelazam/fds_bike_rental.git fds_clean_check` | OK |
| Quick start, as written | `python -m pip install -r requirements.txt` … `streamlit run app.py` | **Failed.** `python` was the Microsoft Store alias: it printed `Python` and ran nothing. `streamlit` was not found. See finding 1 |
| Environment | `py -3.13 -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` | Activation **blocked** by the execution policy. Worked after `Set-ExecutionPolicy -Scope Process Bypass`. See finding 2 |
| Install | `python -m pip install -r requirements.txt` | OK, all pinned versions installed |
| Data | `python scripts/download_data.py` | `Saved 17379 rows to …\data\raw\hour.csv` |
| Pipeline | `Measure-Command { python train_evaluate.py --config config.json \| Out-Default }` | `Wrote results to artifacts/ (default model: ridge)`, **7.64 s** (`TotalSeconds : 7.6373364`) |
| Reproducibility | `git diff --ignore-cr-at-eol --stat` in the clean clone, after the first pipeline run | Only `artifacts/metrics.csv` differs, and only in `train_seconds`. Every prediction, metric, coefficient, audit count and frozen choice is identical to the committed files |
| Checks | `python -m pytest checks` | **179 passed** in 148.75 s, 0 failed, 0 skipped |
| App | `streamlit run app.py` | Served at `http://localhost:8501`. *Data overview* showed the real data. A first-run email prompt appeared first. See finding 3 |

### Findings and fixes

1. **The Quick start did not work on Windows.** It had no step to create a virtual environment, and on this machine
   plain `python` opens the Microsoft Store. The `py` launcher was documented only further down, under
   *Setting up locally*. **Fix:** the Quick start now creates and activates `.venv` with `py -3.13` first.
2. **PowerShell blocked `Activate.ps1`.** The README suggested a permanent change (`-Scope CurrentUser RemoteSigned`).
   **Fix:** the README now gives `Set-ExecutionPolicy -Scope Process Bypass` first. It affects the open window only.
   The permanent option is kept as an alternative.
3. **Streamlit asks for an email address on its first run** and waits for an answer before it serves the app.
   **Fix:** the README says to press Enter to skip it.
4. **Stale text under *Setting up locally*:** `<REPO_URL>` instead of the address, and "some tests fail or skip
   until their tasks are implemented". **Fix:** the real URL, and the expected outcome (0 failed, 0 skipped).
5. **Run time was "TBD" in the README.** **Fix:** the measured times above are now in the README.

### Limitations of this check

- **Same machine:** the clone and `.venv` were new, but the computer was Ariel's. Most packages came from pip's
  local cache (`Using cached …`), so the install time does not represent a first install on a new machine, and
  it is not reported.
- **Wall-clock times:** the 7.64 s pipeline time is a separate `Measure-Command` run. The 148.75 s check time is
  pytest's own report. The first pipeline run, between two manual `Get-Date` calls (17:04:48 to 17:05:17), also
  included typing time and is not used.
- **Line endings:** with `core.autocrlf=true`, the files in the Windows working copy have CRLF line endings. The
  comparison above ignores CR at the end of lines, so "identical" means identical content, not identical bytes on disk.
- **Instruction error:** the first attempt was typed in `cmd.exe` instead of PowerShell (`Get-Date` was not
  recognised). This came from our instructions for the run, not from the README.

---

## Cross-machine reproducibility of the pipeline (2026-11-26 to 2026-11-28)

The 6.4 run above used Ariel's computer, so it showed reproducibility on one machine only.

- **Finding (Or, retroactive review of #78, 2026-11-26):** Or ran `train_evaluate.py` twice on his machine (Python
  3.13.17, the pinned package versions), with `output_dir` pointing at a temporary folder. His two runs were
  identical to each other. Against the committed `artifacts/`, the largest `raw_mean` difference was 7e-12 for Ridge,
  2e-13 for Lasso, 8e-12 for Bayesian and 0 for the baseline, but **0.0295 for Poisson**: 35 of the 5,840 Poisson
  rows had an interval endpoint one count away, and Poisson test MAE was 86.63015 against 86.62985. Selections and
  the default model were unchanged. He suggested the solver tolerance as the likely cause, not yet tested.
- **Cause, tested (Ariel, 2026-11-28):** refitting the selected Poisson model (α = 1e-05) on the real training rows in
  three shuffled orders on one computer, a stand-in for another machine's summation order, moved validation μ
  by up to 0.025 with the default `PoissonRegressor` solver (lbfgs, `tol=1e-4`), and by 0.0027 with lbfgs at
  `tol=1e-10`. With `solver="newton-cholesky"` the same test moved μ by 3.0e-12, at `tol` 1e-8, 1e-10 and 1e-12
  alike (7–8 iterations, no warning). With α > 0 the objective is strictly convex, so it has one minimiser, and
  lbfgs had stopped short of it.
- **Fix:** `models.PoissonModel` uses `solver="newton-cholesky"`, `tol=1e-10`. The check
  `checks/test_models.py::test_poisson_fit_does_not_depend_on_the_row_order_on_the_real_data` fits the real training
  rows forward and reversed and requires a validation μ difference below 1e-8. It fails with the old solver and
  passes with the new one.
- **Effect on the saved results** (`artifacts/` regenerated): only Poisson changed. Largest `raw_mean` change 0.024,
  35 interval endpoints (in 34 rows) moved by one count, largest mean-width change 0.0132 (80%, hour 1), validation
  MAE at α = 1e-05 83.960695 → 83.960854, test MAE 86.629850 → 86.630251. α = 1e-05 is still selected, Ridge is still
  the default, and no coverage value changed.
- **Repeated runs on one computer (2026-11-29, Ariel's computer):** four runs of
  `python train_evaluate.py --config config.json` in a scratch clone holding all the branches open that day except
  Doron's review-polish branch. The SHA-256 of every file in `artifacts/`,
  joblib files included and `metrics.csv` without `train_seconds`, was the same in all four, and
  `git diff --ignore-cr-at-eol --stat` against the regenerated files listed only `metrics.csv`. Correction: an earlier
  version of this record said that four runs of 2026-11-28 were identical, but every file had been compared only for
  two of them.
- **Not yet done on 2026-11-29:** a rerun on a second machine after the fix. Until then, cross-machine agreement for Poisson is
  expected from the row-order test above (3e-12, on one computer), not measured.
  *(Update 2026-11-30 / 2026-12-02: completed on Doron's machine below — Poisson max `raw_mean` difference `4.55e-12`,
  0 changed endpoints across all 5,840 rows, both with `OPENBLAS_NUM_THREADS=1` and as installed; see also Or's
  2026-11-30 run in `Number of BLAS threads, and Or's run` below.)*
- **How to compare:** files written on Windows have CRLF line endings, so compare with `git diff --ignore-cr-at-eol`
  or `diff --strip-trailing-cr` (finding 2 of the same review).

---

## Clean-environment & second-machine run (2026-11-30)

- **Who:** Doron, on a second machine (different computer from Ariel's 6.4 run), following `README.md` and the
  second-machine comparison commands in `docs/remaining_tasks.md`.
- **Machine:** Windows 11 (`10.0.26200`), Windows PowerShell `5.1.26100.9818`, `Intel(R) Core(TM) Ultra 5 225U`
  (14 logical processors), Python `3.13.17` (from `py -3.13`), `numpy 2.1.3`.
- **Starting point:** fresh `git clone` of `main` (`e87459f`) into an empty folder (`fds_clean_check_20261130`),
  new `.venv`, no `data/raw/hour.csv`.

### Results

| Step | Command | Outcome |
| --- | --- | --- |
| Clone | `git clone https://github.com/arielelazam/fds_bike_rental.git fds_clean_check_20261130` | OK (`main` at `e87459f`) |
| Environment | `py -3.13 -m venv .venv`; `Set-ExecutionPolicy -Scope Process Bypass`; `.\.venv\Scripts\Activate.ps1` | OK (`Python 3.13.17`) |
| Install | `python -m pip install -r requirements.txt` (applies `-c constraints.txt`) | OK, all 55 pinned versions installed (53 from local pip cache, 2 downloaded: `certifi`, `narwhals`) |
| Data | `python scripts/download_data.py` | `Saved 17379 rows to ...\data\raw\hour.csv` |
| Pipeline (to `run_check/`) | `$env:OPENBLAS_NUM_THREADS="1"; python train_evaluate.py --config config_check.json` | `Wrote results to run_check/ (default model: ridge)`, **19.25 s** (cold first run) |
| Second-machine comparison | `python scripts/compare_runs.py run_check` | All 5 models agree to `≤ 8.64e-12` (Poisson `4.55e-12`), **0** interval endpoints changed, `default_model` and `selected` identical, max test MAE/RMSE diff `3.13e-13` (full output below) |
| Pipeline (to `artifacts/`) | `$env:OPENBLAS_NUM_THREADS="1"; python train_evaluate.py --config config.json` | `Wrote results to artifacts/ (default model: ridge)`, **5.91 s** (warm run) |
| Reproducibility diff | `git diff --ignore-cr-at-eol --stat` | 14 files changed in last floating-point digits / `train_seconds` (`data_audit.csv`, `count_distribution.csv`, `inputs.csv`, `baseline_table.csv`, `preprocessing.json`, `bayesian_posterior_cov.csv` unchanged) |
| Checks | `$env:OPENBLAS_NUM_THREADS="1"; python -m pytest checks -W error::UserWarning -q` | **278 passed in 387.70 s** (0 failed, 0 skipped, 0 warnings) |
| App | `python -m streamlit run app.py --server.headless true --server.port 8503` + HTTP probe `/_stcore/health` | `200 ok` |

*Note added on 2026-12-03, with Doron's agreement (relayed by Ariel):* the table lists the pipeline into `artifacts/`
before the checks. In that order two checks of `checks/test_report_numbers.py` fail, because the rerun writes new
`train_seconds` and the report quotes those of the committed run (see *Clean-clone checks (2026-12-03)* below). The
278 passed most likely came from the committed `artifacts/` (restored, or the checks run before that step); which of
the two was not recorded. The other results in the table are not affected.

### Full output of `scripts/compare_runs.py run_check` (`OPENBLAS_NUM_THREADS=1`, 2026-11-30)

```text
Python 3.13.17 on Windows-11-10.0.26200-SP0, numpy 2.1.3, Intel64 Family 6 Model 181 Stepping 0, GenuineIntel
   model  rows  max_raw_mean_diff  rows_with_endpoint_diff_over_1e-6
baseline  5840       0.000000e+00                                  0
   ridge  5840       1.136868e-12                                  0
   lasso  5840       2.273737e-13                                  0
 poisson  5840       4.547474e-12                                  0
bayesian  5840       8.640200e-12                                  0
default model equal: True
selected penalties equal: True
largest test MAE / RMSE difference: 3.126388037344441e-13
```

### Follow-up run as installed (without `OPENBLAS_NUM_THREADS`, 2026-12-02)

To separate the effect of this machine from setting `OPENBLAS_NUM_THREADS=1` (since a one-thread run on Ariel's
computer reproduced the five `max_raw_mean_diff` values above digit for digit; see *Number of BLAS threads, and
Or's run* below), `train_evaluate.py` was rerun once on this computer without `OPENBLAS_NUM_THREADS` into a scratch
output directory (code unchanged from `e87459f`, leaving `artifacts/` untouched). Wall-clock time: **137.97 s**
(with the single selected `Lasso(alpha=0.001)` fit taking `87.74 s` in `metrics.csv`, `train_seconds`), zero warnings.

```text
Python 3.13.17 on Windows-11-10.0.26200-SP0, numpy 2.1.3, Intel64 Family 6 Model 181 Stepping 0, GenuineIntel
   model  rows  max_raw_mean_diff  rows_with_endpoint_diff_over_1e-6
baseline  5840       0.000000e+00                                  0
   ridge  5840       1.136868e-12                                  0
   lasso  5840       2.273737e-13                                  0
 poisson  5840       4.547474e-12                                  0
bayesian  5840       8.640200e-12                                  0
default model equal: True
selected penalties equal: True
largest test MAE / RMSE difference: 2.2737367544323206e-13
```

### Findings and notes

1. **`OPENBLAS_NUM_THREADS=1` runtime effect on this CPU:** without setting `OPENBLAS_NUM_THREADS=1`, OpenBLAS
   multi-threading on this `Intel Core Ultra 5 225U` (14 logical processors) made `Lasso(alpha=0.001)` coordinate
   descent take **> 60 s** per fit (`87.74 s` in the as-installed follow-up run above, `137.97 s` total pipeline
   wall time; and `test_test_period_changes_do_not_alter_frozen_parameters`, which runs the full pipeline twice,
   exceeded 3 minutes). With `OPENBLAS_NUM_THREADS=1`, a standalone `Lasso(alpha=0.001)` fit completed in
   **0.953 s**, `test_leakage_and_missing.py` finished in **8.15 s**, and the warm full pipeline run took
   **5.91 s**. That the hybrid CPU architecture causes the slowdown is a **hypothesis** (not isolated by a
   hardware counter or thread-pinning test). For the numerical effect of the BLAS thread count itself, see the
   controlled one-computer comparison in *Number of BLAS threads, and Or's run* below: setting
   `OPENBLAS_NUM_THREADS=1` on Ariel's 8-thread computer reproduced the same five `max_raw_mean_diff` values
   (`≤ 8.64e-12`), and the as-installed follow-up run on this computer gave the same five `max_raw_mean_diff`
   values (`≤ 8.64e-12`, test MAE/RMSE diff `2.27e-13`, 0 changed endpoints).
2. **Post-fix Poisson cross-machine reproducibility confirmed:** before the Newton solver fix, Or's computer
   (`AMD Ryzen 7 7700X`) had measured a Poisson `raw_mean` difference of `0.0295` (35 endpoints shifted under
   L-BFGS). After the fix, on this second machine (`Python 3.13.17` vs. Ariel's `Python 3.13.5`), Poisson's
   maximum `raw_mean` difference against Ariel's committed `artifacts/` was **`4.55e-12`** (`4.547474e-12`) with
   **0** changed interval endpoints across all 5,840 validation + test rows — both with `OPENBLAS_NUM_THREADS=1`
   and as installed.
3. **Limitations:** 53 of 55 packages came from pip's local wheel cache on this computer (so install time is not
   reported as a cold-network install), and `streamlit run app.py` was verified via headless HTTP health check
   (`/_stcore/health` → `200 ok`) rather than repeating the manual browser click-through already recorded in §6.5.

---

## Automated checks on `main` (2026-11-29)

- **Who and where:** Ariel's computer (Windows 11, Python 3.13.5), run by the assistant at Ariel's request.
- **What ran:** the full suite and `ruff check .` on `main` after every merge of the day (17 merges).
- **Last result, commit `d0ca6f1`:** `python -m pytest checks -W error::UserWarning` → **275 passed** in 202.74 s, 0 failed,
  0 skipped; `python -m ruff check .` → All checks passed!
- **New checks that day:** `test_report_numbers.py` (every result table of the report cell by cell, and numbers in its
  text), `test_period_labels.py`, `test_app_never_fits.py`. Each was also tried against deliberate errors: every
  one of 1,023 changed digit groups in the report's tables, 13 removed labels and 3 added fits or writes made a check
  fail.
- **What the report-number check found:** two wrong numbers in chapter 3 (09:00 missing from the hours with the lowest
  Poisson coverage; 9.2% instead of 9.1% in 3.5). Both were corrected.
- **A warning of our own:** two `SyntaxWarning`s from `checks/test_build_report.py`, introduced and fixed the same day.

---

## 6.5 Manual app check (PDF p.23 §4) (2026-11-26)

- **Who:** Ariel and Doron at the browser. The assistant compared what they saw with the saved files.
- **What ran:** `main` at commit `cf5dbf5` (screens 1–4 merged), the committed `artifacts/`, started with
  `streamlit run app.py --server.port 8501 --server.headless true`. Starting the app by the README commands
  themselves was checked in the clean-environment run above (6.4).
- **How values were compared:** each value on screen was compared with the matching row of
  `artifacts/predictions.csv`, read with `float_precision="round_trip"`. The screen rounds to 2 or 4 decimals.

| # | PDF p.23 §4 item | What was done | Seen on screen | Saved value | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | Forecast an observed test hour | Screen 2, 2012-08-01 08:00, Ridge, **Forecast** | Point forecast 664.38; "Prediction intervals: **Unavailable**"; "Agrees with the saved forecast in `predictions.csv` (\|difference\| = 0.0e+00, tolerance 1e-06)"; history window 2012-07-25 08:00 to 2012-08-01 07:00 | `point` 664.377497 | Pass |
| 2 | Reveal its outcome | **Reveal actual count** | Recorded count 681; signed error +16.62; absolute error 16.62 | `actual` 681, `signed_error` = `abs_error` = 16.622503 | Pass |
| 3 | Switch model / hour | Model changed to Bayesian | The previous forecast and outcome disappeared; **Reveal** disabled until a new forecast | — | Pass |
| 3b | Intervals for a method with a distribution | **Forecast** with Bayesian | 664.37; 80% [602.04, 726.69]; 95% [569.05, 759.68]; σ² 2349.13, φᵀSφ 15.89, v* 2365.02 | `point` 664.366097; 80% [602.042308, 726.689886]; 95% [569.050087, 759.682108]; `var_noise` 2349.132948, `var_coef` 15.890936, `var_total` 2365.023883 | Pass |
| 4 | Inspect a largest-error case | Screen 4 → Largest errors, row 2 clicked | "Selected hour: 2012-09-25 17:00–17:59 (Tuesday) · rank 2 of 10 · Ridge regression"; actual 967; forecast 576.19; signed residual +390.81; raw mean 576.1857 | `actual` 967, `point` 576.185733, `signed_error` 390.814267 | Pass |
| 5 | Download the displayed data; labels kept | Screen 3 → Actual vs predicted, Ridge, 2012-08-01 – 2012-08-07, **Download displayed forecasts (CSV)** | Plot title "Ridge regression · test period, 2012-08-01 – 2012-08-07"; file `forecasts_test_ridge_2012-08-01_2012-08-07.csv` | 168 rows (no missing hour in that week), model `ridge` only, same columns; `pandas.testing.assert_frame_equal(..., check_exact=True)` against the saved rows passed | Pass |
| 6 | Invalid / unavailable selection gives a clear message, not a zero forecast | Screen 2, date 2012-10-29 (23 of 24 hours missing) | Hour list offers only 00:00–00:59; "Not selectable on this date (no record, so nothing to forecast or score): 01:00, …, 23:00" | 23 hours of 2012-10-29 have no row | Pass |

Not checked by hand in this session:
- That the recorded count is hidden before **Reveal**: not confirmed in words. It did not appear in the screenshots of
  step 1, and `checks/test_forecast_screen.py::test_reveal_only_after_click_and_matches_pdf_example` covers it.
- A date outside the test period: the date picker is bounded to the first and last recorded test day
  (`min_value`/`max_value` in `app.py`), so it cannot be chosen. Not tried by hand.

The automated checks behind the same properties: `checks/test_forecast_screen.py` (nothing shown before Forecast,
Reveal only after a click, any change clears forecast and reveal, saved values for every model, missing hours not
selectable), `checks/test_runtime_forecast.py` (runtime forecast equals `predictions.csv` for every test hour and
model), `checks/test_compare_models.py` (download equals the displayed rows) and `checks/test_inspect_screen.py`
(screen 4).

---

## 7.6 Screen recording (2026-12-01)

- **What:** `scripts/record_demo.py` on a clean clone of `main` at `e87459f`, on Ariel's computer (Windows 11, Python 3.13.5,
  Chrome, ffmpeg 8.0.1). Result: `reports/demo_recording.mp4`, 196.1 s, 8,458,556 bytes, 1920×1080, 30 frames per second.
- **Checked while recording:** 82 checks passed: values on screen against `artifacts/`, no exception or warning on screen,
  nothing shown before **Forecast** and no count before **Reveal**, the result cleared after a model change, every click on
  its target, and the downloaded CSV equal to the 168 saved rows (`check_exact=True`). No browser console error.
  `artifacts/` unchanged afterwards.
- **Checked on the video:** the assistant looked at one frame every 3 seconds (66 frames): values and captions readable, no
  error, no personal details.
- **Watched in full:** Ariel, Or and Doron watched the video and went over the script (reported by Ariel, 2026-12-01).
- **Found and fixed before the final take:** (1) the click on 08:00–08:59 landed below the visible part of the list, and the
  value was right only because it is the default; clicks are now checked. (2) The cursor covered digits. (3) Two captions were
  inaccurate: "saved files the app has loaded" (the models are loaded at the first forecast) and "everything shown comes from
  `artifacts/`" (inputs are looked up in `hour.csv`).
- **Seen in the app, not changed:** with the Bayesian model the bars of the coverage plot cover its "nominal 80%" label. Fixed in #125
  (see the second take below).
- **Repeat:** the script was run once more from `scripts/` in a second working copy: 82 checks passed. That video was not kept.

---

## 7.6 Screen recording, second take (2026-12-04)

- **Why:** #125 changed the screens the video shows (tables side by side, the "nominal 80%" label, "Mean width (rentals)",
  the baseline's training time), and #127 regenerated `artifacts/metrics.csv`.
- **Fixed before this take** (`d5aa2ae`): the Compare models screen showed the training times with two decimals, so the
  baseline's 0.0044 s read "0.00"; it now shows three (0.004, 0.019, 6.277, 0.148, 0.020). In the script, the cursor
  covered "alpha=0.01" in the validation table (it now rests in the empty end of Ridge's Default cell), and the summary
  printed at the end stopped with a `UnicodeEncodeError` on a Windows code page (the console output is now UTF-8; the
  video of that run was complete). A take before that was stopped by Ariel and not kept.
- **What:** `scripts/record_demo.py` in Ariel's working copy at `d5aa2ae`, clean status, on Ariel's computer (Windows 11,
  Python 3.13.5, Chrome, ffmpeg 8.0.1). Result: `reports/demo_recording.mp4`, 193.97 s, 8,152,807 bytes, 1920×1080,
  30 frames per second, 2,910 frames.
  - *Correction (2026-12-04):* 2,910 is the number of images the script captured from Chrome; the video file has
    5,819 frames (`ffprobe`).
- **Checked while recording:** 82 checks passed (the same checks as in the first take). No browser console error.
- **Checked on the video:** the assistant looked at one frame every 3 seconds (65 frames): values and captions readable,
  no error, no personal details, no value under the cursor, and the "nominal 80%" label visible with the Bayesian model.
- **Watched in full:** Ariel, Or and Doron watched the new video (reported by Ariel, 2026-12-04).

---

## 7.6 Screen recording, third take (2026-12-04)

- **Why:** #130 (Or) moved the source-rows table of the Data overview into section 2, where it follows the date range;
  the opening of the second take showed the old eight-row table. #129 changed only a check.
- **What:** `scripts/record_demo.py` in Ariel's working copy of `main` at `fd872df`, clean status, on Ariel's computer
  (as in the second take). Result: `reports/demo_recording.mp4`, 193.27 s, 8,280,801 bytes, 1920×1080, 30 frames per
  second (5,798 frames in the file; the script captured 2,888 images from Chrome).
- **Checked while recording:** 82 checks passed. No browser console error.
- **Checked on the video:** the assistant looked at one frame every 3 seconds (64 frames): values and captions readable,
  no error, no personal details, no value under the cursor; the opening shows "Source rows in this range" with 17,379
  recorded hours.
- **Watched in full:** Ariel, Or and Doron watched the new video (reported by Ariel, 2026-12-04).

---

## 7.6 Screen recording, fourth take (2026-12-28)

- **Why:** the lecturer's assessment (97/100) asked for three improvements, made in #133 (Doron). Improvement 03 changed
  Compare models: both validation tables show the MAE to 4 decimals, with a caption saying the ranking uses unrounded
  scores. The third take showed the old 2-decimal table. #134 (Or) also changed the recording's caption at that screen
  to list the validation MAE in ranking order (Ridge 50.2284, Bayesian 50.2302, Lasso 50.2313), to 4 decimals.
- **What:** `scripts/record_demo.py` in Or's working copy of the branch `or/7.6-caption-ranking-order` at `4e4e0c0`
  (`main` at `9bb1856` plus the caption change), clean status, on Or's computer (Windows 11 Pro 10.0.26300, Python
  3.13.17, Chrome 159.0.8154.113, ffmpeg 9.1). Result: `reports/demo_recording.mp4`, 186.77 s, 10,122,872 bytes,
  1920×1080, 30 frames per second (5,603 frames in the file; the script captured 3,844 images from Chrome).
- **Checked while recording:** 82 checks passed. No browser console error. `artifacts/` unchanged.
- **Checked on the video:** the assistant looked at one frame every 3 seconds (62 frames): values and captions readable,
  no error, no personal details, no value under the cursor. The opening card shows `4e4e0c0`. Compare models shows
  50.2284 / 50.2302 / 50.2313 with ranks 1 / 2 / 3 and the unrounded-ranking caption. "nominal 80%" is visible with the
  Bayesian model.
- **Watched in full:** not yet. The team watches it before #134 is merged.

---

## Number of BLAS threads, and Or's run (2026-11-30 and 2026-12-01)

- **Or's machine (2026-11-30, reported in Or's reviews of #99 and #100):** AMD Ryzen 7 7700X, Windows 11 10.0.26300, Python
  3.13.17, the machine on which Poisson had differed by 0.0295 before the solver fix. `scripts/compare_runs.py`: Poisson
  3.2e-12, at most 8e-12 for any model, 0 endpoints changed, default model and penalties equal. The reviews do not give
  the number of threads or the full output.
- **Ariel's computer (2026-12-01, `e87459f`, 4 cores / 8 threads, Python 3.13.5), run by the assistant:** the pipeline into
  a scratch folder and `compare_runs.py`, once as installed and once with `OPENBLAS_NUM_THREADS=1`:

| Model | Largest `raw_mean` difference, as installed (8 threads) | With `OPENBLAS_NUM_THREADS=1` |
| --- | ---: | ---: |
| baseline | 0 | 0 |
| ridge | 0 | 1.136868e-12 |
| lasso | 0 | 2.273737e-13 |
| poisson | 0 | 4.547474e-12 |
| bayesian | 0 | 8.640200e-12 |

- No endpoint changed in either run, and the default model and the penalties are equal. Times: 7.6 s as installed, 6.9 s with one
  thread. One `Lasso(alpha=0.001)` fit: 0.88 s and 1.19 s as installed, 0.29 s and 0.35 s with one thread (two measurements each).
- **What follows:** the number of threads alone changes the last digits, without any change of machine.

---

## The reviews of 2026-11-30, recomputed (2026-12-01)

The assistant recomputed numbers stated in Doron's and Or's reviews, on Ariel's computer at `e87459f` (scratch script):

| Review | Claim | Recomputed |
| --- | --- | --- |
| #99 (Or) | newton-cholesky: 7–8 iterations, no warning, for every α; reversed rows: lbfgs 1.6e-2, Newton 4.3e-12 | 7–8, no warning; 1.5e-2 and 3.6e-12 (another computer) |
| #100 (Or), #101 (Doron) | only Poisson changed; 0.0239; 35 endpoints in 34 rows, one count each; widths at most 0.0132; no coverage value | the same |
| #102 (Or) | the check passes on a copy of `artifacts/`, and fails for a coefficient +1e-6 and for a mean +1e-3 | the same; 0.4947 and 1.0914 also agree |
| #103 (Or) | `known_at_issue_time` returns 169 rows, the last with `holiday` and `workingday` only; linear models within 0.0246 | the same |
| #109 (Doron) | Poisson coverage at 09:00 (7.9%) below 08:00 (8.6%); overflow share 202 / 2,208 = 9.1486% | the same |
| #110 (Doron) | 42 qualified and 112 bare check names, none missing | the same |
| #115 (Doron) | the gains of `penalty_sensitivity.py`, and the coverage shortfalls 7.7 and 11.4 points | the same |

Not recomputed: run times, what was read by eye, and the runs on Doron's and Or's computers.

---

## Team review session and final check (2026-12-02)

- **Session (reported by Ariel):** Ariel, Or and Doron each checked chapters they did not write, following the lists in
  `docs/remaining_tasks.md` (Or: 1, 3, 4; Doron: 1, 2.1–2.3; Ariel: 2.4–2.6, 3, 4 and the four screens). All chapters were
  approved; no correction was needed, so `reports/report.pdf` was not rebuilt.
- **Decision on the penalty grids:** kept as they are. Every selected penalty is the smallest tested one, but
  `scripts/penalty_sensitivity.py` (validation only) shows that smaller penalties would lower validation MAE by less than
  0.003 in every model, and Ridge stays the lowest. Extending the grids would change the artifacts, the report and the
  recording for no measurable gain. No test number was used.
- **Final check, by the assistant on Ariel's computer:** a new `git clone` of `main` at `e3d396a`, a new `.venv`, only the
  README commands. `download_data.py`: 17,379 rows. `train_evaluate.py`: 16.7 s, and `git diff --ignore-cr-at-eol --stat`
  listed only `artifacts/metrics.csv` (`train_seconds`). `python -m pytest checks -W error::UserWarning` → 278 passed in
  252.42 s, 0 failed, 0 skipped. `streamlit run app.py` answered `/_stcore/health` with 200. `ruff check .` → All checks passed!
  - **Correction (2026-12-03):** "only the README commands" is not exact. Between the pipeline and the checks the
    committed `artifacts/` were restored (`git checkout -- artifacts`), which was not a README command then, and this
    was not written down. In the README's order of that day (pipeline, then checks), two checks of
    `checks/test_report_numbers.py` fail: the rerun measures new training times, and the report quotes those of the
    committed run. Found in the clean-clone check of 2026-12-03 below.
- **The recording still shows the submitted code:** `git diff --stat e87459f -- app.py data.py features.py models.py
  metrics.py train_evaluate.py config.json artifacts requirements.txt constraints.txt` is empty.

---

## Clean-clone checks (2026-12-03)

Both by the assistant on Ariel's computer (Windows 11, Python 3.13.5), each in an empty folder with a new `git clone`, a
new `.venv`, `python -m pip install -r requirements.txt` and `python scripts/download_data.py` (17,379 rows).

| Run | Commit | Order | Result |
| --- | --- | --- | --- |
| 1 | `main` at `7c2e725` | the README of that day: pipeline, then checks | `train_evaluate.py` rewrote only `artifacts/metrics.csv`, and only its `train_seconds` (Lasso 4.38 s against 1.50 s committed). `python -m pytest checks -W error::UserWarning` → **2 failed, 276 passed** in 189.39 s: `test_table_3_1_point_errors` and `test_text_3_1_point_errors` in `checks/test_report_numbers.py`, which compare the report's training times with `metrics.csv`. After `git restore artifacts`: that file → 29 passed. |
| 2 | branch `ariel/7.7-readme-run-order` at `58f75e3` (the README fix) | the new README: checks, app, then the optional pipeline | `python -m pytest checks -W error::UserWarning` → **278 passed** in 238.24 s, 0 failed, 0 skipped. `streamlit run app.py` → `/_stcore/health` 200. `train_evaluate.py` → `Wrote results to artifacts/ (default model: ridge)`, 6.7 s; `git diff --ignore-cr-at-eol --stat` → only `artifacts/metrics.csv`. `git restore artifacts` → clean status; `checks/test_report_numbers.py` → 29 passed. |

- `ruff check .` with the pinned `ruff==0.7.4` (`requirements-dev.txt`) → All checks passed! (Run 1 first used an unpinned
  newer ruff by mistake, which applies other rules and reported 64 findings; that is not the project's linter.)
- The recording still shows the submitted code: `git diff --stat e87459f HEAD -- app.py data.py features.py models.py
  metrics.py train_evaluate.py config.json artifacts requirements.txt constraints.txt` is empty in both runs.
- Run 2 was made on the branch before this record was added to it; the commit that adds it changes only this file.

---

## External review of `v1.0` and its fixes (2026-12-04)

Doron had `v1.0` (`f64f82c`) reviewed and fixed the findings in #125: two checks that only repeated the code they test
(the Poisson interval and the histogram bin), the disclosure that `d968a4d` also extended the four penalty grids after
the first run had printed test metrics (report 2.5, `ai_log.md` entry 8), the app layout (the "nominal 80%" label hidden
by the bars, tables side by side), the baseline's training time (it no longer includes the `Preprocessor` fit, which the
baseline does not use), and the report-number checks, which now check only the form of the training times.

**Review of #125 by the assistant, before the merge (2026-12-04):**

- `d968a4d` (2026-11-19) does change all four grids in the same commit as the σ² rule, and its message gives Ridge
  0.01 vs 0.1 = 50.2284 vs 50.2291; `artifacts/validation_results.csv` has 50.228369 and 50.229092.
- On the PR head (`ba31d4c`): `python -m pytest checks -W error::UserWarning` → 279 passed in 428.01 s, 0 failed,
  0 skipped; `ruff check .` → All checks passed!; `train_evaluate.py`, then `checks/test_report_numbers.py` without
  restoring → 29 passed; the rerun changed only `artifacts/metrics.csv` and `artifacts/config.json`, and the baseline's
  `train_seconds` was 0.008853 s.
- Found and fixed in the follow-up PR, with Ariel's agreement: README times that were not in this record (replaced by
  recorded ones); `ai_log.md` entry 8 extended without a date, and saying that PROJECT_PLAN §7 states the grid change
  (it records only the Bayesian grid); the text check of "Lasso took … s in the committed run" reduced to a fragment
  that tested nothing (now it checks the form of the sentence).
- Still to do: regenerate `artifacts/` for the new baseline time (with the report's time cells and the PDF), record
  the video again for the new layout, and move the tag `v1.0` to the final commit.
  - *Done on 2026-12-04:* `artifacts/` in #127 (only `train_seconds` and the time definition changed), the recording
    in its second take (section 7.6 above), and the tag `v1.0` moved to the merge of that PR. After that, #129 and #130 (Or) were
    merged (281 passed on `main` at `fd872df`), the recording was made a third time, and the tag moved again, to the
    merge of the PR that holds the third take.

