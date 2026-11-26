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
