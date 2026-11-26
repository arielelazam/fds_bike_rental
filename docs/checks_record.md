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

## 6.5 Manual app check (PDF p.23 §4)

_To do:_ forecast, Reveal, changing the model or the hour, one large error, the downloads, agreement with
`predictions.csv`, and the `Unavailable` labels.
