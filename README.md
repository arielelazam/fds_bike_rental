# Bike-Rental Forecast Dashboard

Hourly forecasting of system-wide bike rentals (UCI Bike Sharing, `hour.csv`, Capital Bikeshare 2011–2012).
The project compares five statistical models (Seasonal Baseline, Ridge, Lasso, Poisson, Bayesian linear regression)
under a strict **no-target-leakage** protocol. A Streamlit dashboard replays historical forecasts hour by hour:
you pick a test hour, get the forecast that could have been made at that moment, and then reveal what actually happened.

Final project for *Foundations of Data Science*.

- Assignment (the source of truth): [docs/FoDS_Final_Project_B_Classical.pdf](docs/FoDS_Final_Project_B_Classical.pdf).
  [docs/SPEC.md](docs/SPEC.md) is a partial Hebrew translation; where they differ, the PDF wins.
- Work plan, task split and Git workflow: [PROJECT_PLAN.md](PROJECT_PLAN.md)
- Working rules for AI coding assistants (and for us): [AGENTS.md](AGENTS.md)

**Python:** 3.13 (developed and tested on 3.13.5). The pinned packages in [requirements.txt](requirements.txt)
also publish wheels for 3.11 and 3.12, but those versions were not tested. Python 3.14 does not work: the pinned
numpy has no wheel for it (see [ai_log.md](ai_log.md), entry 7).

**Streamlit documentation:** https://docs.streamlit.io

---

## Quick start (fresh checkout)

**1. Clone and create a virtual environment.**

Windows (PowerShell). Use the `py` launcher: on many Windows machines, plain `python` opens the Microsoft Store
instead of running Python.

```powershell
git clone https://github.com/arielelazam/fds_bike_rental.git
cd fds_bike_rental
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass   # only if Activate.ps1 is blocked; affects this window only
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
git clone https://github.com/arielelazam/fds_bike_rental.git
cd fds_bike_rental
python3 -m venv .venv
source .venv/bin/activate
```

**2. With the environment active (the prompt starts with `(.venv)`), run:**

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py          # fetches data/raw/hour.csv from UCI
python -m pytest checks                  # the code, the committed artifacts/ and every number of the report
streamlit run app.py
```

- **Single-thread BLAS (recommended on Windows / multi-core CPUs):** before running `pytest` or `train_evaluate.py`,
  set `$env:OPENBLAS_NUM_THREADS = "1"` (PowerShell) or `export OPENBLAS_NUM_THREADS=1` (macOS / Linux). On some
  multi-core CPUs OpenBLAS multi-threading makes Lasso very slow: on one team computer (Intel Core Ultra 5 225U) the
  selected Lasso fit took 87.74 s without it, and a standalone fit 0.95 s with it. Setting one thread changes only the
  last floating-point digits (below `1e-11` in forecasts; see [docs/checks_record.md](docs/checks_record.md)).
- `pytest checks` should end with **0 failed and 0 skipped**. In the recorded runs it took 189–252 s on Ariel's
  computer (as installed) and 387.70 s on the Core Ultra computer with `OPENBLAS_NUM_THREADS=1`; the number of checks
  and the latest recorded runs are in [docs/checks_record.md](docs/checks_record.md).
- On its first run, Streamlit asks for an email address. Press Enter to skip. The app opens at
  http://localhost:8501.

**3. Optional: reproduce the results.** The committed `artifacts/` are the frozen run the report and the app use.
To run the whole pipeline again and compare:

```bash
python train_evaluate.py --config config.json     # rewrites artifacts/
git diff --ignore-cr-at-eol --stat                # on the same machine: only artifacts/metrics.csv (train_seconds)
```

- `python -m pytest checks` passes whether run **before or after** `train_evaluate.py`: `checks/test_report_numbers.py`
  checks every deterministic table cell and metric against `artifacts/` and verifies that `train_seconds` is finite and
  positive without failing on machine-dependent timing differences. Run `git restore artifacts` afterwards if you want
  to return to the exact committed `train_seconds`.
- `train_evaluate.py` writes every result to `artifacts/`. In the recorded runs it took 6.7–16.7 s on Ariel's computer
  (as installed), 5.91 s (warm) and 19.25 s (cold) on the Core Ultra computer with `OPENBLAS_NUM_THREADS=1`, and
  137.97 s there without it. On the same machine a rerun reproduces the committed files
  exactly, except `train_seconds`; on another machine the last floating-point digits may differ (compare with
  `git diff --ignore-cr-at-eol`; see [docs/checks_record.md](docs/checks_record.md)).
- The training time in `metrics.csv` (`train_seconds`) is the wall-clock time to fit the selected configuration on
  training hours, plus `Preprocessor` fit time for the four regression models (Ridge, Lasso, Poisson, Bayesian); the
  seasonal baseline ignores `Preprocessor`, so its time is fit only. It excludes data loading, feature construction,
  the other validation candidates and prediction ([docs/outputs.md](docs/outputs.md)).

All times above are single wall-clock runs on Windows 11 (2026-11-30 to 2026-12-03). The full record is in
[docs/checks_record.md](docs/checks_record.md).

### Run the app on the supplied results (no retraining)

The saved models and results are committed in `artifacts/`, so the pipeline step is optional. The app still needs
`hour.csv`: screen 1 summarises it, and screen 2 builds each forecast's inputs from it at runtime.

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
streamlit run app.py
```

The app never retrains and computes no score. Screen 2 recomputes a forecast with the saved model from inputs built
at runtime and checks it against `artifacts/predictions.csv`. Screen 1 summarises `hour.csv` for the date range
you choose. Every model result on screens 3 and 4 is read from the saved files.

### What `train_evaluate.py` produces, and in what order

It reads the input [config.json](config.json) (periods, feature rules, hyperparameter grids, tie rule, tolerances)
and `data/raw/hour.csv`, and writes everything to `artifacts/` (`output_dir` in the config):

1. **Audit:** `data_audit.csv` (expected, observed and missing hours, duplicates and excluded rows per period).
2. **Inputs:** calendar and exact-timestamp history inputs for every observed hour; `count_distribution.csv`
   (histogram bins fitted on training counts; training vs validation proportions and TV).
3. **Preprocessing** fitted on the training period only (medians, one-hot encoding, scaling).
4. **Selection on validation:** every candidate is fitted on training and scored on validation, plus the Lasso
   penalty and calendar-only vs full-input Ridge experiments → `validation_results.csv`, `lasso_path.csv`.
5. **Freeze:** `artifacts/config.json` is written **before any test row is used**. It is the input config plus the
   selected settings, the default model and the fitted transformation references. Then the fitted models and
   preprocessing are saved to `artifacts/models/`, reloaded, and checked to reproduce the in-memory forecasts.
   `inputs.csv` records the inputs of every validation and test hour.
6. **Replay** of validation and test with the reloaded models → `predictions.csv`, `metrics.csv`,
   `metrics_coverage.csv`, `metrics_residuals_by_hour.csv`.

`artifacts/config.json` is therefore an output, not something to create by hand. Every file and column (units, and
what an empty cell means) is described in [docs/outputs.md](docs/outputs.md). `artifacts/models/` holds the fitted
objects (`*.joblib`) and readable copies (`preprocessing.json`, `baseline_table.csv`, `coefficients.csv`,
`bayesian_posterior_mean.csv`, `bayesian_posterior_cov.csv`).

---

## Setting up locally (team)

> **Clone outside OneDrive / Dropbox** and preferably to a path without Hebrew characters,
> e.g. `C:\dev\fds_bike_rental`. Sync clients lock files inside `.git/` and `.venv/`.

### 1. Clone

```bash
git clone https://github.com/arielelazam/fds_bike_rental.git fds_bike_rental
cd fds_bike_rental
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**: use the `py` launcher. On many Windows machines, plain `python` opens the Microsoft Store instead of running Python.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope Process Bypass` (this window only), or once,
permanently for your user: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Once the environment is active, `python` points to the venv on every OS.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt    # runtime + Jupyter, nbstripout, ruff
nbstripout --install                             # strips notebook outputs on commit (prevents merge conflicts)
```

### 4. Get the data

```bash
python scripts/download_data.py
```

`data/` is git-ignored. Never commit the dataset.

### 5. Verify

```bash
python -m pytest checks      # must end with 0 failed and 0 skipped
streamlit run app.py
```

In VS Code, select the interpreter with `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

---

## Repository layout

```
.
├── app.py                 # Streamlit dashboard (loads frozen artifacts, never retrains)
├── data.py                # load hour.csv, timestamp index, missing-hour audit
├── features.py            # calendar + exact-timestamp history features, preprocessing
├── models.py              # the five models + Bayesian / Poisson math
├── metrics.py             # MAE, RMSE, Poisson NLL, interval coverage, TV distance
├── train_evaluate.py      # offline pipeline: fit → validate → freeze → replay → save
├── config.json            # input config: period boundaries, feature rules, hyperparameter grids
├── checks/                # pytest suite (leakage, missing hours, frozen params, numerics)
├── artifacts/             # generated outputs (committed: graders need them)
│   ├── models/            #   fitted models, preprocessing, readable coefficients, Bayesian m and S
│   └── *.csv, config.json #   predictions, metrics, validation results, audit, inputs, frozen config
├── data/raw/              # hour.csv (downloaded, git-ignored)
├── notebooks/             # EDA (one owner per notebook: NN-<name>-topic.ipynb)
├── reports/               # report.pdf, its chapter files, OUTLINE.md, figures/
├── scripts/               # download_data.py; make_figures.py, report_diagnostics.py, chapter2_numbers.py and
│                          #   build_report.py (report); make_dummy_artifacts.py (UI placeholders)
├── docs/                  # the assignment PDF, SPEC.md (partial Hebrew translation), outputs.md, checks_record.md
├── ai_log.md              # AI usage log (≥ 6 entries)
├── AGENTS.md, CLAUDE.md   # working rules for AI coding assistants
└── PROJECT_PLAN.md        # milestones, tasks, owners, team decisions
```

The module files sit at the repo root (not in `src/`) because the spec requires the exact commands
`python train_evaluate.py` and `streamlit run app.py` to work from a fresh checkout.

---

## Contributing (short version)

1. Never push to `main`. Create a branch: `<name>/<task-id>-<topic>` (`or`, `doron`, `ariel`), e.g. `or/2.2-history-lookup`.
2. Before starting work each day, run `git pull --rebase origin main`.
3. Commit messages look like `[2.2] Add exact-timestamp lookup for lag features`.
4. Before opening a PR, run `python -m pytest checks`. Get one review, preferably from whoever consumes your code.
5. Only the pipeline owner commits to `artifacts/`, in a dedicated PR.

Full rules are in [PROJECT_PLAN.md §5](PROJECT_PLAN.md).

---

## Data credit

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894

## Deliverables

- Report: [reports/report.pdf](reports/report.pdf), built from the chapter files in [reports/](reports/) (see
  *Building the report* below)
- Screen recording: [reports/demo_recording.mp4](reports/demo_recording.mp4) (3:13, no sound, English captions). A script
  operated the real app with the saved `artifacts/`; the cursor, the captions and three cards were added. How it was made
  and checked, and what it shows when: [docs/recording_script.md](docs/recording_script.md)
- AI usage log: [ai_log.md](ai_log.md)
- Saved results: [artifacts/](artifacts/) (predictions, metrics, validation results, audit, inputs) and the frozen
  configuration [artifacts/config.json](artifacts/config.json)
- Fitted models and preprocessing: [artifacts/models/](artifacts/models/)
- Output files (columns, units, meaning of empty cells): [docs/outputs.md](docs/outputs.md)
- Executable checks: [checks/](checks/); record of the checks run: [docs/checks_record.md](docs/checks_record.md)
- Requirements traceability (each PDF requirement → code → check → report section):
  [docs/requirements_traceability.md](docs/requirements_traceability.md)
- Dependencies: [requirements.txt](requirements.txt) (pinned)
- Assignment: [docs/FoDS_Final_Project_B_Classical.pdf](docs/FoDS_Final_Project_B_Classical.pdf)

### Building the report

The report is written as Markdown chapters in `reports/` and assembled into `reports/report.pdf`:

```powershell
python scripts/make_figures.py      # the five figures, from artifacts/ only (a few seconds)
python scripts/build_report.py      # joins the chapters, typesets formulas, prints reports/report.pdf (about 3 s)
```

The figures are generated from `artifacts/` and not committed, so the image links in `reports/chapter3_results.md` work only
after `make_figures.py`; on GitHub they look broken. The PDF contains all five.

`build_report.py` prints with a locally installed Chrome or Edge in headless mode and loads the formula typesetter
(KaTeX) from a CDN, so it needs a network connection. `--html-only` writes `reports/report.html` without printing.
Numbers quoted from secondary summaries of the saved predictions are reproduced by
`python scripts/report_diagnostics.py`. `python scripts/penalty_sensitivity.py` prints the validation scores of
smaller penalties quoted in 2.5 (validation only, writes nothing).
