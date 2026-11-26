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

**Python:** 3.11–3.13 (developed on 3.13)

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
python train_evaluate.py --config config.json
python -m pytest checks
streamlit run app.py
```

- `train_evaluate.py` writes every result to `artifacts/`. It took **7.6 s** in the clean-environment run.
  The rerun reproduces the committed files: only the measured `train_seconds` changes.
- `pytest checks` should end with **0 failed and 0 skipped**. In the clean-environment run: 179 passed in 149 s.
- On its first run, Streamlit asks for an email address. Press Enter to skip. The app opens at
  http://localhost:8501.

Measured on Windows 11 with Python 3.13.5, 2026-11-26. The full record is in
[docs/checks_record.md](docs/checks_record.md).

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
│   ├── models/            #   frozen models, preprocessor, Bayesian m and S, ...
│   └── *.csv, config.json #   predictions, metrics, validation_results, data_audit
├── data/raw/              # hour.csv (downloaded, git-ignored)
├── notebooks/             # EDA (one owner per notebook: NN-<name>-topic.ipynb)
├── reports/               # report.pdf + figures/
├── scripts/               # helper scripts (data download)
├── docs/SPEC.md           # project specification
├── ai_log.md              # AI usage log (≥ 6 entries)
└── PROJECT_PLAN.md        # milestones, tasks, owners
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

- Report: `reports/report.pdf` _(TBD)_
- Screen recording: _(link TBD)_
- AI usage log: [ai_log.md](ai_log.md)
- Checks record (clean-environment run, manual app check): [docs/checks_record.md](docs/checks_record.md)
- Output files (columns, units, meaning of empty cells): [docs/outputs.md](docs/outputs.md)
