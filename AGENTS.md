# Instructions for AI coding assistants on this repository

This file is read automatically by Claude Code (through `CLAUDE.md`), Gemini (through `GEMINI.md`), Cursor, Codex,
Copilot and similar tools.
It applies to every teammate's assistant. Read all of it before your first change in a session.

## 1. What this project is, and what "done" means

Final project for *Foundations of Data Science*: a Streamlit dashboard that replays hourly bike-rental forecasts
with five statistical models, plus a written report, a screen recording and `ai_log.md`.

- **Source of truth:** [docs/FoDS_Final_Project_B_Classical.pdf](docs/FoDS_Final_Project_B_Classical.pdf) (25 pages).
  `docs/SPEC.md` is an incomplete Hebrew translation. Wherever they differ, the PDF wins. Read the PDF pages behind
  any task before you start it.
- **Target: the top grade.** Assume an expert, possibly AI, grader reads the code, the saved results, the report and
  the git history. Its criteria (PDF p.25): time availability, chronological evaluation, understanding and
  implementation of the five methods, justified choices, accurate uncertainty and diagnostics, dashboard
  usability, reproducibility, evidence-based written reasoning, and **checked** AI-assisted development.
  There is no oral defence. Only the submitted material counts.
- **What is left, for each person: [docs/remaining_tasks.md](docs/remaining_tasks.md).** When your human asks what to do
  next, run `git pull` and answer from that file for that person. The code and the report are complete: do not
  redraft a section, and do not take the open GitHub issues as the task list. Report edits still follow §7 below.
- Tasks, owners and status: [PROJECT_PLAN.md](PROJECT_PLAN.md) §3. Team decisions: §7 (also in `config.json`).
  Every output file and column: [docs/outputs.md](docs/outputs.md). Before planning, check `git log` and
  `gh pr list` to see the current state.

## 2. How to work: critical, thorough, no assumptions

1. **Quote the requirement.** For every change, name the PDF page and sentence it serves. If you cannot find one,
   ask your human whether the change is needed.
2. **Verify, don't assume.** Check behaviour on the real `data/raw/hour.csv`, not only on synthetic stand-ins.
   Read the code you depend on instead of guessing its interface.
3. **Be your own harshest reviewer.** Before you call anything done, ask what an expert grader would criticise
   (unjustified choice, unexplained number, missing label, warning in the output, untested edge case) and fix it,
   or report it to your human. "Technically compliant" is not enough: every choice must be defensible in the
   report.
4. **Report results honestly.** Give the exact command and the real outcome. If a check fails or something was
   skipped, say so. Never present an estimate as a measurement.
5. **Stop and ask** when a requirement is ambiguous, when a team decision (§7) would change, or when the work belongs
   to someone else's open task. Don't pick a silent default.

## 3. Rules that must never break (PROJECT_PLAN.md §0)

1. **No leakage.** `casual`, `registered` and `instant` never enter a model. The count and weather of the target hour
   *t*, and of any later hour, are never read when building inputs.
2. **History is looked up by exact timestamp** (`t - k hours`), never by row position, `shift()` or rolling over rows.
   The file is missing 165 hours.
3. **A missing hour is not zero.** No target row is invented. A missing history value gets the **training** median
   and a missing flag.
4. **Fit on training only:** medians, encoding, scaling, histogram bins, coefficients. Validation is used only to
   choose. Test is used only to report, after `freeze_selection` has written the frozen `config.json`.
5. **Frozen models.** The app never retrains. Its forecast must equal `artifacts/predictions.csv` within
   `prediction_tolerance` (checked for every test hour and model in `checks/test_runtime_forecast.py`).

## 4. How the code is organised (keep it this way)

| Module | Responsibility | Notes |
| --- | --- | --- |
| `data.py` | load, clean, audit (`data_audit.csv`) | cleaning rules in `config.json → data_quality` |
| `features.py` | calendar and history inputs, `Preprocessor` | `build_raw_features`, `Preprocessor.fit/transform/impute/save/load` |
| `models.py` | the five models, `Forecast` | built as `Cls(**params)`; `point` clipped, `raw_mean` never clipped |
| `metrics.py` | MAE, RMSE, Poisson NLL, coverage, width, residuals, histogram/TV | |
| `train_evaluate.py` | the offline pipeline | reaches modules only through `Toolkit`. Order: audit → features → Preprocessor (train) → search (validation) → experiments (validation) → **freeze** → save, reload, verify → replay |
| `app.py` | the dashboard | reads saved files only; **computes no score**; reads CSV with `float_precision="round_trip"`; builds forecast inputs from `known_at_issue_time` (hours t−168h…t−1h plus the target's calendar fields) |
| `checks/` | pytest checks | a new behaviour gets its check **in the same PR** |

- `artifacts/` is committed. Regenerate it only in a separate PR named `artifacts: regenerate`, never from a feature
  branch. A run takes about 8 s. On one machine it is reproducible byte for byte, except `train_seconds` (compare
  with `git diff --ignore-cr-at-eol`, since Windows writes CRLF). On another machine the last floating-point digits
  may differ (at most 1e-11 for the linear models in Or's check). Poisson differed by up to 0.03 with the old solver
  and by less than 5e-12 with the exact one, on two other computers (see `docs/checks_record.md`).
- If you change an output file or column, update `docs/outputs.md` and `scripts/make_dummy_artifacts.py` in the same PR.
- Screens can be built against placeholder data: `python scripts/make_dummy_artifacts.py`, then
  `FDS_ARTIFACTS_DIR=artifacts_dummy streamlit run app.py`. The real data is in `artifacts/`.

## 5. Before you open a pull request

Run all of these, and paste the real results into the PR description:

```
python -m pytest checks -W error::UserWarning     # must end with 0 failed and 0 skipped
python -m ruff check .                            # must be clean
python train_evaluate.py --config config.json     # only if pipeline code changed: compare outputs, then discard
```

Windows: plain `python` outside the venv may open the Microsoft Store. Use `.venv\Scripts\python` or `py -3.13`.

The PR description says which PDF requirement it serves (page), what changed, how it was verified on the real data,
and anything the report should mention.

## 6. Git and teamwork

- **Never push to `main`.** Branch `<name>/<task-id>-<topic>` (`or/`, `doron/`, `ariel/`), one task per PR, normal merge
  (not squash). Commit messages start with the task id: `[5.5] ...`.
- **Stacked PRs:** before merging with `--delete-branch`, run `gh pr list --base <branch>` and retarget the children
  to `main` first. Otherwise GitHub closes them.
- **Ownership:** each file has an owner (PROJECT_PLAN.md §1). To change someone else's file or take their task,
  your human agrees it with the owner first. The owner then reviews the PR.
- **Reviews are evidence.** A real review comments on correctness against the PDF, names what was run, and asks for
  changes when needed. Rubber-stamp approvals are worthless to the grader.
- **No GitHub notifications on your human's behalf:** no `@mentions`, no assigning people, no review requests, and no
  `#123` references to issues assigned to someone else. Tell your human instead.
- **Decisions in PROJECT_PLAN.md §7 change only with the team's agreement**, in a PR that updates §7 and `config.json`
  together and states the reason (with validation numbers, never test numbers).

## 7. The report, `ai_log.md` and anything with numbers

- **Every number comes from a saved file** in `artifacts/` (or a command whose output is shown). Do not round silently,
  and never invent a number, an event or a weather cause (PDF p.21). Keep observed facts separate from hypotheses.
- **The report is drafted together with an assistant, and the students own every word** (changed 2026-11-26: Ariel
  and Doron report that the lecturer permitted AI-assisted drafting of the report; keep his written confirmation).
  The grade still depends on demonstrated understanding, so the process is fixed:
  1. The assistant drafts one section at a time, using only numbers from saved files and claims checked against the
     PDF, and marks every hypothesis as one.
  2. It explains the section to the student who owns it: the method, each number and where it comes from, and what
     is fact and what is hypothesis.
  3. The student reviews, asks, corrects or rejects. Nothing is committed before the owner approves it, and the
     commit message names who approved it.
  4. Report chapter 1 states that the report was drafted with an AI assistant and reviewed and corrected by the team.
  - A student's correction or rejection of a draft is a real `ai_log.md` record. Write it when it happens.
  - Do not draft a section for a student who is not taking part. Their section waits for them.
- **Do not decide anything using test results.** Selection and settings use validation only. If a test result
  reveals a problem, the fix must be justified by the method and by validation evidence, and the report says how it
  was found.
- **`ai_log.md` (PDF p.24): only real interactions.** It needs at least 6 records (2 design, 2 implementation,
  2 checking/debugging), and at least 2 must be a rejected or corrected proposal.
  - Quote the prompt and the reply exactly, in the original language, with an English translation.
  - Write the record when the interaction happens. Never reconstruct one, invent one, or reuse the PDF's `shift()`
    example.
  - An assistant may help format a record from the actual conversation. It must never make up its content.

## 8. Known results worth knowing (validation unless stated; check `artifacts/` for current values)

These are the numbers at the time of writing. Always re-read `artifacts/` before you quote any of them.

- Default model: Ridge. Test MAE: baseline 115.8, Ridge 49.0, Lasso 49.0, Bayesian 49.0, Poisson 86.6.
- History experiment: calendar-only Ridge MAE 115.2, full 50.2, difference +64.9.
- Poisson is weak, because the history inputs enter linearly inside the log link and the counts are overdispersed.
  Test coverage 23% / 35%.
- Bayesian: σ² is estimated on training (decision 1, revised), and test coverage is 72% / 84%. Validation residual
  variance is about 2.25 times the training value.
- The required inputs are exactly collinear: each one-hot block sums to one, like the intercept;
  `workingday + holiday` equals the sum of `weekday=1..5`; the four `previous_hour_*__missing` flags are identical.
  So a single coefficient in those groups is not interpretable.
