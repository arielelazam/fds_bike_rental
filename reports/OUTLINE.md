# Report outline: owners, dates, requirements and evidence

The skeleton of `reports/report.pdf`. It lists what each chapter must cover (with the PDF page), where the evidence
is (saved file, app panel, check) and the key numbers. **It contains no report text.** The chapters are drafted
section by section with the assistant and reviewed, corrected and approved by the section's owner before any commit
(AGENTS.md §7, changed 2026-11-26).

Rules for every chapter:
- Every number comes from a file in `artifacts/` or from a command whose output is shown. Re-read the file before
  quoting. The numbers below were read from `artifacts/` on 2026-11-26 (commit `f6673af`); the Poisson numbers were
  updated on 2026-11-28, after the exact-solver fix and the regeneration of `artifacts/`.
- Keep observed facts apart from hypotheses. Never invent an event or a weather cause (PDF p.21).
- Selection and settings rest on validation. Test results are reported, never used to choose.
- Refer to the app panel that shows each result (PDF p.25: "Refer to the corresponding app panels and saved results").
- Figures: run `python scripts/make_figures.py` (a few seconds; it reads only `artifacts/`). It writes the PNG files
  and an index, `reports/figures/README.md`, naming each figure's source file and app panel. The folder is
  git-ignored, so regenerate locally rather than editing or committing a figure.
- Assembly: `python scripts/build_report.py` joins the five chapter files in order, drops the draft comments,
  typesets the formulas with KaTeX and prints `reports/report.pdf` with headless Chrome or Edge (needs the figures
  and a network connection for KaTeX). `--html-only` writes `reports/report.html` without printing.

**Status 2026-11-29: every section is written and on `main`, and `report.pdf` is built.** This outline is kept as the
requirement checklist and as a record of how the report was written. What is left is in
[docs/remaining_tasks.md](../docs/remaining_tasks.md). The tables of steps and dates below are history.

## Drafting order (agreed 2026-11-26)

Each step follows AGENTS.md §7: the assistant says what the PDF asks for, drafts the section, explains it, and the
owner corrects or approves before the commit. A correction by the owner goes into `ai_log.md`.

| Step | Section | Works with the assistant | Note |
| --- | --- | --- | --- |
| 1 | 3.3 Lasso experiment (p.18) | Doron | |
| 2 | 3.4 History experiment (p.19) | Doron | |
| 3 | 2.4–2.6 Models, selection, Bayesian example (pp.8–13) | Ariel | the base chapter 3 rests on |
| 4 | 3.1–3.2 Point errors, Poisson score, coverage (pp.14, 16–17) | Ariel | |
| 5 | Chapter 1, including the AI-assistance statement (pp.2, 15, 22, 25) | Ariel | rewrite of the #62 draft |
| 6 | 2.1–2.3, 3.5–3.6, chapter 4 | Or | only with Or taking part |
| 7 | Cross-review against `artifacts/` and the PDF; assemble `report.pdf` | all | |
| 8 | Recording, final README links, clean run, tag `v1.0` | Ariel | |

## Owners and dates

Each chapter is a Markdown file in `reports/`, assembled into `report.pdf` at the end. The task split is the one
agreed on 2026-11-26 (Doron keeps 7.3 in part; Ariel takes the models part of 7.2). **Updated 2026-11-28:** by
agreement, Doron wrote sections 2.4–2.6, all of chapter 3 and chapter 4; the Writer column below shows who wrote
each part.

| Part | File | Writer | Reviewer | Draft | Reviewed |
| --- | --- | --- | --- | --- | --- |
| 1 Application and design | `chapter1_application_and_design.md` | Ariel | Or | 2026-12-03 | 2026-12-08 |
| 2.1–2.3 Data, periods, inputs, preprocessing | `chapter2_data_and_modelling.md` | Or | Doron | 2026-12-03 | 2026-12-08 |
| 2.4–2.6 Models, selection, Bayesian example | `chapter2_models.md` | Doron | Or | 2026-12-05 | 2026-12-08 |
| 3.1–3.2 Point errors, Poisson score, coverage | `chapter3_results.md` | Doron | Or | 2026-12-05 | 2026-12-10 |
| 3.3–3.4 Lasso experiment, history experiment | same file | Doron | Or | 2026-12-05 | 2026-12-10 |
| 3.5–3.6 Count distribution, errors and residuals | same file | Doron | Or | 2026-12-05 | 2026-12-10 |
| 4 Limitations and improvements | `chapter4_limitations.md` | Doron | Or | 2026-12-06 | 2026-12-10 |

After that: final text 2026-12-13 · `report.pdf` assembled (Ariel) 2026-12-14 · recording 2026-12-15 ·
final README and tag `v1.0` 2026-12-16 · submission 2026-12-17.

A review is a real review: check every number against `artifacts/`, every claim against the PDF, and comment in the
PR. Agree on reviews in the team chat, not through GitHub requests.

---

## Chapter 1: Application and design (PDF p.25 §2, first bullet)

| Must cover | PDF | Evidence |
| --- | --- | --- |
| The task: hourly forecast, issue time, what may be known | p.2, p.3 | `data.py`, `features.py` docstrings |
| The four screens and what each is for | p.2, pp.3–21 | `app.py` → `PAGES`; the running app |
| Code organisation; inputs/outputs of the key module interfaces | p.22 §1, p.25 | AGENTS.md §4 table; `docs/outputs.md` |
| How input construction excludes target outcomes | p.22 | `app.known_at_issue_time`; `checks/test_leakage_and_missing.py` |
| Two implemented design choices, each against an alternative | p.25 | candidates: exact-timestamp lookup vs row shift; runtime forecast from saved models vs reading `predictions.csv`; app reads only saved files vs computing metrics |
| Walk-through of one actual forecast: input sources, output, revealed outcome, error | p.2, p.15 | screen 2 at 2012-08-01 08:00; `checks/test_runtime_forecast.py` |

Key numbers (2012-08-01 08:00, PDF p.15 example, `predictions.csv`): actual **681**. Ridge (default) point
**664.377497**; Bayesian **664.366097**, 80% [602.04, 726.69]; Poisson **1018.401723**, 80% [978, 1059]; baseline
**392.003030**. Inputs (screen 2 → Inputs used): 487, 760, 788, 300.4167, 0.64, 0.83, 0.1343, weekday 3.

Gaps: none open. Chapter 1 was rewritten in #103; 1.7 states how the report was produced (AGENTS.md §7).

## Chapter 2: Data and modelling (PDF p.25 §2, second bullet)

| Must cover | PDF | Evidence |
| --- | --- | --- |
| Target, hourly availability assumption, excluded fields | p.3 | `data.py`; screen 1 → Field definitions |
| Audit findings; duplicate / invalid-row rule; how missing hours affect inputs | p.4 | `data_audit.csv`; screen 1 §2 |
| Chronological periods and their counts; fixed parameters vs evolving history | p.5 | `config.json` → `periods`; `data_audit.csv` |
| Why each input is available at issue time | p.6 | `features.py`; `inputs.csv` (`__source`) |
| Missing-input rule and preprocessing, fitted on training only | p.7 | `models/preprocessing.json`; decisions 3, 4 (PROJECT_PLAN §7) |
| Baseline: grouping rule and fallback | p.8 | `models/baseline_table.csv` |
| Ridge / Lasso / Poisson / Bayesian definitions and selected settings | pp.9–12 | `models.py`; `config.json` → `selected` |
| Bayesian: candidate α, σ² estimated on training (decision 1), the search procedure | p.11, p.13 | `validation_results.csv`; PROJECT_PLAN §7 decision 1; ai_log entry 8 |
| Validation-based default and tie rule; test vs validation | p.13 | `config.json` → `default_model`; screen 3 §1 |
| One actual Bayesian predictive mean/variance calculation | p.12, p.25 | `predictions.csv`; `models/bayesian_posterior_*.csv` |

Key numbers:
- Audit (`data_audit.csv`): train 11,664 expected / 11,539 observed / 125 missing; validation 2,208 / 2,208 / 0;
  test 3,672 / 3,632 / 40; all 17,544 / 17,379 / 165. Duplicates 0, excluded rows 0.
- Selected settings and validation MAE (`validation_results.csv`, 2,208 hours): baseline 123.884706; ridge α=0.01
  **50.228369**; lasso α=0.001 50.231254; poisson α=1e-05 83.960854; bayesian α=0.0001, σ²=2349.132948
  50.230174. Default: **ridge**. Ridge, Bayesian and Lasso differ by less than 0.003 MAE on validation.
- Bayesian example, 2012-08-01 08:00: mean 664.366097, σ² (noise) 2349.132948, φᵀSφ (coefficients) 15.890936,
  total 2365.023883, 95% [569.05, 759.68], actual 681.
- Collinear inputs (one-hot blocks + intercept; workingday + holiday = Σ weekday 1–5; four identical
  previous-hour missing flags): `docs/outputs.md`, end of the models section.

Gaps: none open. `checks/test_report_numbers.py` compares the tables of 2.1–2.6 with their sources.

## Chapter 3: Results (PDF p.25 §2, third bullet)

| Section | Must cover | PDF | Panel / file |
| --- | --- | --- | --- |
| 3.1 | Five-model MAE/RMSE against the baseline; validation selection vs test ranking | p.16 | screen 3 §1; `metrics.csv` |
| 3.2 | Poisson probability score; coverage and width for Poisson and Bayesian (80/95, by hour, by workingday), read against each model's variance assumption | pp.14, 17 | screen 3 §2; screen 4 → Interval coverage; `metrics_coverage.csv` |
| 3.3 | Lasso: selected penalty, its MAE against sparsity, examples of coefficients that change or become zero | p.18 | screen 4 → Regularisation; `lasso_path.csv` |
| 3.4 | Calendar-only vs full-input Ridge: improvement and by how much; what it does not establish | p.19 | screen 4 → History experiment |
| 3.5 | Count-distribution TV: ranges that changed most, related to validation performance | p.20 | screen 1 §3; `count_distribution.csv` |
| 3.6 | Largest errors and residuals by hour (pattern; cases go to chapter 4) | p.21 | screen 4 → Largest errors, Residuals by hour |

Key numbers:
- Test, 3,632 hours (`metrics.csv`): MAE / RMSE — baseline 115.818283 / 162.581074; ridge **48.955504** /
  73.415255; lasso 48.961218 / 73.419186; poisson 86.630251 / 174.703755; bayesian 48.956899 / 73.416692.
  Poisson mean −log P(Y=y|μ) **25.714439**.
- Coverage, test (`metrics_coverage.csv`, all hours): Poisson 80% **23.46%** (width 37.47), 95% 34.77% (57.27);
  Bayesian 80% **72.30%** (124.58), 95% 83.65% (190.52). By workingday, Poisson 80%: 17.96% (0) vs 26.09% (1).
- Lasso (`validation_results.csv`): α 0.001 → 10; non-zero coefficients 54, 52, 42, 21, 14, 4, 3; validation MAE
  50.2313 → 57.3421. Selected α = 0.001, the smallest tested value. Zero tolerance 1e-10.
- History (`config.json` → `history_experiment`): calendar-only 115.169010 (α=0.01), full 50.228369 (α=0.01),
  difference **+64.940641**.
- TV (`count_distribution.csv`): **0.2846**, 11,539 training vs 2,208 validation hours. Largest shifts: [0, 30.45)
  23.87% → 15.63%; overflow [609, ∞) 1.01% → 9.15%.
- Residuals by hour, Ridge (`metrics_residuals_by_hour.csv`): largest means at 07:00 +50.08, 08:00 +45.86,
  09:00 −45.39, 17:00 +36.34 (n = 151–152 each).

Gaps: none open. The dispersion figures are reproduced by `scripts/report_diagnostics.py`; the explanation of Poisson's
weakness is marked as a hypothesis.

## Chapter 4: Limitations and improvements (PDF p.25 §2, fourth bullet)

| Must cover | PDF | Evidence |
| --- | --- | --- |
| Three actual cases from the ten-largest-error table: timestamp, actual, prediction, error, inputs; facts vs hypotheses | p.21 §3 | screen 4 → Largest errors; `inputs.csv`; `hour.csv` |
| At least two concrete failure modes, each with a change, the affected code and how a validation exercise would test it | p.21, p.25 | residual pattern; coverage; Poisson |
| Assumptions (hourly availability, count approximation by a Gaussian, Poisson variance = mean) | pp.3, 12, 17 | |
| The executed correctness checks: time availability and uncertainty calculations | p.23, p.25 | `checks/`; `docs/checks_record.md` |

Candidate material (to verify, not conclusions):
- 2012-10-02 08:00: actual 134, Ridge 547.80, error −413.80; `weathersit` = 3 recorded 06:00–11:00 but not a model
  input (ai_log entry 10).
- Ten largest Ridge errors: screen 4 → Largest errors (07:00–09:00 and 16:00–19:00 dominate).
- Failure-mode candidates: morning-peak bias (residuals 07:00–09:00); Poisson mean inflation and overdispersion;
  Bayesian under-coverage (validation residual variance about 2.25 × training).

---

## Requirement checklist ("In the report" sentences in the PDF)

| PDF | Requirement | Chapter |
| --- | --- | --- |
| p.2 | Explain one complete replay | 1 |
| p.3 | Target, hourly availability assumption, excluded fields | 2.1 |
| p.4 | What the audit found; how missing hours affected input construction | 2.1 |
| p.5 | Period counts; fixed learned parameters vs evolving history | 2.1 |
| p.6 | Why each input is available at issue time | 2.2 |
| p.7 | The transformation and its training-only fit | 2.3 |
| p.8 | Baseline grouping rule, fallback, other models relative to it | 2.4, 3.1 |
| p.9 | Penalty choice, zero coefficients, observed performance; signs are not causal | 2.4, 3.3 |
| p.10 | Count-law assumption, selected penalty, whether intervals are adequate | 2.4, 3.2 |
| p.11, p.13 | Bayesian estimation/search procedure and candidates | 2.5 |
| p.12 | Count approximation of the Gaussian; negative endpoints kept | 2.5 |
| p.12, p.25 | One predictive mean/variance calculation from an actual input | 2.6 |
| p.13 | Justify the default; test vs validation | 2.5, 3.1 |
| p.14 | Predictive distribution; nominal vs observed coverage | 3.2 |
| p.15 | Walk through one replay: provenance, forecast, intervals, outcome, error | 1 |
| p.16 | Models vs baseline; MAE vs RMSE; validation selection vs test ranking | 3.1 |
| p.17 | Coverage and width in light of the variance assumptions | 3.2 |
| p.18 | Selected penalty, error vs sparsity, actual coefficients that change or become zero | 3.3 |
| p.19 | Whether the extra inputs improved validation error, and by how much | 3.4 |
| p.20 | Ranges that changed most, related to validation performance | 3.5 |
| p.21 | Three cases; what the model missed; evidence vs hypotheses; improvement and its test | 4 |
| p.22 | Code organisation; how input construction excludes outcomes | 1 |
| p.23 | Checks that establish time availability and uncertainty calculations | 4 |
| p.25 | Two design choices against alternatives | 1 |
| p.25 | Readable figures and tables, with references to measured results | all |
