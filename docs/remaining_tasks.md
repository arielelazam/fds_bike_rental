# What is left, and who does it

State of 2026-11-29, `main` at `e39aa4a`: code, artifacts, report (`reports/report.pdf`) and README are on `main`, no pull
request is open, 276 checks pass. Submission: 2026-12-17.

**For an AI assistant:** when your human asks "what do I have to do?", answer from this file for that person only, in
the order given. Check first what was already done (`git log`, `gh pr list --state all`, the reviews on the PR). The
open GitHub issues are **not** the task list: most of them describe finished work and are closed together in the team
session. Do not rewrite or redraft a report section: all of them are finished. If a review finds a real error, open a
small PR with the fix, and rebuild the PDF (see the last section). Reviews are written from the person's own GitHub
account, in their own judgement; the assistant prepares and explains, it does not approve.

A review can be written after a merge. Say what was checked, what was run and what came out, including "checked, correct".

## Doron

| # | Task | Where exactly | Why, and what counts as done |
| --- | --- | --- | --- |
| 1 | Review the report passages that changed after your approval (about 20 min) | #109: commits `f3c51ab`, `be40221`. #115 (commit `0e8585e`): sections **2.5**, **3.2** (first paragraph), **4.4** (the screen-checks sentence) | **First, and before submission.** Section 1.7 of the report says that the owner of each section reviewed and approved it. Your approvals cover earlier commits. Done: a review on #109 and on #115 |
| 2 | Turn the change request on #107 into an approval, if the fix is right | #107, commit `7f64ac2` (PROJECT_PLAN §8–9) | GitHub still shows "changes requested" on a merged PR |
| 3 | Review the later commits of #101 (`a7af4af`), #103 (`b05d79b`) and #110 (`b57bb95`, `67de2b2`) | the PRs | They changed after your approval |
| 4 | Review #111, #112, #113, #114 | new checks (period labels, report numbers, the app fits nothing) and the PDF layout | They were merged without a GitHub review |
| 5 | Last clean-environment run: new clone, new `.venv`, only the README commands | [checks_record.md](checks_record.md) §6.4 shows the format | Done: a new dated section in `checks_record.md` (PR), with the outcome, the times and every problem |
| 6 | Answer: on which computer did you run the checks with `OPENBLAS_NUM_THREADS=1`, and why? | tell Ariel | If it is a second machine, task 1 of Or can also be done there |

## Or

| # | Task | Where exactly | Why, and what counts as done |
| --- | --- | --- | --- |
| 1 | Run the pipeline on your computer and compare (about 5 min, commands below) | `main` | The Poisson solver fix was never run on a second machine, and section 4.4 says so. Done: the output sent to Ariel (or a PR), then 4.4 and `checks_record.md` are updated and the PDF is rebuilt |
| 2 | Review #99 and #100 | the Poisson solver and the regenerated artifacts | They answer your change request on the artifacts PR (#78) |
| 3 | Review #102 | the real-data check of the readable model files, the `posterior_sd` range in `docs/outputs.md` | They answer your findings on #77 |
| 4 | Review #103 | report chapter 1 | You are its planned reviewer |
| 5 | Read 2.1–2.3 (your sections) once more in the final PDF | `reports/report.pdf`, pages 8–10 | Text unchanged since #66; only the layout changed |

Commands for task 1, in PowerShell, in a clone of `main` with the environment installed (`artifacts/` is not touched):

```powershell
.venv\Scripts\python -c "import json,pathlib; c=json.loads(pathlib.Path('config.json').read_text(encoding='utf-8')); c['output_dir']='run_check'; pathlib.Path('config_check.json').write_text(json.dumps(c), encoding='utf-8')"
.venv\Scripts\python train_evaluate.py --config config_check.json
.venv\Scripts\python scripts/compare_runs.py run_check
Remove-Item -Recurse run_check, config_check.json
```

Report the whole output of the third command, the Python version it prints, and the computer.

## Ariel

| # | Task | Where exactly | Done |
| --- | --- | --- | --- |
| 1 | Final screen recording, about 3 minutes, from `main` | [recording_script.md](recording_script.md) | link in README |
| 2 | Book and lead the team session | below | |
| 3 | After the session: rebuild the PDF if anything changed, close the issues, tag `v1.0`, give the assessors access, submit | | submitted by 2026-12-17 |

## All three: the team session, before the tag (proposed 8–12 December)

Everyone checks what they did not write. Each finding is written down with what was checked, the command and the result.
A real finding is fixed in a PR reviewed by the person who found it, and recorded in `checks_record.md`. A correction of
something the assistant wrote is a real `ai_log.md` record: write it when it happens. Test numbers never change a choice.

| Person | Checks |
| --- | --- |
| Or | chapters 1, 3 and 4 against `artifacts/`, on your own computer |
| Doron | chapters 1 and 2.1–2.3 |
| Ariel | 2.4–2.6, chapters 3 and 4, and the four screens of the app against the report |
| Together | [requirements_traceability.md](requirements_traceability.md) row by row against the assignment PDF; the open question below; closing the issues (each owner confirms their own) |

**Open question for the session.** In every model the smallest tested penalty was selected (2.5).
`python scripts/penalty_sensitivity.py` (validation only) shows that smaller ones would gain less than 0.003 MAE in any
model, and that Ridge stays lowest. Keep it as it is, or extend the grids? The second is a decision under
PROJECT_PLAN §7 (all three agree, validation numbers only) and means new artifacts, new numbers in the report and a new PDF.

## What is left in percent

From the fixed weights of the 51 tasks of PROJECT_PLAN §3 (141 points in all; 137.2 done, 97.3%).

| Task | Points | Percent | Who |
| --- | ---: | ---: | --- |
| 7.6 Screen recording (the script is counted already) | 2.4 | 1.7% | Ariel |
| 7.7 README: the recording link | 0.4 | 0.3% | Ariel |
| 7.8 Tag `v1.0`, assessor access, submission | 1.0 | 0.7% | Ariel, after the session |
| **Total** | **3.8** | **2.7%** | |

The reviews, the second-machine run, the clean run and the session have no weight of their own, because their tasks were
counted when first done. They are still needed: they are what makes the work "checked" for the grader (PDF p.25).

## Rebuilding the PDF after a correction

```powershell
.venv\Scripts\python -m pytest checks -W error::UserWarning     # 0 failed, 0 skipped
.venv\Scripts\python scripts/make_figures.py
.venv\Scripts\python scripts/build_report.py --version v1.0
```

Look at every page that changed, then commit `reports/report.pdf` in the same PR as the correction. After regenerating
`artifacts/`, `checks/test_report_numbers.py` names every number of the report that has to change.
