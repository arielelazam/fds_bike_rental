# What is left, and who does it

State of 2026-12-02: code, artifacts, report, README and the screen recording are on `main`, and the second-machine runs
are recorded and in section 4.4. The reviews of 2026-11-30 to 2026-12-02 are done, and their numbers were recomputed
([checks_record.md](checks_record.md)). Submission: 2026-12-17.

**For an AI assistant:** when your human asks "what do I have to do?", answer from this file for that person only, in
the order given. Check first what was already done (`git log`, `gh pr list --state all`, the reviews on the PR). The
open GitHub issues are **not** the task list: most of them describe finished work and are closed together in the team
session. Do not rewrite or redraft a report section: all of them are finished. If a review finds a real error, open a
small PR with the fix, and rebuild the PDF (see the last section). Reviews are written from the person's own GitHub
account, in their own judgement; the assistant prepares and explains, it does not approve.

## Doron

Nothing before the team session. Done on 2026-12-01/02: the three corrections and the as-installed run in #117 (merged),
the approval of section 4.4, and the reviews of #116 and #118.

## Or

| # | Task | Where exactly | Why, and what counts as done |
| --- | --- | --- | --- |
| 1 | Send the full output of `compare_runs.py` from 2026-11-30, and whether `OPENBLAS_NUM_THREADS` was set | to Ariel, or a PR to `checks_record.md` | Your review gives 3.2e-12, but not the whole output |
| 2 | Close your two change requests | #77, #78 | GitHub still shows "changes requested"; the fixes are #99, #100 and #102, which you approved on 2026-11-30 |
| 3 | Read 2.1–2.3 (your sections) once more in the final PDF | `reports/report.pdf`, pages 8–10 | Text unchanged since #66; only the layout changed |

## Ariel

| # | Task | Where exactly | Done |
| --- | --- | --- | --- |
| 1 | Agree with the lecturer how to open the repository (it is private): a GitHub user name to invite, or another way | the lecturer | PDF p.25 §1 asks for assessor access; the work is submitted to the lecturer |
| 2 | Book and lead the team session | below | |
| 3 | After the session: rebuild the PDF if anything changed, close the issues, tag `v1.0`, give the lecturer access, submit. At the tag, check that the recording still shows the submitted code ([recording_script.md](recording_script.md), *Recording again*) | | submitted by 2026-12-17 |

## All three: the team session, before the tag (proposed 8–12 December)

Everyone checks what they did not write. Each finding is written down with what was checked, the command and the result.
A real finding is fixed in a PR reviewed by the person who found it, and recorded in `checks_record.md`. A correction of
something the assistant wrote is a real `ai_log.md` record: write it when it happens. Test numbers never change a choice.

| Person | Checks |
| --- | --- |
| Or | chapters 1, 3 and 4 against `artifacts/`, on your own computer |
| Doron | chapters 1 and 2.1–2.3 |
| Ariel | 2.4–2.6, chapters 3 and 4, and the four screens of the app against the report |
| Together | [requirements_traceability.md](requirements_traceability.md) row by row against the assignment PDF; the open question below; closing the 42 open issues (each owner confirms their own) |

**Open question for the session.** In every model the smallest tested penalty was selected (2.5).
`python scripts/penalty_sensitivity.py` (validation only) shows that smaller ones would gain less than 0.003 MAE in any
model, and that Ridge stays lowest. Keep it as it is, or extend the grids? The second is a decision under
PROJECT_PLAN §7 (all three agree, validation numbers only) and means new artifacts, new numbers in the report, a new PDF
and a new recording.

## What is left in percent

From the fixed weights of the 51 tasks of PROJECT_PLAN §3 (141 points in all; 140.0 done, 99.3%).

| Task | Points | Percent | Who |
| --- | ---: | ---: | --- |
| 7.8 Tag `v1.0`, assessor access, submission | 1.0 | 0.7% | Ariel, after the session |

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
