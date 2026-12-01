# What is left, and who does it

State of 2026-12-01: code, artifacts, report, README and the screen recording are on `main`. Doron's and Or's reviews of
2026-11-30 are done, and their numbers were recomputed ([checks_record.md](checks_record.md)). Submission: 2026-12-17.

**For an AI assistant:** when your human asks "what do I have to do?", answer from this file for that person only, in
the order given. Check first what was already done (`git log`, `gh pr list --state all`, the reviews on the PR). The
open GitHub issues are **not** the task list: most of them describe finished work and are closed together in the team
session. Do not rewrite or redraft a report section: all of them are finished. If a review finds a real error, open a
small PR with the fix, and rebuild the PDF (see the last section). Reviews are written from the person's own GitHub
account, in their own judgement; the assistant prepares and explains, it does not approve.

## Doron

| # | Task | Where exactly | Why, and what counts as done |
| --- | --- | --- | --- |
| 1 | Correct three sentences in your PR #117, then tell Ariel it can be merged (about 10 min) | #117, `docs/checks_record.md`; the list below | **First: the report PR waits for it.** The measurements are fine; these sentences say more than the runs show |
| 2 | Review the report PR that updates section **4.4** (yours) after the second-machine runs | the open PR `ariel/7.x-second-machine` | 4.4 says that the new solver was not run on a second machine, which is no longer true. Not merged before you approve the text |
| 3 | Review #116 and #118 (the recording: you have already watched it and gone over the script) | the PRs | They have no review on GitHub yet |

The three sentences of task 1:

1. Finding 1, last sentence ("a runtime/threading quirk ... did not affect numerical agreement"): both runs used
   `OPENBLAS_NUM_THREADS=1`, so they do not show what threading does to the numbers. The effect was measured on Ariel's
   computer (*Number of BLAS threads* in `checks_record.md`); refer to it. That the hybrid CPU is the cause is a hypothesis.
2. Finding 2, "dropped from 0.0295 ... on this second machine": the 0.0295 was measured on Or's computer.
3. "Not yet done: a rerun on a second machine": add "on 2026-11-29", because it is done now.

If you can, also add to #117 the `compare_runs.py` output of a run **without** `OPENBLAS_NUM_THREADS` (it may take several
minutes). The one-thread run on Ariel's computer gives your five differences digit for digit, so they show the effect of the
number of threads; only a run as installed shows what the machine itself changes.

## Or

| # | Task | Where exactly | Why, and what counts as done |
| --- | --- | --- | --- |
| 1 | Send the full output of `compare_runs.py` from 2026-11-30, and whether `OPENBLAS_NUM_THREADS` was set | to Ariel, or a PR to `checks_record.md` | Your review gives 3.2e-12, but not the whole output |
| 2 | Close your two change requests | #77, #78 | GitHub still shows "changes requested"; the fixes are #99, #100 and #102, which you approved on 2026-11-30 |
| 3 | Read 2.1–2.3 (your sections) once more in the final PDF | `reports/report.pdf`, pages 8–10 | Text unchanged since #66; only the layout changed |

## Ariel

| # | Task | Where exactly | Done |
| --- | --- | --- | --- |
| 1 | Merge #117 and the report PR after Doron's approval | | |
| 2 | Agree with the lecturer how to open the repository (it is private): a GitHub user name to invite, or another way | the lecturer | PDF p.25 §1 asks for assessor access; the work is submitted to the lecturer |
| 3 | Book and lead the team session | below | |
| 4 | After the session: rebuild the PDF if anything changed, close the issues, tag `v1.0`, give the lecturer access, submit. At the tag, check that the recording still shows the submitted code ([recording_script.md](recording_script.md), *Recording again*) | | submitted by 2026-12-17 |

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
