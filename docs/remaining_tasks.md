# What is left, and who does it

State of 2026-12-04: reopened after an external review of `v1.0` (see `checks_record.md`). #125 (Doron) and its
follow-up are on `main`; still to do: regenerate `artifacts/` for the new baseline training time, record the video
again, and move the tag `v1.0` to the final commit. The second-machine runs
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

Nothing left. Done on 2026-12-03: the change requests on #77 and #78 were closed with an approving review that names
the fixes (#99, #100, #102) and the numbers measured after them.

## Ariel

| # | Task | Done |
| --- | --- | --- |
| 1 | Approve the `artifacts: regenerate` PR (new baseline time; report cells and PDF) | |
| 2 | Watch the new recording with Or and Doron before it is committed | |
| 3 | Approve moving the tag `v1.0` to the final commit | |
| 4 | Submit the repository and the tag `v1.0` to the lecturer, and close #47 | by 2026-12-17 |

## Done on 2026-12-03

The README runs the checks before the optional pipeline rerun (#122; found in a clean-clone check, see `checks_record.md`),
a note on the order of Doron's 2026-11-30 run (#123), Or's two change requests closed, and the tag `v1.0`.

## Done on 2026-12-02

The team review session (all chapters approved; the penalty grids kept, see `checks_record.md`), the final check from a
clean clone, and the closing of the issues of finished tasks. The tag was set and then removed (see the top).

## What is left in percent

From the fixed weights of the 51 tasks of PROJECT_PLAN §3 (141 points in all; 140.0 done, 99.3%).

| Task | Points | Percent | Who |
| --- | ---: | ---: | --- |
| 7.8 Tag `v1.0` (to be moved) and submission | 1.0 | 0.7% | Ariel |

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
