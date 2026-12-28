# What is left, and who does it

State of 2026-12-28: the project was submitted (#47 closed on 2026-12-16) and graded 97/100. The lecturer's
assessment asks for three improvements, and a corrected resubmission is allowed (reported by Doron). #133 (Doron)
made the three improvements and is merged. #134 (Or) puts the recording's validation-MAE caption in ranking order and
adds the recording made after #133. Left: watch the new recording, merge #134, move the tag `v1.0` to that merge, and
resubmit (Ariel's table below).

State of 2026-12-04: the work is finished again. After an external review of `v1.0` (see `checks_record.md`), #125
(Doron), its follow-up (#126), the regenerated `artifacts/` (#127), Or's two fixes (#129, #130) and the recording made
after them are on `main`, and the tag `v1.0` was moved to the merge of this file's last change (it had marked `f64f82c`,
2026-12-03, and then `1926a4f`, 2026-12-04). Only the submission to
the lecturer is left. The second-machine runs
are recorded and in section 4.4. The reviews of 2026-11-30 to 2026-12-02 are done, and their numbers were recomputed
([checks_record.md](checks_record.md)). Submission: 2026-12-17.

**For an AI assistant:** when your human asks "what do I have to do?", answer from this file for that person only, in
the order given. Check first what was already done (`git log`, `gh pr list --state all`, the reviews on the PR). The
open GitHub issues are **not** the task list: most of them describe finished work and are closed together in the team
session. Do not rewrite or redraft a report section: all of them are finished. If a review finds a real error, open a
small PR with the fix, and rebuild the PDF (see the last section). Reviews are written from the person's own GitHub
account, in their own judgement; the assistant prepares and explains, it does not approve.

## Doron

Nothing left. Done on 2026-12-04: the external review of `v1.0` and its fixes (#125), the approval of the new
sentence in section 3.1 (#127), and of the new recording. Done on 2026-12-01/02: the three corrections and the
as-installed run in #117 (merged), the approval of section 4.4, and the reviews of #116 and #118.

## Or

Nothing left. Done on 2026-12-04: the symmetry check that can fail (#129) and the source rows that follow the
date range (#130). Done on 2026-12-03: the change requests on #77 and #78 were closed with an approving review that names
the fixes (#99, #100, #102) and the numbers measured after them.

## Ariel

| # | Task | Done |
| --- | --- | --- |
| 1 | Submit the repository and the tag `v1.0` to the lecturer, and close #47 | done (#47 closed 2026-12-16) |
| 2 | Review #134 (it changes his `scripts/record_demo.py`), and merge it once Ariel, Or and Doron have watched the new recording | |
| 3 | Move the tag `v1.0` to the merge of #134, and resubmit to the lecturer | |

## Done on 2026-12-28

The lecturer's three requested improvements (#133, Doron, reviewed and merged by Or): the original and revised test
runs reported separately, with the revised one labelled exploratory (Table 2.5b and all four families' test MAE); the
Pearson statistic described as rising with both mean errors and excess variation (Table 4.2); and the validation MAE
to 4 decimals on Compare models. Then #134 (Or): the recording caption in ranking order, and the recording made a
fourth time.

## Done on 2026-12-04

The fixes of the external review (#125, Doron) and their follow-up (#126), `artifacts/` regenerated for the baseline's
training time with Table 3.1 and the PDF (#127), the recording made again (#128), Or's symmetry check (#129) and
source rows of the chosen date range (#130), the recording made a third time and watched by Ariel, Or and Doron, and
the tag `v1.0` moved to the final commit.

## Done on 2026-12-03

The README runs the checks before the optional pipeline rerun (#122; found in a clean-clone check, see `checks_record.md`),
a note on the order of Doron's 2026-11-30 run (#123), Or's two change requests closed, and the tag `v1.0`.

## Done on 2026-12-02

The team review session (all chapters approved; the penalty grids kept, see `checks_record.md`), the final check from a
clean clone, and the closing of the issues of finished tasks. The tag was set and then removed (see the top).

## What is left in percent

From the fixed weights of the 51 tasks of PROJECT_PLAN §3 (141 points in all; 140.5 done, 99.6%).

| Task | Points | Percent | Who |
| --- | ---: | ---: | --- |
| 7.8 Submission (the tag is done) | 0.5 | 0.4% | Ariel |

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
