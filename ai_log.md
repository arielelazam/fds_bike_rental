# AI Usage Log

The assignment (PDF p.24) requires **≥ 6 records**: 2 × Design, 2 × Implementation, 2 × Checking/Debugging.
Each record gives the task, the prompt, a response excerpt, the decision, a code/change reference and the
verification that was actually run. **At least 2** records explain an AI proposal that we rejected or corrected.

Team rules:
- Write the record *when it happens*: copy the prompt and the reply immediately, not at the end of the project.
- Only real interactions. Do not reuse the PDF's `shift()` example (p.24 forbids copying it as evidence).
- Quote prompts in their original language. Hebrew prompts get an English translation underneath.

| # | Category | Author | Task | Rejected/corrected? | Status |
|---|----------|--------|------|---------------------|--------|
| 1 | Design | Or | 1.1/1.3 how the audit sees dropped rows | **Yes, corrected** (entry 5) | ✅ |
| 2 | Design | Doron | 5.5 layout and rules of the Inspect model behaviour screen | No (one detail corrected in implementation) | ✅ |
| 3 | Implementation | Ariel | 5.4 Compare models screen | No | ✅ |
| 4 | Implementation | Doron | 7.5 / 3.2 reproducible report diagnostics script and checks | No | ✅ |
| 5 | Checking | Or | Review of #61: running with warnings as errors | **Yes, corrected** | ✅ |
| 6 | Debugging | Ariel | 5.4 download-equals-display check | **Yes, corrected** | ✅ |
| 7 | Debugging | Or | 0.2 environment: install fails on Python 3.14 | No | ✅ |
| 8 | Checking | Ariel | Decision 1: how the Bayesian noise variance σ² is chosen | **Yes, rejected** | ✅ |
| 9 | Checking | Doron | 5.5 why Poisson intervals cover 23% instead of 80% | No | ✅ |
| 10 | Checking | Doron | 5.5 / 7.4 what the largest error (2012-10-02 08:00) does and does not show | No | ✅ |
| 11 | Checking | Or | 7.2 report: an AI-drafted hypothesis naming outside events | **Yes, corrected** | ✅ |

> Rejected/corrected requirement: entry 8 is a recommendation the human rejected after checking it against
> the PDF. Entries 5 and 6 are AI proposals corrected after a failing check (entry 1 is the proposal that
> entry 5 corrected). Entry 11 is an AI-drafted report claim removed by its owner
> after checking it against the PDF.

---

### Entry 1 — Design — how `audit` sees the rows that loading removed (tasks 1.1, 1.3)

- **Author:** Or
- **Date:** 2026-11-18
- **Task:** Implement `data.load_hourly` and `data.audit` (critical path). The pipeline calls
  `audit(load_hourly(path), periods)`, so `audit` receives data that is already clean, yet it must still report
  duplicates and invalid rows with their reasons. The design question: how does `audit` learn what was removed?
- **Prompt sent:**
  > לפני שמתחילים לממש את load_hourly ו-audit על הענף החדש, יש כאן בעיית תכנון: הפייפליין קורא ל-audit עם הפלט של load_hourly שכבר עבר ניקוי, אבל audit עדיין צריך לדווח על כפילויות ושורות שנזרקו. איך אפשר להעביר לו את המידע הזה בלי לשנות את החתימות של הפונקציות?

  *Translation:* "Before we start implementing `load_hourly` and `audit` on the new branch, there is a design issue:
  the pipeline calls `audit` with the already-cleaned output of `load_hourly`, yet `audit` still has to report
  duplicates and dropped rows. How can we pass that information to it without changing the function signatures?"
- **AI response (excerpt):**
  > The pipeline calls `audit(hourly, periods)` with the output of `load_hourly`, data that's already clean. But
  > `audit` also has to report duplicates and dropped rows, and by then they're gone. My fix, which leaves the
  > contract unchanged: `load_hourly` will record what it removed (timestamp and reason) in `df.attrs["dropped"]`,
  > and `audit` will read it from there. No signature changes, so nothing else in the code breaks.
- **Decision:** Accepted, because it keeps both signatures the pipeline already calls. I also kept the AI's rule
  order: the invalid-target filter runs *before* the duplicate rule, so a valid row is never dropped in favour
  of an invalid duplicate. **Later corrected (entry 5):** storing a DataFrame in `attrs` broke serialisation.
- **Code reference:** `data.py` (`clean_hourly`, `audit`), `checks/test_data.py`; commit `ff81e10`, PR #63.
- **Verification run:** `python -m pytest checks/test_data.py` → 11 passed. On the real `hour.csv`: 17,379 rows,
  unique sorted index, 165 missing hours (125 train, 0 validation, 40 test), 0 duplicates, 0 invalid counts.

---

### Entry 2 — Design — how the Inspect model behaviour screen is laid out (task 5.5)

- **Author:** Doron
- **Date:** 2026-11-26
- **Task:** Design screen 4, *Inspect model behaviour* (PDF pp.17–21). The PDF fixes most of its content; five
  choices were left: the layout, whether to add a coverage chart, how to show which Lasso coefficients become zero
  across penalties, the tie rule and row-opening mechanism for the largest errors, and the residual chart type.
- **Prompt sent:**
  > לפני שאנחנו מממשים את מסך 4 (Inspect model behaviour), תעבור על חמש הבחירות הפתוחות מול עמודים 17-21 במטלה ותציע לכל אחת את האופציה הכי ברורה ונוחה למשתמש, עם נימוק קצר. שים דגש במיוחד על ניווט נוח, על סדר קבוע בטבלת השגיאות הגדולות כשיש שוויון, ועל זה שהמסך רק קורא קבצים שמורים ולא מאמן מחדש.

  *Translation:* "Before we implement screen 4 (*Inspect model behaviour*), go over the five open choices against
  pages 17–21 of the assignment and recommend the clearest, most usable option for each with a short justification.
  Focus especially on easy navigation, deterministic ordering in the largest-errors table on ties, and keeping the
  screen read-only from saved files without retraining."
- **AI response (excerpt):** the AI proposed and justified all five choices, for example:
  > א. חמש לשוניות (tabs), בשמות של המטלה. *(ההמלצה שלי: מסך אחד ארוך קשה לניווט)*
  > **שוויון:** כשלשתי שעות יש אותה שגיאה מוחלטת, המטלה דורשת סדר קבוע. אני מציע: קודם השגיאה המוחלטת מהגדולה לקטנה, ובשוויון לפי השעה, מהמוקדמת למאוחרת.

  *Translation:* "A. Five tabs, named as in the assignment. (My recommendation: one long screen is hard to navigate.)
  Ties: when two hours have the same absolute error, the assignment requires a fixed order. I suggest: absolute error
  from largest to smallest, and on a tie by time, earliest first."

  The other three: a coverage-by-hour chart with the nominal line in addition to the required tables; a wide
  feature × penalty table with zeros marked and a filter for features that change; a bar chart of the 24 hourly mean
  residuals around zero. Rows of the largest-errors table open their details on click.
- **Decision:** Doron reviewed the five justified recommendations, approved them for implementation, and verified
  the resulting screen in the browser. All five were kept. One detail was **corrected** during implementation: zeros
  were initially to be shaded with a pandas `Styler`, but `Styler` imports matplotlib, which raised a
  `PyparsingDeprecationWarning` and failed `pytest -W error::UserWarning`. Zeros are now shown as `0`, with a "Zero
  at penalties α" column.
- **Code reference:** `app.py` → `page_inspect`, `_panel_coverage`, `_panel_regularisation` (`lasso_comparison`,
  `comparison_display`), `_panel_history`, `_panel_largest_errors` (`largest_errors`, `picked_rank`),
  `_panel_residuals`; `checks/test_inspect_screen.py`; commit `7ff0128`, on branch `doron/5.5-inspect-screen`.
- **Verification run:** `python -m pytest checks -W error::UserWarning` → **208 passed** in 170.77 s (0 failed,
  0 skipped; 29 of them new in `checks/test_inspect_screen.py`). `python -m ruff check .` → All checks passed!
  Manual check by Doron at `http://localhost:8502`: in *Largest errors*, clicking the third row changed the heading to
  "Selected hour: 2012-09-08 16:00–16:59 (Saturday) · rank 3 of 10 · Ridge regression", with that hour's details below.

---

### Entry 3 — Implementation — Compare models screen (task 5.4)

- **Author:** Ariel
- **Date:** 2026-11-12
- **Task:** Implement the *Compare models* screen (PDF pp.13 §4, 16 §3, 17 §1) from a design chosen in a previous
  exchange: a validation-selection table next to the full-test score table, a Poisson probability-score panel, and an
  actual-vs-predicted plot with CSV downloads.
- **Prompt sent:**
  > ממש את החלופה שבחרנו. המסך לא מחשב בעצמו אף מדד, רק מציג את מה שבקבצים. כתוב בדיקות שמוכיחות שהמספרים בטבלה זהים ל-metrics.csv, ושקובץ ה-CSV שמורידים מכיל בדיוק את השורות שמוצגות.

  *Translation:* "Implement the alternative we chose. The screen must not compute any metric itself, only display what
  is in the files. Write tests proving that the numbers in the table are identical to metrics.csv, and that the
  downloaded CSV contains exactly the rows that are displayed."
- **AI response (excerpt):**
  > **האפליקציה לא מחשבת אף מדד.** אם קובץ חסר, רק האזור שתלוי בו מציג הודעה.

  *Translation:* "The app computes no metric. If a file is missing, only the section that depends on it shows a message."

  The response also built every table, plot and download from saved files only. The displayed rows, the table and the
  downloaded CSV all come from one helper, `displayed_forecast_rows`, so the three cannot drift apart.
- **Decision:** Accepted as the implementation of 5.4. The two requirements stated in the prompt became executable tests,
  not just review points.
- **Code reference:** `app.py` (`validation_selection_summary`, `test_score_summary`, `displayed_forecast_rows`,
  `page_compare`), `checks/test_compare_models.py`; commit `190e4a0`, PR #52.
- **Verification run:** `python -m pytest checks/test_compare_models.py` → **11 passed, 1 skipped** (the skipped check
  waits for real artifacts). The tests assert exact equality between the displayed table and `metrics.csv`, and between
  the downloaded bytes, the displayed rows and the saved test rows, including a range that spans the 36-hour gap of
  2012-10-29/30.

---

### Entry 4 — Implementation — reproducible report diagnostics script and checks (tasks 7.5, 3.2)

- **Author:** Doron
- **Date:** 2026-11-26
- **Task:** Replace the ad-hoc one-off command that produced the secondary report diagnostics (Poisson Pearson
  dispersion, Bayesian residual-variance ratio vs. training $\sigma^2$, negative raw-mean and negative
  lower-bound counts, and Poisson forecast tail) with a tested, read-only script (`scripts/report_diagnostics.py`)
  so every number quoted in Chapter 3 comes from a reproducible repository command (`reports/OUTLINE.md`, PDF
  pp.17, 25).
- **Prompt sent:**
  > תבנה לי את סקריפט האבחון עם קובץ הבדיקות. הקלטים והכללים שחייבים להישמר הם החיזויים, הקינפוג עם round trip, מבלי לאמן מחדש, בלי לשנות את הארטיפקטים, והפרדה בין האימות למבחן. הפלט והבדיקות הם מדד הפיזור של פואסון, יחס שונות השארית הבייסיאנית, לספור את הקצוות שליליים וזנב פואסון, וכמובן בדיקות על הנתונים האמיתיים.

  *Translation:* "Build me the diagnostics script with the test file. The inputs and rules that must be kept are
  the predictions, the config with round trip, without retraining, without modifying the artifacts, and
  separation between validation and test. The output and tests are the Poisson dispersion metric, the Bayesian
  residual variance ratio, counting the negative endpoints and the Poisson tail, and of course tests on the real
  data."
- **AI response (excerpt):**
  > `scripts/report_diagnostics.py` — פקודה שחזורית קריאה-בלבד (`float_precision="round_trip"`, הפרדת validation/test, ללא שינוי ב-`artifacts/`).
  > `checks/test_report_diagnostics.py` — **7 passed in 0.76s** עם `-W error::UserWarning` (כולל בדיקת SHA-256 שאף קובץ ב-`artifacts/` לא משתנה).

  *Translation:* "`scripts/report_diagnostics.py` — a reproducible read-only command (`float_precision="round_trip"`,
  validation/test separation, no modification to `artifacts/`). `checks/test_report_diagnostics.py` — 7 passed in
  0.76s with `-W error::UserWarning` (including a SHA-256 check that no file in `artifacts/` changes)."

  The implementation reads only `artifacts/predictions.csv` (`float_precision="round_trip"`) and
  `artifacts/config.json`, provides validated helpers `pearson_dispersion`, `bayesian_variance_ratio` (`ddof=0`
  to match Decision 1), period-separated summaries (`dispersion_summary`, `clipping_and_bounds_summary`,
  `poisson_tail_summary`, `bayesian_variance_decomposition`, plus `ridge_hourly_diagnostics` added in `5ceed60`),
  and unit/real-data tests including period isolation and SHA-256 read-only checks.
- **Decision:** Accepted. Every constraint stated in the prompt (`float_precision="round_trip"`, no retraining,
  no writes to `artifacts/`, strict validation/test separation, and real-data verification) is enforced by an
  executable pytest check.
- **Code reference:** `scripts/report_diagnostics.py`, `checks/test_report_diagnostics.py`; commits `0fcc962`,
  `5ceed60`, PR #95.
- **Verification run:**
  - `.venv\Scripts\python.exe scripts/report_diagnostics.py` → exited 0; validation (`n=2208`): Poisson Pearson
    dispersion `37.660097`, Bayesian variance ratio `2.254881`; test (`n=3632`): Poisson Pearson dispersion
    `42.397195`, Bayesian variance ratio `2.293437`, negative raw means `160` (Ridge/Bayesian) / `161` (Lasso),
    Bayesian negative lower endpoints `878` (80%) / `1,097` (95%), Poisson `max_mu=2531.5008`, `n_mu_gt_1000=207`,
    `n_abs_error_gt_500=109`.
  - `.venv\Scripts\python.exe -m pytest checks/test_report_diagnostics.py -W error::UserWarning -v` →
    **8 passed** (0 failed, 0 skipped; 7 in the initial commit `0fcc962`, 8 after adding hourly diagnostics in `5ceed60`).

---

### Entry 5 — Checking — reviewing #61 with warnings turned into errors

- **Author:** Or
- **Date:** 2026-11-18
- **Task:** I am the reviewer of PR #61 (screen 1, task 5.2). Check it against the real `data.py` from PR #63,
  not against the temporary loader it was written with.
- **Prompt sent:**
  > אני עובר עכשיו על PR #61 של מסך ה-Data overview לפני מיזוג. אל תבדוק אותו רק עם ה-loader הזמני, תמזג אותו מקומית על הענפים שלי של data.py (PR #63-65) ותריץ את הבדיקות עם אזהרות כשגיאות כדי שנראה שהכול עובד חלק עם ה-DataFrame האמיתי.

  *Translation:* "I'm reviewing PR #61 for the Data overview screen before merging. Don't test it only with the
  temporary loader; merge it locally onto my `data.py` branches (PRs #63–#65) and run the tests with warnings as
  errors so we can verify everything works cleanly with the real DataFrame."
- **AI response (excerpt):** the AI merged #61 locally onto PRs #63–#65 and ran the test suite with
  `-W error::UserWarning`. `checks/test_app_shell.py` failed on the Data overview page at
  `st.dataframe(hourly.head(8)...)` with
  `UserWarning: Could not serialize pd.DataFrame.attrs: Object of type DataFrame is not JSON serializable`. Its
  diagnosis:
  > Found a real bug in **your** `data.py` (PR #63), not in אריאל's code. I put a DataFrame inside
  > `attrs["dropped"]`. pandas carries `attrs` along to every DataFrame derived from it (`head`, `copy` and so on),
  > and when Streamlit converts a table to Arrow it tries to serialise them to JSON and fails.
- **Decision:** **Corrected** the entry 1 design rather than suppress the warning: `attrs["dropped"]` is now a
  plain list of `["YYYY-MM-DD HH:MM", reason]` pairs, read through `data.dropped_rows(df)`. Fixed on the #63
  branch and merged forward into #64 and #65 (no force-push). A new check makes the requirement executable.
- **Code reference:** `data.py` (`dropped_rows`), `checks/test_data.py`
  (`test_dropped_rows_survive_copies_and_serialize_to_json`); commit `59448f2`, PR #63.
- **Verification run:** before: `python -m pytest checks -W error::UserWarning` on the local merge →
  `test_app_shell.py` failed with the attrs warning. After: same command → 110 passed, 2 failed (both in
  `test_numerical.py`, waiting for `models.py`, unrelated), 6 skipped. `checks/test_data.py` → 12 passed.

---

### Entry 6 — Debugging — displayed values were not exactly the saved values

- **Author:** Ariel
- **Date:** 2026-11-12
- **Task:** Make the check required in Entry 3 pass: the downloaded CSV must contain exactly the displayed rows, and those
  must equal the saved `predictions.csv` rows (PDF p.22: "Every dashboard/export value must agree with the saved result").
- **Prompt sent:** the verification requirement in Entry 3 ("…ושקובץ ה-CSV שמורידים מכיל בדיוק את השורות שמוצגות").
  The AI's first implementation loaded CSVs with plain `pd.read_csv(path)`, and the resulting test run failed:
  ```
  AssertionError: DataFrame.iloc[:, 3] (column name="raw_mean") are different
  DataFrame.iloc[:, 3] (column name="raw_mean") values are different (8.33333 %)
  [left]:  [..., 243.5986252029764, ...]
  [right]: [..., 243.59862520297636, ...]
  ```
- **AI response (excerpt):**
  > הסיבה היא שהקורא הרגיל של pandas קורא חלק מהמספרים עם סטייה זעירה בספרה האחרונה … כלומר, האפליקציה הייתה מציגה ערך שאינו *בדיוק* הערך השמור, וזה בדיוק מה שהמטלה אוסרת.

  *Translation:* "The cause is that pandas' default reader parses some numbers with a tiny deviation in the last digit …
  so the app would display a value that is not *exactly* the saved value, which is exactly what the assignment forbids."
- **Decision:** **Corrected.** The first loading code was wrong for our requirement. All CSV reads in the app and the
  tests now use `float_precision="round_trip"`. We did not loosen the test to a tolerance: an exact check is what
  proves "agrees with the saved result".
- **Code reference:** `app.py` → `_read_table` (comment explains the reason); `checks/test_compare_models.py`;
  commit `190e4a0`, PR #52.
- **Verification run:** re-ran `python -m pytest checks/test_compare_models.py` → 11 passed (previously 2 failed).
  Full suite `python -m pytest checks` → 15 passed, 8 skipped, and the 4 failures that were already expected
  (they wait for tasks 3.x and 3.6).

---

### Entry 7 — Debugging — the pinned requirements do not install on Python 3.14

- **Author:** Or
- **Date:** 2026-11-18
- **Task:** Get `pytest checks` running locally (task 0.2). It stopped at collection with
  `ModuleNotFoundError: No module named 'joblib'`.
- **Prompt sent:**
  > ניסיתי להריץ pytest checks מקומית וזה נופל ישר עם ModuleNotFoundError: No module named 'joblib'. תוכל לסדר את הסביבה ולהתקין את requirements-dev.txt בלי לשנות את הגרסאות המקובעות ב-requirements.txt?

  *Translation:* "I tried running `pytest checks` locally and it fails immediately with
  `ModuleNotFoundError: No module named 'joblib'`. Can you set up the environment and install
  `requirements-dev.txt` without changing the pinned versions in `requirements.txt`?"
- **AI response (excerpt):** `pip install -r requirements-dev.txt` failed while building numpy from source:
  ```
  ..\meson.build:1:0: ERROR: Unknown compiler(s): [['icl'], ['cl'], ['cc'], ['gcc'], ['clang'], ['clang-cl'], ['pgcc']]
  error: metadata-generation-failed
  ```
  > your Python is 3.14, but the project supports 3.11–3.13. The pinned packages (numpy 2.1.3 and others) have
  > no ready-made build for 3.14, so pip tries to compile them and fails without a C compiler.
- **Decision:** Accepted: install Python 3.13 next to 3.14 and use a project `.venv` (already in `.gitignore`),
  instead of unpinning versions, which `requirements.txt` forbids outside a dedicated PR.
- **Code reference:** no code change; `requirements.txt` header ("Python 3.11–3.13"). Noted in PR #63.
- **Verification run:** `py -3.13 -m venv .venv` and `.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`
  → installed (numpy 2.1.3, pandas 2.2.3). `.venv\Scripts\python.exe -m pytest checks` → 73 passed, 2 failed
  (`models.py` not implemented yet), 8 skipped.

---

### Entry 8 — Checking — rejecting a recommendation to keep under-covering Bayesian intervals

- **Author:** Ariel
- **Date:** 2026-11-19
- **Task:** Review the first end-to-end run on the real data before committing results. The Bayesian intervals covered
  61.5% (80% nominal) and 74.6% (95% nominal) of test hours. Under decision 1 at the time, σ² was chosen by validation
  MAE among base × {0.5, 1, 2}, and the smallest candidate (0.5×) had won.
- **Context:** the AI explained the cause (MAE depends on α and σ² mostly through α·σ², so it pushes σ² to the smallest
  candidate), but then recommended keeping the procedure:
  > אני ממליץ להשאיר את זה ולכתוב על זה בפרק 3 ובפרק 4. זה תואם את ה-SPEC ("לבחור לפי MAE בוולידציה"), וניתוח כן של מגבלה כזו שווה יותר בדוח מתיקון שקט.

  *Translation:* "I recommend keeping it and writing about it in chapters 3 and 4. It complies with the SPEC ('choose
  by validation MAE'), and an honest analysis of such a limitation is worth more in the report than a silent fix."
- **Prompt sent:**
  > לגבי ההחלטות, לא הבנתי למה אתה ממליץ להשאיר על 61.5%, זה תואם את דרישות המטלה?

  *Translation:* "About the decisions: I didn't understand why you recommend keeping 61.5%. Does that meet the
  assignment's requirements?" Follow-up after its answer:
  > השינוי יגרום לכך שנעמוד בדרישות המטלה?

  *Translation:* "Will the change make us meet the assignment's requirements?"
- **AI response (excerpt):**
  > לא. ההמלצה שלי להשאיר הייתה שגויה, ואני חוזר בי ממנה.

  *Translation:* "No. My recommendation to keep it was wrong, and I am retracting it." It then explained that the
  selection procedure, not the model, could not be defended: on validation the three σ² candidates differed by
  0.028 MAE (50.238 vs 50.266), so the choice of σ² was effectively arbitrary. It pointed to the option of estimating
  σ² from training data. It also said the wording had to be checked against the original PDF, not the partial
  translation, before deciding.
- **Decision:** **Rejected** the recommendation. I supplied the PDF. p.11 §3 reads "Choose candidate α/noise
  configurations **or estimate their values from training data**. Compare fitted configurations using validation
  MAE; state your estimation/search procedure." Decision 1 was changed:
  - σ² is now estimated on training only (residual variance of a Ridge with fixed α = 1);
  - only α is chosen by validation MAE.

  The issue was noticed on the first full run, after its test coverage had been printed. The change is justified by
  the method itself (MAE cannot identify σ²) and was evaluated on validation numbers only. PROJECT_PLAN.md §7 and the
  report state this.

  *Added on 2026-12-04, after an external review of `v1.0` (#125):* in the same commit (`d968a4d`, PR #75), because
  every regularised family had selected the smallest penalty in its initial grid on validation, each of the four
  penalty grids was also extended downward by one decade (`Ridge` 0.1→0.01, `Lasso` 0.01→0.001, `Poisson`
  1e-4→1e-5, `Bayesian` 1e-3→1e-4) to confirm that validation MAE was flat at that boundary (the commit message:
  Ridge 0.01 vs 0.1, 50.2284 vs 50.2291). Report section 2.5 states this; PROJECT_PLAN.md §7 records only the new
  Bayesian grid.
- **Code reference:** `config.json` (`hyperparameter_grids.bayesian`), `train_evaluate.py` (`candidate_grid`,
  `estimate_sigma2_base`, frozen key `bayesian_sigma2_estimate`), `checks/test_pipeline.py`
  (`test_bayesian_candidates_share_the_training_sigma2_estimate`); PR #75.
- **Verification run:** validation coverage before and after, with the same models, α = 0.001:
  - σ² = 0.5 × base: 59.8% / 73.3%
  - σ² = base: 71.2% / 83.7%
  - MAE 50.238 vs 50.247

  `python -m pytest checks -W error::UserWarning` → 160 passed, 0 failed, 3 skipped (at the time). After regenerating,
  test coverage is 72.3% / 83.6%. The remaining under-coverage is reported as a real limitation: validation residual
  variance is about 2.25 times the training value.

---

### Entry 9 — Checking — why the Poisson 80% intervals cover only 23% of test hours

- **Author:** Doron
- **Date:** 2026-11-26
- **Task:** Check the *Interval coverage* panel of the new *Inspect model behaviour* screen (task 5.5, PDF p.17)
  before accepting it: is the low Poisson coverage a bug in the screen or a property of the model?
- **Prompt sent:** While reviewing the *Interval coverage* panel of screen 4, Doron asked:
  > ב-Poisson הכיסוי הוא 23% במקום 80%. האם זה נראה לך הגיוני? מה זה אומר על המודל?

  *Translation:* "For Poisson the coverage is 23% instead of 80%. Does that seem reasonable to you? What does it say
  about the model?"
- **AI response (excerpt):** before answering, the AI read the saved files and computed a dispersion check. It said
  the coverage is computed correctly (inclusive bounds, saved endpoints, both covered by checks) and gave two causes:
  > אם הממוצע החזוי הוא כ-200, ההנחה היא סטיית תקן של כ-14 בלבד. לכן רווח ה-80% צר מאוד: **רוחב ממוצע של 37.5 השכרות** (לעומת 124.6 בבייסיאני).
  > כדי לבדוק את ההנחה, חישבתי את הממוצע של (y − μ)² / μ. אם Poisson היה מתאים, הוא היה יוצא בערך 1. **בוולידציה הוא 37.7** (במבחן 42.4).

  *Translation:* "If the predicted mean is about 200, the assumption is a standard deviation of only about 14. So the
  80% interval is very narrow: a mean width of 37.5 rentals (against 124.6 for the Bayesian model). To check the
  assumption, I computed the mean of (y − μ)² / μ. If Poisson fitted, it would be about 1. On validation it is 37.7
  (42.4 on test)."

  The second cause was the mean itself: Poisson validation MAE 84.0 against 50.2 for Ridge, and test forecasts up to
  μ = 2,531, which the AI labelled a hypothesis (history inputs enter linearly inside the log link, so `exp` inflates
  them). It also pointed out that the counts are overdispersed around Ridge's forecasts too (ratio about 20).
- **Decision:** Accepted the explanation. No change to the model: it is frozen, and a test result must not drive a
  change. Possible improvements (a negative-binomial or quasi-Poisson model, log of the history counts) are hypotheses
  for chapter 4 that would need a validation experiment. The dispersion figures came from a one-off command, not from a
  saved file, so they cannot be quoted in the report until they are saved (AGENTS.md §7; later addressed by
  `scripts/report_diagnostics.py` in entry 4).
- **Code reference:** no code change. Read `artifacts/predictions.csv` and `artifacts/metrics_coverage.csv`. The panel
  is `app.py` → `_panel_coverage` (task 5.5).
- **Verification run:** a one-off Python command over `artifacts/predictions.csv` (Poisson and Ridge rows,
  validation and test) and `artifacts/metrics_coverage.csv` (`group_type == "all"`). Its full output:
  ```
     model  level    n  coverage  mean_width
   poisson   0.80 3632  0.234581   37.467511
   poisson   0.95 3632  0.347742   57.266795
  bayesian   0.80 3632  0.723018  124.575346
  bayesian   0.95 3632  0.836454  190.521551
  validation n 2208 MAE 83.96 Pearson dispersion mean((y-mu)^2/mu) 37.66 median mu 239.0 max mu 1731.1
     ridge mean((y-point)^2/point) for point>=20: 19.77
  test n 3632 MAE 86.63 Pearson dispersion mean((y-mu)^2/mu) 42.4 median mu 195.9 max mu 2531.5
     ridge mean((y-point)^2/point) for point>=20: 21.11
  test poisson: share mu > 1.5*actual 0.224  share mu < actual/1.5 0.165
     raw_mean  actual  lower80  upper80
  1018.399115   681.0    978.0   1059.0
  ```
  The last row is the PDF p.15 example hour, 2012-08-01 08:00.

---

### Entry 10 — Checking — what the largest error shows, and what it does not

- **Author:** Doron
- **Date:** 2026-11-26
- **Task:** Check the *Largest errors* panel of screen 4 (task 5.5, PDF p.21 §1) and prepare one of the three error
  cases for chapter 4 (task 7.4, PDF p.21 §3: "distinguish observed evidence from hypotheses … Do not invent an event
  or weather cause absent from the data").
- **Prompt sent:** While reviewing the *Largest errors* panel of screen 4, Doron asked:
  > הטעות הגדולה ביותר היא 2012-10-02 08:00, בפועל 134 מול תחזית של 548. מה אפשר להסיק מהקלטים, ומה אסור להסיק?

  *Translation:* "The largest error is 2012-10-02 08:00, actual 134 against a forecast of 548. What can be inferred
  from the inputs, and what must not be inferred?"
- **AI response (excerpt):** the AI read `hour.csv` and `predictions.csv` around that hour before answering. It
  separated observed facts (none of the inputs missing; 260 at 07:00, 784 a day earlier, 805 a week earlier;
  `weathersit` = 3 recorded from 06:00 to 11:00, which is not a model input; low counts all morning; nearby working
  days at 08:00 between 705 and 839) from inferences:
  > המודל עשה מה שהקלטים "אמרו" לו. שלושה מהקלטים (784, 805, והשעה 08) נראו כמו יום שלישי רגיל, והתחזית 548 עקבית איתם.
  > אסור לקבוע שהגשם גרם לירידה. זו השערה סבירה, לא הוכחה. בבוקר שאחרי (3.10 08:00) הלחות הייתה זהה, 0.88, ונרשמו 809.

  *Translation:* "The model did what the inputs 'told' it. Three of the inputs (784, 805 and hour 08) looked like a
  normal Tuesday, and the forecast of 548 is consistent with them. It must not be concluded that the rain caused the
  drop. That is a plausible hypothesis, not proof. The next morning (3.10 08:00) the humidity was the same, 0.88, and
  809 were recorded."

  It also noted that this over-prediction runs against the average pattern at 08:00 (mean residual +45.9,
  under-prediction), that the target hour's own weather may not be used (leakage), and that adding the *previous
  hour's* `weathersit` is only a proposal to test on validation.
- **Decision:** Accepted as a candidate case for chapter 4, with the facts and the hypothesis kept apart as above. No
  code change. The `weathersit` values and the neighbouring hours are not shown in the app, so in the report they are
  quoted from `hour.csv` with the command below.
- **Code reference:** no code change. Read `data/raw/hour.csv` (through `data.load_hourly`) and
  `artifacts/predictions.csv`. The panel is `app.py` → `_panel_largest_errors` (task 5.5).
- **Verification run:** a one-off Python command over `hour.csv` (2012-10-02 04:00–14:00; 08:00 on working days
  2012-09-24 to 2012-10-12; training-period counts at 08:00 on working days by `weathersit`) and Ridge's rows in
  `predictions.csv`. Output (excerpt):
  ```
                       cnt  weathersit  temp   hum  windspeed  workingday  holiday
  2012-10-02 06:00:00  179           3  0.58  0.83     0.1045           1        0
  2012-10-02 07:00:00  260           3  0.58  0.83     0.1045           1        0
  2012-10-02 08:00:00  134           3  0.60  0.88     0.0000           1        0
  2012-10-02 09:00:00   86           3  0.58  0.88     0.1343           1        0
  2012-10-02 10:00:00   45           3  0.58  0.88     0.1343           1        0
  2012-10-03 08:00:00  809           2  0.88
  training: share of hours with hum>=0.83: 0.202
  training weathersit at 08:00 working days, mean cnt by weathersit:
               mean  size
  weathersit
  1           422.3   189
  2           385.0   105
  3           253.3    36
  2012-10-02 07:00:00   260.0  383.8        -123.8
  2012-10-02 08:00:00   134.0  547.8        -413.8
  ```

---

### Entry 11 — Checking — removing an AI-drafted hypothesis that named outside events (task 7.2)

- **Author:** Or
- **Date:** 2026-11-26
- **Task:** Bring my report sections 2.1–2.3 (PR #66) in line with the report rules adopted on 2026-11-26
  (AGENTS.md §7): the assistant drafts, explains each section to its owner, and nothing is committed before the
  owner approves. The 2026-11-18 draft, written by the AI, linked the three longest gaps in `hour.csv` to named
  storms (Hurricane Sandy, a January 2011 snowstorm, Hurricane Irene), labelled as a hypothesis.
- **Prompt sent:**
  > בוא נעבור סעיף-סעיף על הטיוטה של 2.1-2.3 מול דרישות ה-PDF לפני שנאשר אותה. משהו אחד שכבר קפץ לי לעין זה ההשערה שמקשרת את הפערים הארוכים לסופות ספציפיות, זה בכלל מותר לפי המטלה אם אין על זה מידע בנתונים? תבדוק גם אם חסר שם משהו מהדרישות או מהגיבוי של המספרים.

  *Translation:* "Let's go section by section through the draft of 2.1–2.3 against the PDF requirements before
  approving it. One thing that stood out to me is the hypothesis linking the long gaps to specific storms — is that
  even allowed by the assignment when there's no information about it in the data? Also check if anything is
  missing from the requirements or the backing for the numbers."
- **AI response (excerpt):**
  > **Remove hypothesis 2.** Hypothesis 1 rests on the data (the minimum is 1). Hypothesis 2 brings in outside
  > events the data doesn't show, and the PDF (p.21) and `AGENTS.md` forbid "inventing an event or a weather
  > cause".

  The same explanation flagged that the gap statistics and the training missing-input shares came from a
  one-off command rather than a saved file, and that p.3 (availability assumption) and p.6 (why each input is
  available at issue time) were not covered explicitly.
- **Decision:** **Corrected.** I replied:
  > מסכים, תוריד את ההשערה על הסופות ותשאיר רק את ההשערה שמבוססת על הנתונים (שהמינימום הוא 1), ותכתוב במפורש שאין בנתונים סיבה לפערים הארוכים. בנוסף תוציא את המספרים החסרים לסקריפט שחזורי מסודר ותוסיף את ההסברים על זמינות הקלטים בעמודים 3 ו-6.

  *Translation:* "Agreed — remove the storm hypothesis and keep only the data-supported hypothesis (that the
  minimum is 1), stating explicitly that the data gives no cause for the longer gaps. Also move the missing numbers
  into a dedicated reproducible script and add the input-availability explanations for pp. 3 and 6."
  The storm hypothesis was removed. The chapter now keeps one hypothesis, which the data supports (no recorded
  hour has `cnt = 0`), and says it offers no cause for the longer gaps. The other three points were fixed in
  the same commit: `scripts/chapter2_numbers.py` now prints every number that is not in a saved file, and
  2.1/2.3 cover pp.3 and 6.
- **Code reference:** `reports/chapter2_data_and_modelling.md`, `scripts/chapter2_numbers.py`; commit `be937f7`,
  PR #66.
- **Verification run:** `python scripts/chapter2_numbers.py` → 75 gaps, 68 missing hours at 03:00–04:00,
  minimum `cnt` 1, matching the text. Its validation/test missing counts are identical to `artifacts/inputs.csv`
  (5 / 28 / 39 / 118 in test, 0 in validation). `python -m pytest checks -W error::UserWarning` → 214 passed;
  `ruff check .` → clean.
