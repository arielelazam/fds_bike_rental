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
| 2 | Design | Doron | to be chosen by Doron (3.5 was implemented by Ariel; e.g. 5.5 screen 4 design) | | open |
| 3 | Implementation | Ariel | 5.4 Compare models screen | No | ✅ |
| 4 | Implementation | Doron | to be chosen by Doron (3.4 was implemented by Or; e.g. a 5.5 panel) | | open |
| 5 | Checking | Or | Review of #61: running with warnings as errors | **Yes, corrected** | ✅ |
| 6 | Debugging | Ariel | 5.4 download-equals-display check | **Yes, corrected** | ✅ |
| 7 | Debugging | Or | 0.2 environment: install fails on Python 3.14 | No | ✅ |
| 8 | Checking | Ariel | Decision 1: how the Bayesian noise variance σ² is chosen | **Yes, rejected** | ✅ |

> Rejected/corrected requirement: entry 8 is a recommendation the human rejected after checking it against
> the PDF. Entries 5 and 6 are AI proposals corrected after a failing check (entry 1 is the proposal that
> entry 5 corrected).

---

### Entry 1 — Design — how `audit` sees the rows that loading removed (tasks 1.1, 1.3)

- **Author:** Or
- **Date:** 2026-11-18
- **Task:** Implement `data.load_hourly` and `data.audit`. The pipeline calls `audit(load_hourly(path), periods)`,
  so `audit` receives data that is already clean, yet it must report duplicates and invalid rows with reasons.
- **Prompt sent:** after the AI offered to implement 1.1–1.3, I replied:
  > סבבה, תוודא שאתה לא שולח מיילים
  > ואשמח שתסביר לי מה עשית תוך כדי

  *Translation:* "OK, make sure you don't send emails, and I'd like you to explain what you're doing as you go."
- **AI response (excerpt):**
  > The pipeline calls `audit(hourly, periods)` with the output of `load_hourly`, data that's already clean. But
  > `audit` also has to report duplicates and dropped rows, and by then they're gone. My fix, which leaves the
  > contract unchanged: `load_hourly` will record what it removed (timestamp and reason) in `df.attrs["dropped"]`,
  > and `audit` will read it from there. No signature changes, so nothing else in the code breaks.
- **Decision:** Accepted: it keeps both signatures the pipeline already uses. The AI also put the invalid-target
  filter *before* the duplicate rule, so a valid row is never dropped in favour of an invalid duplicate.
  **Later corrected (entry 5):** the first version stored a DataFrame in `attrs`, which broke serialisation.
- **Code reference:** `data.py` (`clean_hourly`, `audit`), `checks/test_data.py`; commit `ff81e10`, PR #63.
- **Verification run:** `python -m pytest checks/test_data.py` → 11 passed. On the real `hour.csv`: 17,379 rows,
  unique sorted index, 165 missing hours (125 train, 0 validation, 40 test), 0 duplicates, 0 invalid counts.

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

### Entry 5 — Checking — reviewing #61 with warnings turned into errors

- **Author:** Or
- **Date:** 2026-11-18
- **Task:** Review PR #61 (screen 1, task 5.2) against the real `data.py` instead of the dummy loader.
- **Prompt sent:**
  > בוא נעשה את שלושת הדברים שלי שאמרת.

  *Translation:* "Let's do the three things of mine you mentioned." (review #61, chapter 2 data part, this log)
- **AI response (excerpt):** the AI merged #61 locally onto PRs #63–#65. The suite passed, but printed
  `UserWarning: Could not serialize pd.DataFrame.attrs: Object of type DataFrame is not JSON serializable`. It
  re-ran with `-W error::UserWarning`, and `checks/test_app_shell.py` failed on the Data overview page at
  `st.dataframe(hourly.head(8)...)`. Its diagnosis:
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
- **Prompt sent:** the same request as entry 1 (the environment had to work before 1.1 could be tested).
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

## Entry template (copy for each entry)

### Entry N — <Category> — <short title>
- **Author:** 
- **Date:** 
- **Task:** what we were trying to do
- **Prompt sent:**
  > ...
- **AI response (excerpt):**
  > ...
- **Decision:** accepted / rejected / corrected, and why
- **Code reference:** file + commit/PR (e.g. `features.py`, PR #12)
- **Verification run:** command + actual result (e.g. `python -m pytest checks -k missing` → 3 passed)
