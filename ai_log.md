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
| 1 | Design | Or | 2.2 history lookup (suggested) | | open |
| 2 | Design | Doron | 3.5 Bayesian configuration (suggested) | | open |
| 3 | Implementation | Ariel | 5.4 Compare models screen | No | ✅ |
| 4 | Implementation | Doron | 3.4 posterior / predictive (suggested) | | open |
| 5 | Checking | Or | 2.6 / 6.1 leakage and missing-hour checks (suggested) | | open |
| 6 | Debugging | Ariel | 5.4 download-equals-display check | **Yes, corrected** | ✅ |

> Still needed: **at least one more rejected/corrected record** among entries 1, 2, 4 and 5.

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
  *Ariel's review notes:* _to fill after reviewing PR #52_
- **Code reference:** `app.py` (`validation_selection_summary`, `test_score_summary`, `displayed_forecast_rows`,
  `page_compare`), `checks/test_compare_models.py`; commit `190e4a0`, PR #52.
- **Verification run:** `python -m pytest checks/test_compare_models.py` → **11 passed, 1 skipped** (the skipped check
  waits for real artifacts). The tests assert exact equality between the displayed table and `metrics.csv`, and between
  the downloaded bytes, the displayed rows and the saved test rows, including a range that spans the 36-hour gap of
  2012-10-29/30.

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
