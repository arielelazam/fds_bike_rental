# AI Usage Log

Spec §8.4 requires **≥ 6 entries**: 2 × Design, 2 × Implementation, 2 × Checking/Debugging,
and **at least 2** must document an AI suggestion that we **rejected or corrected**.

Rule for the team: write the entry *when it happens* (copy the prompt + reply immediately),
not at the end of the project. Each member owns at least 2 entries.

| # | Category | Author | Rejected/corrected? |
|---|----------|--------|---------------------|
| 1 | Design | | |
| 2 | Design | | |
| 3 | Implementation | | |
| 4 | Implementation | | |
| 5 | Checking/Debugging | | |
| 6 | Checking/Debugging | | |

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
- **Decision:** accepted / rejected / corrected — and why
- **Code reference:** file + commit/PR (e.g. `features.py`, PR #12)
- **Verification run:** command + actual result (e.g. `python -m pytest checks -k missing` → 3 passed)
