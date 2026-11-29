# Screen recording: script (task 7.6)

PDF p.25 §3: "Include an approximately three-minute recording showing a forecast and revealed count, the
input/source-time table, model comparison, one error inspection and a CSV download. It should demonstrate the
submitted app running with its saved models/results."

**Record only after the final code and `artifacts/` are on `main`**, so the recording shows the submitted app. The
values below come from `artifacts/` after the Poisson exact-solver regeneration. If a value on screen differs, say
what the screen shows and tell the team, because the report quotes the same values.

## Before recording (not filmed)

1. `git pull` on `main`, then `.venv\Scripts\python -m streamlit run app.py`. If Streamlit asks for an email
   address, press Enter.
2. Browser zoom 90%, full window, no other tabs.
3. Recorder: Win+Alt+R (Xbox Game Bar) records the browser window; OBS can also show the terminal. 1080p.
4. Do one rehearsal and time it. Target: about 3 minutes.

## Script

Spoken text is in quotes. Each part names the PDF requirement it covers.

### 0:00–0:15 · Opening

Screen: the terminal with the command, then the app opening.

> "This is our Bike-Rental Forecast Dashboard, running from the submitted repository with `streamlit run app.py`.
> It loads the saved models and results and never retrains."

### 0:15–1:15 · Forecast one hour (forecast and revealed count; input/source-time table)

1. Sidebar: **Forecast one hour**. Test date **2012-08-01**, Hour **08:00–08:59**, Model **Ridge regression**,
   then **Forecast**.
   > "I pick the first of August 2012 at 8 a.m. and the default model, Ridge. The forecast is 664.38 rentals. Ridge
   > has no predictive distribution, so its intervals are marked Unavailable."
2. Scroll to **Inputs used**.
   > "Every input comes with its source time: 487 rentals at 7 a.m., 760 at the same hour yesterday, 788 a week
   > earlier, and the 7 a.m. weather. Nothing from the 8 a.m. hour itself is used. The caption confirms that this
   > forecast equals the saved one in predictions.csv."
3. Press **Reveal actual count**.
   > "Only now the recorded count is revealed: 681. The error is plus 16.62, so Ridge under-forecast this hour by
   > about 17."
4. Change Model to **Bayesian linear regression** (the forecast and the revealed count disappear), then
   **Forecast**.
   > "Changing the model clears the previous result. The Bayesian model gives 664.37, with an 80% interval from
   > 602.04 to 726.69, and shows its three variance parts: noise, coefficient uncertainty and the total."

### 1:15–2:00 · Compare models (model comparison; CSV download)

1. Sidebar: **Compare models**, section **1 · Model selection on validation, then the full test period**.
   > "All five models on the 3,632 test hours. Ridge, Lasso and Bayesian reach a test MAE of about 49, against 116
   > for the seasonal baseline and 87 for Poisson. The default was chosen on validation and frozen before the test
   > period."
2. Section **3 · Actual vs predicted**: Model Ridge, dates **2012-08-01 to 2012-08-07**.
   > "Here are the forecasts against the recorded counts for the first test week."
3. Press **Download displayed forecasts (CSV)** and open the file briefly.
   > "The download contains exactly the 168 displayed rows."

### 2:00–2:45 · Inspect model behaviour (one error inspection)

1. Sidebar: **Inspect model behaviour**, tab **Largest errors**. The first row is shown.
   > "These are the default model's ten largest test errors. The largest is the 2nd of October 2012 at 8 a.m.:
   > 134 rentals were recorded, Ridge forecast 547.80, an error of minus 413.80."
2. Show the hour's input table.
   > "Its inputs show a normal working-day morning: 260 rentals at 7 a.m., 784 at 8 a.m. the day before and 805 a
   > week earlier, so the model expected a normal peak. The data do not
   > tell us why so few bikes were rented, so we treat any cause as a hypothesis. Chapter 4 of our report discusses
   > it."
3. If there is time, 10 seconds on the **Interval coverage** tab:
   > "Interval coverage shows how often the 80% and 95% intervals actually contained the outcome."

### 2:45–3:00 · Closing

> "Everything shown comes from saved models and results, and the report explains the methods and these results in
> detail. Thank you."

## After recording

- Upload to YouTube (unlisted) or Google Drive with "anyone with the link can view". Do not commit the video:
  `.gitignore` excludes `*.mp4` and other video files.
- Put the link in `README.md` under the deliverables, next to the report.
- Do not improvise a cause for the largest error (for example rain). PDF p.21 forbids inventing events, and the
  wording above keeps to what the data show.

## Where the values come from

| Value | Source |
| --- | --- |
| Ridge 664.377497, Bayesian 664.366097, 80% [602.04, 726.69], actual 681 | `artifacts/predictions.csv`, 2012-08-01 08:00 |
| Inputs 487 / 760 / 788 and their source times | `artifacts/inputs.csv`; PDF p.15 |
| Test MAE: Ridge 48.96, Lasso 48.96, Bayesian 48.96, baseline 115.82, Poisson 86.63 | `artifacts/metrics.csv` |
| 168 rows for 2012-08-01 to 2012-08-07 | `artifacts/predictions.csv` (Ridge, test); `docs/checks_record.md` §6.5 |
| Largest Ridge error: 2012-10-02 08:00, actual 134, forecast 547.795885, error −413.795885 | `artifacts/predictions.csv` |
| Its inputs: 260 at 07:00, 784 a day earlier, 805 a week earlier (training mean for 07:00 on working days: 231.38) | `artifacts/inputs.csv`; `artifacts/models/baseline_table.csv` |
