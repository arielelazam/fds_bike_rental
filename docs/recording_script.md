# Screen recording (task 7.6)

PDF p.25 §3: "Include an approximately three-minute recording showing a forecast and revealed count, the
input/source-time table, model comparison, one error inspection and a CSV download. It should demonstrate the
submitted app running with its saved models/results."

**The recording:** [reports/demo_recording.mp4](../reports/demo_recording.mp4), 3:14, 1920×1080, 8.2 MB, no sound.
Recorded on 2026-12-04 from `d5aa2ae` (branch `ariel/7.6-rerecord`, after #125 and #127); committed at Ariel's
decision. The first recording (2026-12-01, `e87459f`) was replaced because #125 changed the screens it shows.

## How it was made

[scripts/record_demo.py](../scripts/record_demo.py) starts `streamlit run app.py` with the saved `artifacts/` and operates
the real app in headless Chrome, with real mouse movements and clicks, in real time. It records what Chrome draws. Added to
the picture: the cursor, captions in a bar below the app, and three cards (opening, the downloaded CSV as text, closing).
Headless Chrome has no window frame, so no browser bar is seen.

- Every measured number in a caption is read from `artifacts/` (`float_precision="round_trip"`), never typed in.
- Before it continues, the script checks that the app shows the saved value, that no warning or exception is on
  screen, and that each click lands on its target. The downloaded CSV must equal the saved rows exactly. The first
  failed check stops the recording: 82 checks passed in this one.
- It stops if `app.py`, the model code, `config.json` or `artifacts/` differ from the commit, before or (for `artifacts/`)
  after the recording.

## What it shows

| Time | On screen | p.25 §3 |
| --- | --- | --- |
| 0:00 | Opening card; the saved files the app found | saved models/results |
| 0:14 | 2012-08-01 08:00, Ridge: forecast 664.38, intervals Unavailable | forecast |
| 0:40 | Inputs used, with the source time of each input; the forecast agrees with `predictions.csv` | input/source-time table |
| 1:03 | Reveal: recorded count 681, signed error +16.62 | revealed count |
| 1:14 | Changing to the Bayesian model clears the result; 664.37, intervals, three variances | |
| 1:38 | Validation and test scores of the five models, Poisson score, actual vs predicted | model comparison |
| 2:14 | 168 displayed rows downloaded, and the file as text | CSV download |
| 2:26 | Bayesian 80% interval coverage, 72.3% | |
| 2:42 | Largest error: 2012-10-02 08:00, recorded 134, forecast 547.80, and its inputs | error inspection |

No cause is named for the error: PDF p.21 forbids inventing events, and the screen shows only what the model received.

## Recording again

Needed only if `app.py`, the model code or `artifacts/` change after `d5aa2ae`. Check with
`git diff --stat d5aa2ae -- app.py data.py features.py models.py train_evaluate.py artifacts`.

It needs Windows, Chrome, ffmpeg on the PATH, the project's `.venv` and `data/raw/hour.csv` (README), and a clean checkout:

```powershell
py -3.13 -m venv .venv_record
.venv_record\Scripts\python -m pip install playwright==1.65.2 pandas==2.2.3 numpy==2.1.3
.venv_record\Scripts\python scripts/record_demo.py --out recording_out
```

The result is `recording_out/demo.mp4`, with `captions.srt` and `record_log.json` (every check). A run takes about 4
minutes. Watch the whole video before replacing the committed one, and update the times in the table above.
