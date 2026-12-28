# Screen recording (task 7.6)

PDF p.25 §3: "Include an approximately three-minute recording showing a forecast and revealed count, the
input/source-time table, model comparison, one error inspection and a CSV download. It should demonstrate the
submitted app running with its saved models/results."

**The recording:** [reports/demo_recording.mp4](../reports/demo_recording.mp4), 3:07, 1920×1080, 10.1 MB, no sound.
Recorded on 2026-12-28 from `4e4e0c0` (`main` after #133, plus the caption change of #134); committed at Or's decision.
It replaces three earlier takes: 2026-12-01 at `e87459f`, 2026-12-04 at `d5aa2ae`, and 2026-12-04 at `fd872df`. #125,
#130 and then #133 (the lecturer's improvement 03: validation MAE to 4 decimals) changed the screens they show.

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
| 0:13 | 2012-08-01 08:00, Ridge: forecast 664.38, intervals Unavailable | forecast |
| 0:37 | Inputs used, with the source time of each input; the forecast agrees with `predictions.csv` | input/source-time table |
| 1:00 | Reveal: recorded count 681, signed error +16.62 | revealed count |
| 1:11 | Changing to the Bayesian model clears the result; 664.37, intervals, three variances | |
| 1:34 | Validation MAE to 4 decimals in ranking order (Ridge 50.2284, Bayesian 50.2302, Lasso 50.2313), test scores of the five models, Poisson score, actual vs predicted | model comparison |
| 2:09 | 168 displayed rows downloaded, and the file as text | CSV download |
| 2:20 | Bayesian 80% interval coverage, 72.3% | |
| 2:35 | Largest error: 2012-10-02 08:00, recorded 134, forecast 547.80, and its inputs | error inspection |

No cause is named for the error: PDF p.21 forbids inventing events, and the screen shows only what the model received.

## Recording again

Needed only if `app.py`, the model code or `artifacts/` change after `4e4e0c0`. Check with
`git diff --stat 4e4e0c0 -- app.py data.py features.py models.py train_evaluate.py artifacts`.

It needs Windows, Chrome, ffmpeg on the PATH, the project's `.venv` and `data/raw/hour.csv` (README), and a clean checkout:

```powershell
py -3.13 -m venv .venv_record
.venv_record\Scripts\python -m pip install playwright==1.65.2 pandas==2.2.3 numpy==2.1.3
.venv_record\Scripts\python scripts/record_demo.py --out recording_out
```

The result is `recording_out/demo.mp4`, with `captions.srt` and `record_log.json` (every check). A run takes about 4
minutes. Watch the whole video before replacing the committed one, and update the times in the table above.
