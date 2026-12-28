"""Streamlit dashboard (spec §6). Loads frozen artifacts only — never retrains.

Owner: Ariel (C)

Run:
    streamlit run app.py

Artifacts are read from config["output_dir"] (default: artifacts/). To develop the
screens before the pipeline exists, generate placeholder files and point the app at them:

    python scripts/make_dummy_artifacts.py            # writes artifacts_dummy/
    FDS_ARTIFACTS_DIR=artifacts_dummy streamlit run app.py
    # PowerShell: $env:FDS_ARTIFACTS_DIR="artifacts_dummy"; streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
INPUT_CONFIG_PATH = ROOT / "config.json"
ARTIFACTS_ENV_VAR = "FDS_ARTIFACTS_DIR"
DUMMY_MARKER = "DUMMY"  # file present in a generated placeholder directory

PAGES = (
    "Data overview",
    "Forecast one hour",
    "Compare models",
    "Inspect model behaviour",
)

MODEL_IDS = ("baseline", "ridge", "lasso", "poisson", "bayesian")
MODEL_LABELS = {
    "baseline": "Seasonal baseline",
    "ridge": "Ridge regression",
    "lasso": "Lasso regression",
    "poisson": "Poisson count forecast",
    "bayesian": "Bayesian linear regression",
}

# Contract from PROJECT_PLAN.md §2. Changing it needs a PR approved by the other two.
PREDICTION_COLUMNS = (
    "timestamp", "period", "model", "raw_mean", "point", "actual", "signed_error", "abs_error",
    "lower80", "upper80", "lower95", "upper95", "var_noise", "var_coef", "var_total",
)

# Files each screen needs before it can show anything (relative to the artifacts dir).
TABLE_FILES = {
    "predictions": "predictions.csv",
    "metrics": "metrics.csv",
    "metrics_coverage": "metrics_coverage.csv",
    "metrics_residuals_by_hour": "metrics_residuals_by_hour.csv",
    "validation_results": "validation_results.csv",
    "data_audit": "data_audit.csv",
    "count_distribution": "count_distribution.csv",
    "lasso_path": "lasso_path.csv",
    "inputs": "inputs.csv",
}
# Page-level requirements block the whole screen. Screens built from independent sections
# (Compare models) check per section instead, so one missing file does not hide the rest.
PAGE_REQUIREMENTS = {
    "Data overview": (),  # sections check their own files
    "Forecast one hour": ("predictions",),  # models are checked by the forecast provider
    "Compare models": (),
    "Inspect model behaviour": (),  # each of the five panels checks its own files
}
PAGE_TASKS = {  # PROJECT_PLAN.md task that fills each screen
    "Data overview": "5.2",
    "Forecast one hour": "5.3",
    "Compare models": "5.4",
    "Inspect model behaviour": "5.5",
}


# --------------------------------------------------------------------------- loading


@dataclass
class Artifacts:
    """Everything the dashboard reads from disk. Missing pieces are None, never an exception."""

    directory: Path
    config: dict
    config_is_frozen: bool  # True when read from <artifacts>/config.json written by the pipeline
    is_dummy: bool
    tables: dict[str, pd.DataFrame | None] = field(default_factory=dict)
    models_available: bool = False
    problems: list[str] = field(default_factory=list)  # schema / parse errors to show the user

    def has(self, name: str) -> bool:
        if name == "models":
            return self.models_available
        return self.tables.get(name) is not None

    def missing(self, names) -> list[str]:
        return [n for n in names if not self.has(n)]


def resolve_artifacts_dir(input_config: dict) -> Path:
    """Env var wins (dummy / alternative runs); otherwise config['output_dir'] relative to the repo."""
    raw = os.environ.get(ARTIFACTS_ENV_VAR) or input_config.get("output_dir", "artifacts")
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def _dir_signature(directory: Path) -> tuple:
    """Cache key that changes whenever any artifact file is added, removed or rewritten."""
    if not directory.is_dir():
        return ()
    return tuple(
        sorted((str(p.relative_to(directory)), p.stat().st_mtime_ns) for p in directory.rglob("*") if p.is_file())
    )


def _read_table(path: Path, problems: list[str]) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        # round_trip: pandas' default fast float parser can be off by one ulp from the text in the
        # file, so a displayed value would not be *exactly* the saved value (PDF p.22).
        df = pd.read_csv(path, float_precision="round_trip")
    except Exception as exc:  # noqa: BLE001 — show any parse error in the UI instead of crashing
        problems.append(f"Could not read `{path.name}`: {exc}")
        return None
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _check_predictions_schema(df: pd.DataFrame, problems: list[str]) -> pd.DataFrame | None:
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        problems.append(
            "`predictions.csv` does not match the agreed schema (PROJECT_PLAN.md §2). "
            f"Missing columns: {', '.join(missing)}"
        )
        return None
    unknown = sorted(set(df["model"].astype(str)) - set(MODEL_IDS))
    if unknown:
        problems.append(f"`predictions.csv` has unknown model ids: {', '.join(unknown)}")
    return df


@st.cache_resource(show_spinner="Loading saved artifacts…", max_entries=2)
def load_artifacts(directory: Path, signature: tuple) -> Artifacts:
    """Load all artifacts once per process. ``signature`` (file names + mtimes) is part of the
    cache key, so regenerating the artifacts reloads them without restarting the app."""
    input_config = json.loads(INPUT_CONFIG_PATH.read_text(encoding="utf-8"))
    frozen_path = directory / "config.json"
    problems: list[str] = []

    config, frozen = input_config, False
    if frozen_path.is_file():
        try:
            config, frozen = json.loads(frozen_path.read_text(encoding="utf-8")), True
        except json.JSONDecodeError as exc:
            problems.append(f"`config.json` in `{directory.name}/` is not valid JSON: {exc}")

    tables = {name: _read_table(directory / fname, problems) for name, fname in TABLE_FILES.items()}
    if tables["predictions"] is not None:
        tables["predictions"] = _check_predictions_schema(tables["predictions"], problems)

    models_dir = directory / "models"
    models_available = models_dir.is_dir() and any(p.name != ".gitkeep" for p in models_dir.iterdir())

    return Artifacts(
        directory=directory,
        config=config,
        config_is_frozen=frozen,
        is_dummy=(directory / DUMMY_MARKER).is_file(),
        tables=tables,
        models_available=models_available,
        problems=problems,
    )


def get_artifacts() -> Artifacts:
    input_config = json.loads(INPUT_CONFIG_PATH.read_text(encoding="utf-8"))
    directory = resolve_artifacts_dir(input_config)
    return load_artifacts(directory, _dir_signature(directory))


# --------------------------------------------------------------------------- shared UI helpers


def period_label(config: dict, period: str) -> str:
    """Spec §6: every result is labelled with its period and date range."""
    bounds = config.get("periods", {}).get(period, {})
    start, end = str(bounds.get("start", "?"))[:10], str(bounds.get("end", "?"))[:10]
    return f"{period.capitalize()} period: {start} – {end}"


def require(art: Artifacts, names) -> bool:
    """Show a friendly message and return False if any required artifact is missing."""
    missing = art.missing(names)
    if not missing:
        return True
    files = [TABLE_FILES.get(n, "models/") for n in missing]
    st.warning(
        "This screen needs saved results that are not there yet: "
        + ", ".join(f"`{f}`" for f in files)
        + f" (looked in `{art.directory}`)."
    )
    st.markdown(
        "Generate them with:\n\n"
        "```bash\npython train_evaluate.py --config config.json\n```\n\n"
        "To work on the screens before the pipeline exists, use placeholder files:\n\n"
        "```bash\npython scripts/make_dummy_artifacts.py\n"
        f"{ARTIFACTS_ENV_VAR}=artifacts_dummy streamlit run app.py\n```"
    )
    return False


# --------------------------------------------------------------------------- screens


# ---- Data overview (task 5.2; PDF pp.3, 4 §3, 5, 20 §3) ----------------------------------------
#
# Model scores are never computed in the app. This screen is the one place that summarises the DATA
# for an analyst-chosen date range (observed/missing counts, the gap-preserving series, means by
# hour x workingday). Those depend on the selector and cannot be precomputed (PDF p.4 §3). The
# train-vs-validation count distribution is fixed and is read from count_distribution.csv.

FIELD_DEFINITIONS = pd.DataFrame([
    ("timestamp", "Start of the hour (dteday + hr); the row covers HH:00–HH:59", "date-time", "index"),
    ("season", "1 winter, 2 spring, 3 summer, 4 fall", "category", "not a model input"),
    ("yr", "0 = 2011, 1 = 2012", "category", "not a model input"),
    ("mnth", "Month of the target hour", "1–12", "calendar input (one-hot)"),
    ("hr", "Hour of day of the target hour", "0–23", "calendar input (one-hot)"),
    ("holiday", "Public holiday", "0/1", "calendar input"),
    ("weekday", "Day of week, dataset convention Sunday = 0 … Saturday = 6", "0–6", "calendar input (one-hot)"),
    ("workingday", "1 = neither weekend nor holiday", "0/1", "calendar input"),
    ("weathersit", "1 clear … 4 heavy rain/snow", "category", "not a model input"),
    ("temp", "Temperature, normalised (t − t_min)/(t_max − t_min), t_min = −8 °C, t_max = +39 °C (UCI README)",
     "0–1", "previous hour only (t − 1h)"),
    ("atemp", "Feels-like temperature, normalised, t_min = −16 °C, t_max = +50 °C (UCI README)", "0–1",
     "not a model input"),
    ("hum", "Humidity, normalised: divided by 100", "0–1", "previous hour only (t − 1h)"),
    ("windspeed", "Wind speed, normalised: divided by 67 (the maximum)", "0–1", "previous hour only (t − 1h)"),
    ("cnt", "Total rentals in the hour (target)", "rentals/hour", "target; earlier hours as history"),
    ("casual, registered", "Components of cnt (casual + registered = cnt)", "rentals/hour", "EXCLUDED: reveal the target"),
    ("instant", "Row index of the CSV", "—", "EXCLUDED: not information"),
], columns=["Field", "Meaning", "Units / values", "Use in this project"])


@st.cache_data(show_spinner="Reading hour.csv…")
def load_source_data(path: str, mtime: float) -> pd.DataFrame:
    """data.load_hourly, the same cleaning rules as the pipeline. `mtime` only keys the cache."""
    import data

    return data.load_hourly(path)


def dropped_in_range(hourly: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Rows load_hourly removed (duplicate / invalid target) whose timestamp is in [first, last]."""
    import data

    dropped = data.dropped_rows(hourly)
    keep = (dropped["timestamp"] >= first) & (dropped["timestamp"] <= last)
    return dropped[keep].sort_values("timestamp", kind="stable").reset_index(drop=True)


def hour_workingday_means(hourly: pd.DataFrame) -> pd.DataFrame:
    """Mean cnt and group size n per (hour, workingday) — 24 rows; empty group -> n = 0, empty mean."""
    out = pd.DataFrame({"Hour": [f"{h:02d}:00" for h in range(24)]})
    for wd, label in ((1, "working day"), (0, "weekend/holiday")):
        part = hourly[hourly["workingday"] == wd]
        stats = part.groupby(part.index.hour)["cnt"].agg(["mean", "size"]).reindex(range(24))
        out[f"Mean cnt, {label}"] = stats["mean"].to_numpy(dtype=float)
        out[f"n, {label}"] = stats["size"].fillna(0).to_numpy(dtype=int)
    return out


def _section_source(art: Artifacts, hourly: pd.DataFrame) -> None:
    st.subheader("1 · Source rows and fields")
    st.caption("UCI Bike Sharing, hour.csv (Capital Bikeshare, 2011–2012). Weather fields keep the dataset's "
               "normalised units. Leaking/index columns are removed on load and listed below as excluded. "
               "The source rows of the date range you choose are listed in section 2.")
    with st.expander("Field definitions"):
        st.dataframe(FIELD_DEFINITIONS, hide_index=True, key="field_definitions")


def _section_audit(art: Artifacts, hourly: pd.DataFrame) -> None:
    st.subheader("2 · Observed and missing hours")
    first, last = hourly.index.min().date(), hourly.index.max().date()
    picked = st.date_input("Date range", value=(first, last), min_value=first, max_value=last, key="overview_range")
    if not isinstance(picked, (tuple, list)) or len(picked) != 2:
        st.info("Pick an end date to complete the range.")
        return
    start, end = picked
    calendar = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    in_range = hourly.loc[(hourly.index >= calendar[0]) & (hourly.index <= calendar[-1])]
    missing = calendar.difference(in_range.index)
    label = f"{start} – {end}"

    import data

    dropped = dropped_in_range(hourly, calendar[0], calendar[-1])
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Observed hours", f"{len(in_range):,}")
    m2.metric("Calendar hours", f"{len(calendar):,}")
    m3.metric("Missing hours", f"{len(missing):,}")
    m4.metric("Duplicate rows", f"{int((dropped['reason'] == data.REASON_DUPLICATE).sum()):,}")
    m5.metric("Excluded rows", f"{int((dropped['reason'] == data.REASON_INVALID).sum()):,}")
    st.caption(f"Selected range {label}. A missing hour has no row in hour.csv: it is shown as a gap, "
               "never as zero, and is neither forecast nor scored. Duplicate rows (first occurrence kept) and "
               "rows with an invalid count are removed on load, by the same rules as data_audit.csv.")
    st.markdown(f"**Source rows in this range** · {label} · {len(in_range):,} recorded hours "
                "(as loaded: leaking columns removed; a missing hour has no row)")
    st.dataframe(in_range.reset_index(), hide_index=True, key="source_rows", height=280)
    if len(dropped):
        with st.expander(f"Rows removed on load in this range ({len(dropped)})"):
            st.dataframe(dropped, hide_index=True, key="dropped_rows")

    if len(missing):
        run_id = (missing.to_series().diff() != pd.Timedelta(hours=1)).cumsum().to_numpy()
        runs = (pd.DataFrame({"t": missing, "run": run_id}).groupby("run")["t"]
                .agg(first="min", last="max", hours="size").sort_values("first").reset_index(drop=True))
        with st.expander(f"Missing hours in this range ({len(missing)}, {len(runs)} gaps)"):
            st.dataframe(runs, hide_index=True, key="missing_runs")

    series = in_range["cnt"].reindex(calendar)          # NaN for missing hours -> gaps, never 0
    fig = go.Figure(go.Scattergl(x=calendar, y=series, mode="lines", connectgaps=False, line=dict(width=0.8),
                                 name="cnt"))
    fig.update_layout(title=f"Hourly rentals, {label} (gaps = missing hours)", xaxis_title="Hour",
                      yaxis_title="Rentals per hour", height=380)
    st.plotly_chart(fig, use_container_width=True, key="overview_series")

    st.markdown(f"**Average rentals by hour and working-day status** · {label}")
    st.dataframe(hour_workingday_means(in_range), hide_index=True, key="hour_workingday",
                 column_config={c: NUM2 for c in ("Mean cnt, working day", "Mean cnt, weekend/holiday")})

    st.markdown("**Data audit by period** (duplicates and excluded rows are counted here)")
    if require(art, ("data_audit",)):
        st.dataframe(art.tables["data_audit"], hide_index=True, key="audit_table")
        st.download_button("Download data_audit.csv", data=(art.directory / TABLE_FILES["data_audit"]).read_bytes(),
                           file_name="data_audit.csv", mime="text/csv", key="download_audit")


def _section_distribution(art: Artifacts) -> None:
    st.subheader("3 · Count distribution: training vs validation")
    st.caption(f"Fixed full periods, not affected by the date range above. {period_label(art.config, 'train')} · "
               f"{period_label(art.config, 'validation')}. Bins are fitted on training counts only and frozen.")
    if not require(art, ("count_distribution",)):
        return
    cd = art.tables["count_distribution"]
    a, b, c = st.columns(3)
    a.metric("Training hours", f"{int(cd['n_train'].iloc[0]):,}")
    b.metric("Validation hours", f"{int(cd['n_validation'].iloc[0]):,}")
    c.metric("Total variation distance", f"{cd['tv'].iloc[0]:.4f}")
    fig = go.Figure([
        go.Bar(x=cd["label"], y=cd["train_proportion"], name="Training"),
        go.Bar(x=cd["label"], y=cd["validation_proportion"], name="Validation"),
    ])
    fig.update_layout(barmode="group", title="Share of observed hours per rental-count bin (shared training bins)",
                      xaxis_title="Rentals per hour (bin)", yaxis_title="Proportion of hours", height=420,
                      xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True, key="distribution_chart")
    st.dataframe(cd[["label", "lower", "upper", "train_count", "train_proportion", "validation_count",
                     "validation_proportion"]], hide_index=True, key="distribution_table",
                 column_config={"train_proportion": st.column_config.NumberColumn(format="%.4f"),
                                "validation_proportion": st.column_config.NumberColumn(format="%.4f")})
    st.caption("TV = ½ Σ |p_b − q_b| over the bins above: 0 means identical binned proportions, 1 no overlap. "
               "The value depends on the bin boundaries, which is why they are shown.")


def page_data_overview(art: Artifacts) -> None:
    csv = ROOT / art.config.get("data_path", "data/raw/hour.csv")
    if csv.is_file():
        hourly = load_source_data(str(csv), csv.stat().st_mtime)
        _section_source(art, hourly)
        st.divider()
        _section_audit(art, hourly)
    else:
        st.warning(f"`{csv.relative_to(ROOT)}` not found. Download it with `python scripts/download_data.py`.")
    st.divider()
    _section_distribution(art)


# ---- Forecast one hour (task 5.3; PDF pp.2, 12 §3, 14 §2, 15) ------------------------------
#
# The screen talks to ONE function, `forecast_one_hour`, which hides where the forecast comes from:
#   * saved model + preprocessing, inputs built at runtime   -> the real path (`runtime_forecast`)
#   * a DUMMY artifacts folder                               -> read the placeholder row from predictions.csv
# The file path is refused for any folder without the DUMMY marker, so the submitted app can never
# show a forecast that was read from a file instead of computed by the loaded model (PDF p.2).
# The recorded outcome is read by a separate function (`recorded_count`) and only after Reveal.

INTERVAL_MODELS = ("poisson", "bayesian")
OUTCOME_COLUMNS = ("actual", "signed_error", "abs_error")


@dataclass
class HourForecast:
    model: str
    timestamp: pd.Timestamp
    raw_mean: float
    point: float
    lower80: float | None = None
    upper80: float | None = None
    lower95: float | None = None
    upper95: float | None = None
    var_noise: float | None = None
    var_coef: float | None = None
    var_total: float | None = None
    source: str = ""


def _opt(value) -> float | None:
    return None if pd.isna(value) else float(value)


def forecast_from_placeholder_file(pred: pd.DataFrame, model: str, t: pd.Timestamp) -> HourForecast | None:
    """DUMMY-only provider. Outcome columns are dropped first, so the recorded count cannot reach
    the forecast even by accident (checked in checks/test_forecast_screen.py)."""
    rows = pred.drop(columns=list(OUTCOME_COLUMNS))
    rows = rows[(rows["period"] == "test") & (rows["model"] == model) & (rows["timestamp"] == t)]
    if rows.empty:
        return None
    r = rows.iloc[0]
    return HourForecast(
        model=model, timestamp=t, raw_mean=float(r["raw_mean"]), point=float(r["point"]),
        lower80=_opt(r["lower80"]), upper80=_opt(r["upper80"]), lower95=_opt(r["lower95"]), upper95=_opt(r["upper95"]),
        var_noise=_opt(r["var_noise"]), var_coef=_opt(r["var_coef"]), var_total=_opt(r["var_total"]),
        source="DUMMY predictions.csv (placeholder until saved models exist)",
    )


# -- the real path (5.3.4, 5.3.5): inputs built now, from what was known at the start of hour t ----------
#
# The predictor receives ONLY the completed hours t-168h .. t-1h (the longest lag is one week; the 24-hour
# mean needs t-24h .. t-1h) and the target hour's CALENDAR fields (holiday, workingday). The target's cnt
# and weather are never passed in, not even as a column the code could read by mistake. The pipeline
# builds the same inputs from the full series; checks/test_forecast_screen.py shows both agree for every
# test hour and model (task 5.6), and that the window cannot reach t or later.

HISTORY_WINDOW_HOURS = 168
CALENDAR_OF_TARGET = ("holiday", "workingday")
WEEKDAY_NAMES = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")  # UCI: Sunday = 0
HISTORY_LABELS = {
    "previous_hour_count": "Count one hour earlier",
    "previous_day_count": "Count 24 hours earlier",
    "previous_week_count": "Count 168 hours earlier",
    "previous_24_hour_mean": "Mean of previous 24 counts",
    "previous_hour_temp": "Previous-hour temperature (normalised)",
    "previous_hour_hum": "Previous-hour humidity (normalised)",
    "previous_hour_windspeed": "Previous-hour wind speed (normalised)",
}


def known_at_issue_time(hourly: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """The data a forecast issued at the start of hour t may see: completed hours in [t-168h, t-1h] with
    all their columns, plus a row for t carrying only its calendar fields."""
    if t not in hourly.index:
        raise KeyError(f"{t:%Y-%m-%d %H:%M} is not a recorded hour")
    window = hourly.loc[(hourly.index >= t - pd.Timedelta(hours=HISTORY_WINDOW_HOURS)) & (hourly.index < t)]
    target_calendar = hourly.loc[[t], list(CALENDAR_OF_TARGET)]
    return pd.concat([window, target_calendar]).sort_index()


def runtime_raw_inputs(hourly: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """One row of raw inputs (values, __source, __missing) for target t, built from `known_at_issue_time`."""
    import features

    return features.build_raw_features(known_at_issue_time(hourly, t), pd.DatetimeIndex([t], name="timestamp"))


def runtime_forecast(prep, fitted: dict, hourly: pd.DataFrame, model: str, t: pd.Timestamp):
    """(HourForecast, raw input row) from the loaded preprocessing and model. No Streamlit, no outcome."""
    raw = runtime_raw_inputs(hourly, t)
    X, _ = prep.transform(raw)
    fc = fitted[model].predict(X, calendar=raw[["hour", "workingday"]])

    def one(v):
        return None if v is None else float(np.asarray(v, dtype=float)[0])

    return HourForecast(
        model=model, timestamp=t, raw_mean=one(fc.raw_mean), point=one(fc.point),
        lower80=one(fc.lower80), upper80=one(fc.upper80), lower95=one(fc.lower95), upper95=one(fc.upper95),
        var_noise=one(fc.var_noise), var_coef=one(fc.var_coef), var_total=one(fc.var_total),
        source=f"computed now by the saved `{MODELS_SUBDIR}/{model}.joblib` from inputs built at runtime",
    ), raw


def inputs_used_table(raw: pd.DataFrame, prep, model: str) -> pd.DataFrame:
    """PDF p.15 §2 / p.7: each input with its value, source time or calendar origin, missing flag and the
    training-median replacement. The baseline uses only hour and workingday; the rest is marked Unused."""
    filled, _flags = prep.impute(raw)
    return input_rows(raw.iloc[0], {name: float(filled[name].iloc[0]) for name in HISTORY_LABELS}, model)


def _num(value: float) -> str:
    return f"{float(value):.4f}".rstrip("0").rstrip(".")


def input_rows(r: pd.Series, used: dict[str, float], model: str) -> pd.DataFrame:
    """The Inputs used table for one target hour. `r` holds the raw inputs (value, __source, __missing);
    `used` the value each history input was given before scaling: the looked-up value, or the training
    median when it was missing. Shared by screen 2 (built at runtime) and Largest errors (inputs.csv)."""
    used_by_baseline = {"hour", "workingday"}

    def usage(name: str) -> str:
        if model != "baseline":
            return "Used"
        return "Used (lookup key)" if name in used_by_baseline else "Unused by this model"

    rows = [
        ("hour", "Hour of day", f"{int(r['hour']):02d}", "calendar of the target hour"),
        ("weekday", "Weekday (Sunday = 0)", f"{int(r['weekday'])} ({WEEKDAY_NAMES[int(r['weekday'])]})",
         "calendar of the target hour"),
        ("month", "Month", f"{int(r['month'])}", "calendar of the target hour"),
        ("holiday", "Holiday", f"{int(r['holiday'])}", "calendar of the target hour"),
        ("workingday", "Working day", f"{int(r['workingday'])}", "calendar of the target hour"),
    ]
    def given(name: str, value: str) -> str:              # the baseline receives only its two lookup keys
        return "" if usage(name) == "Unused by this model" else value

    table = [{"Input": label, "Name": name, "Value": value, "Source": source, "Missing": "No",
              "Training-median replacement": "", "Value given to the model (before scaling)": given(name, value),
              "Use": usage(name)} for name, label, value, source in rows]
    for name, label in HISTORY_LABELS.items():
        missing = bool(r[f"{name}__missing"])
        table.append({
            "Input": label, "Name": name,
            "Value": "" if missing else _num(r[name]),
            "Source": str(r[f"{name}__source"]).replace("..", " to "),
            "Missing": "Yes" if missing else "No",
            "Training-median replacement": _num(used[name]) if missing else "",
            "Value given to the model (before scaling)": given(name, _num(used[name])),
            "Use": usage(name),
        })
    return pd.DataFrame(table)


def saved_forecast(pred: pd.DataFrame, model: str, t: pd.Timestamp) -> float | None:
    """The saved point forecast for the same model/hour, read WITHOUT the outcome columns."""
    rows = pred.drop(columns=list(OUTCOME_COLUMNS))
    hit = rows.loc[(rows["period"] == "test") & (rows["model"] == model) & (rows["timestamp"] == t), "point"]
    return None if hit.empty else float(hit.iloc[0])


MODELS_SUBDIR = "models"


@st.cache_resource(show_spinner="Loading the saved models…", max_entries=2)
def load_frozen_objects(models_dir: str, signature: tuple):
    """(preprocessor, {model: fitted model}, manifest), loaded once, exactly as train_evaluate saved them."""
    import features
    import train_evaluate

    return train_evaluate.load_frozen_models(Path(models_dir), features.Preprocessor.load)


def forecast_one_hour(art: Artifacts, model: str, t: pd.Timestamp) -> tuple[HourForecast | None, str | None]:
    """Return (forecast, None) or (None, message). Never returns a made-up number."""
    if art.is_dummy:
        fc = forecast_from_placeholder_file(art.tables["predictions"], model, t)
        return (fc, None) if fc else (None, f"No placeholder forecast for {MODEL_LABELS[model]} at {t:%Y-%m-%d %H:%M}.")
    if not art.models_available:
        return None, ("Saved models were not found in `models/`, so no forecast can be computed. "
                      "Run `python train_evaluate.py --config config.json`.")
    csv = ROOT / art.config.get("data_path", "data/raw/hour.csv")
    if not csv.is_file():
        return None, (f"`{art.config.get('data_path')}` was not found, so the inputs cannot be built. "
                      "Download it with `python scripts/download_data.py`.")
    try:
        prep, fitted, _ = load_frozen_objects(str(art.directory / MODELS_SUBDIR), _dir_signature(art.directory))
        hourly = load_source_data(str(csv), csv.stat().st_mtime)
        fc, _raw = runtime_forecast(prep, fitted, hourly, model, t)
    except Exception as exc:  # a broken artifact must give a message, never a number
        return None, f"The forecast could not be computed: {type(exc).__name__}: {exc}"
    return fc, None


def recorded_count(art: Artifacts, t: pd.Timestamp) -> int | None:
    """The outcome, read only when the analyst presses Reveal."""
    pred = art.tables["predictions"]
    hit = pred.loc[(pred["period"] == "test") & (pred["timestamp"] == t), "actual"]
    return None if hit.empty else int(hit.iloc[0])


def _inputs_used_section(art: Artifacts, model: str, t: pd.Timestamp) -> None:
    if art.is_dummy or not art.models_available:
        st.info("The Inputs used table needs the saved preprocessing, so it is shown with real artifacts only.")
        return
    csv = ROOT / art.config.get("data_path", "data/raw/hour.csv")
    prep, fitted, _ = load_frozen_objects(str(art.directory / MODELS_SUBDIR), _dir_signature(art.directory))
    raw = runtime_raw_inputs(load_source_data(str(csv), csv.stat().st_mtime), t)
    table = inputs_used_table(raw, prep, model)
    st.dataframe(table, hide_index=True, key="fc_inputs_used")
    n_missing = int((table["Missing"] == "Yes").sum())
    st.caption("Calendar inputs describe the target hour and are known in advance. History inputs come only from "
               f"hours that ended before {t:%H:%M} (window {t - pd.Timedelta(hours=HISTORY_WINDOW_HOURS):%Y-%m-%d %H:%M}"
               f" to {t - pd.Timedelta(hours=1):%Y-%m-%d %H:%M}); this hour's own count and weather are not read. "
               + (f"{n_missing} history input(s) missing: the model received the training median and a missing "
                  "flag set to 1." if n_missing else "No history input is missing for this hour."))
    if model == "baseline":
        base = fitted["baseline"]
        key = (int(raw["hour"].iloc[0]), int(raw["workingday"].iloc[0]))
        hit = base.table_[(base.table_["hour"] == key[0]) & (base.table_["workingday"] == key[1])]
        label = f"({key[0]:02d}:00, {'working day' if key[1] else 'weekend/holiday'})"
        if hit.empty:
            st.caption(f"Baseline lookup: {label} never occurred in training, so the forecast is the overall "
                       f"training mean {base.overall_mean_:.2f}.")
        else:
            st.caption(f"Baseline lookup: training mean for {label} = {float(hit['mean'].iloc[0]):.2f} rentals, "
                       f"from n = {int(hit['n'].iloc[0])} training hours.")


def observed_test_hours(pred: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(pred.loc[pred["period"] == "test", "timestamp"].unique()))


def _reset_forecast_state(selection) -> None:
    st.session_state["fc_selection"] = selection
    st.session_state["fc_result"] = None
    st.session_state["fc_revealed"] = False


def page_forecast(art: Artifacts) -> None:
    st.caption(period_label(art.config, "test"))
    if not require(art, PAGE_REQUIREMENTS["Forecast one hour"]):
        return
    hours = observed_test_hours(art.tables["predictions"])
    if hours.empty:
        st.warning("`predictions.csv` has no test-period hours.")
        return
    default_model = art.config.get("default_model") if art.config_is_frozen else None

    # -- 5.3.1 selectors: only RECORDED test hours can be chosen ------------------------------
    example = pd.Timestamp("2012-08-01 08:00")  # PDF p.15 worked replay
    start_t = example if example in hours else hours[0]
    c1, c2, c3 = st.columns([1, 1, 1.4])
    day = c1.date_input("Test date", value=start_t.date(), min_value=hours[0].date(),
                        max_value=hours[-1].date(), key="fc_day")
    on_day = hours[hours.normalize() == pd.Timestamp(day)]
    if on_day.empty:
        st.warning(f"No recorded hours on {day}. Pick another date.")
        return
    default_hour = start_t.hour if start_t.normalize() == pd.Timestamp(day) else on_day[0].hour
    hour = c2.selectbox("Hour", list(on_day.hour), format_func=lambda h: f"{h:02d}:00–{h:02d}:59",
                        index=list(on_day.hour).index(default_hour) if default_hour in on_day.hour else 0, key="fc_hour")
    model = c3.selectbox("Model", MODEL_IDS, format_func=MODEL_LABELS.get, key="fc_model",
                         index=MODEL_IDS.index(default_model) if default_model in MODEL_IDS else 0)
    missing = sorted(set(range(24)) - set(on_day.hour))
    if missing:
        st.caption("Not selectable on this date (no record, so nothing to forecast or score): "
                   + ", ".join(f"{h:02d}:00" for h in missing))

    t = pd.Timestamp(day) + pd.Timedelta(hours=int(hour))
    selection = (t, model)
    if st.session_state.get("fc_selection") != selection:  # any change clears forecast AND reveal
        _reset_forecast_state(selection)

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Forecast", type="primary", key="fc_go"):
        fc, message = forecast_one_hour(art, model, t)
        st.session_state["fc_result"] = fc
        st.session_state["fc_message"] = message
        st.session_state["fc_revealed"] = False
    fc: HourForecast | None = st.session_state.get("fc_result")
    if b2.button("Reveal actual count", key="fc_reveal", disabled=fc is None):
        st.session_state["fc_revealed"] = True

    if fc is None:
        if st.session_state.get("fc_message") and st.session_state.get("fc_selection") == selection:
            st.warning(st.session_state["fc_message"])
        return

    # -- 5.3.2 the forecast ----------------------------------------------------------------
    settings = format_params(json.dumps(art.config.get("selected", {}).get(model, {})))
    reference = art.config.get("model_files", {}).get("models", {}).get(model)
    default_note = " (default model)" if model == art.config.get("default_model") else ""
    st.markdown(f"**{MODEL_LABELS[model]}**{default_note} · setting: `{settings}`"
                + (f" · model file `{reference}`" if reference else "")
                + f" · target hour **{t:%Y-%m-%d %H:%M}–{t:%H}:59** ({t:%A}) · {period_label(art.config, 'test')}")
    m1, m2 = st.columns(2)
    m1.metric("Point forecast (rentals in this hour)", f"{fc.point:.2f}")
    m2.metric("Raw model mean", f"{fc.raw_mean:.4f}",
              help="Unclipped mean. Ridge, Lasso and Bayesian point forecasts are max(0, raw mean).")
    if fc.raw_mean < 0:
        st.caption("The raw mean is negative, so the point forecast is clipped to 0. Intervals use the raw mean.")

    if model in INTERVAL_MODELS:
        st.dataframe(
            pd.DataFrame({"Nominal level": ["80%", "95%"], "Lower": [fc.lower80, fc.lower95],
                          "Upper": [fc.upper80, fc.upper95]}),
            hide_index=True, key="fc_intervals", column_config={"Lower": NUM2, "Upper": NUM2},
        )
        kind = ("Poisson(μ) quantiles, μ treated as fixed" if model == "poisson"
                else "Gaussian μ* ± z·√v*; negative endpoints are kept, not truncated")
        st.caption(f"Central prediction intervals: {kind}.")
    else:
        st.info("Prediction intervals: **Unavailable**. This model has no predictive distribution.")

    if model == "bayesian":
        v1, v2, v3 = st.columns(3)
        v1.metric("Observation-noise variance σ²", f"{fc.var_noise:.2f}")
        v2.metric("Coefficient-uncertainty variance φᵀSφ", f"{fc.var_coef:.2f}")
        v3.metric("Total predictive variance v*", f"{fc.var_total:.2f}")

    st.markdown("**Inputs used**")
    _inputs_used_section(art, model, t)

    saved = None if art.is_dummy else saved_forecast(art.tables["predictions"], model, t)
    if saved is not None:
        tol = float(art.config.get("prediction_tolerance", 1e-6))
        gap = abs(saved - fc.point)
        if gap <= tol:
            st.caption(f"Forecast source: {fc.source}. Agrees with the saved forecast in `predictions.csv` "
                       f"(|difference| = {gap:.1e}, tolerance {tol:g}).")
        else:
            st.error(f"The runtime forecast differs from the saved one in `predictions.csv` by {gap:.3g} "
                     f"(tolerance {tol:g}). The saved models and results are out of step; regenerate them.")
    else:
        st.caption(f"Forecast source: {fc.source}")

    # -- 5.3.3 reveal -----------------------------------------------------------------------
    if st.session_state.get("fc_revealed"):
        actual = recorded_count(art, t)
        if actual is None:
            st.warning("No recorded count for this hour.")
            return
        st.markdown("**Revealed outcome**")
        r1, r2, r3 = st.columns(3)
        r1.metric("Recorded count", f"{actual:,}")
        r2.metric("Signed error (actual − forecast)", f"{actual - fc.point:+.2f}")
        r3.metric("Absolute error", f"{abs(actual - fc.point):.2f}")


# ---- Compare models (task 5.4; PDF pp.13 §4, 16 §3, 17 §1) -------------------------------
# Rule: this screen computes NO metric. Every number comes from a saved file.


def format_params(params_json) -> str:
    """'{"alpha": 1.0}' -> 'alpha=1'; empty/none -> '—' (the baseline has no hyperparameters)."""
    if not isinstance(params_json, str) or not params_json.strip():
        return "—"
    params = json.loads(params_json)
    return ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in params.items()) or "—"


def validation_selection_summary(validation: pd.DataFrame, default_model: str | None) -> pd.DataFrame:
    """One row per model: the candidate that won on validation MAE (validation_results.csv,
    experiment=model_selection, selected=True). Rank uses the documented tie rule (MAE, then model order)."""
    sel = validation[(validation["experiment"] == "model_selection") & (validation["selected"].astype(bool))]
    sel = sel.set_index("model").reindex(list(MODEL_IDS))
    order = sorted(
        (m for m in MODEL_IDS if pd.notna(sel.loc[m, "val_mae"])),
        key=lambda m: (sel.loc[m, "val_mae"], MODEL_IDS.index(m)),
    )
    return pd.DataFrame({
        "Model": [MODEL_LABELS[m] for m in MODEL_IDS],
        "Selected setting": [format_params(sel.loc[m, "params"]) for m in MODEL_IDS],
        "Validation MAE": sel["val_mae"].to_numpy(dtype=float),
        "Validation hours": sel["n_hours"].to_numpy(dtype=float),
        "Rank": [order.index(m) + 1 if m in order else None for m in MODEL_IDS],
        "Default": ["★ default" if m == default_model else "" for m in MODEL_IDS],
    })


def test_score_summary(metrics: pd.DataFrame, default_model: str | None) -> pd.DataFrame:
    """One row per model in the FIXED model order (never sorted by test score), straight from metrics.csv."""
    m = metrics[metrics["period"] == "test"].set_index("model").reindex(list(MODEL_IDS))
    return pd.DataFrame({
        "Model": [MODEL_LABELS[x] for x in MODEL_IDS],
        "MAE": m["mae"].to_numpy(dtype=float),
        "RMSE": m["rmse"].to_numpy(dtype=float),
        "Test hours": m["n_hours"].to_numpy(dtype=float),
        "Training time (s)": m["train_seconds"].to_numpy(dtype=float),
        "Default": ["★ default" if x == default_model else "" for x in MODEL_IDS],
    })


def displayed_forecast_rows(pred: pd.DataFrame, model: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Test-period rows of one model whose target hour falls on [start, end] (whole days, inclusive).
    The SAME frame is drawn, shown in the table and offered for download."""
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end) + pd.Timedelta(days=1)
    mask = (pred["period"] == "test") & (pred["model"] == model) & (pred["timestamp"] >= lo) & (pred["timestamp"] < hi)
    return pred.loc[mask, list(PREDICTION_COLUMNS)].sort_values("timestamp").reset_index(drop=True)


def csv_bytes(df: pd.DataFrame) -> bytes:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.to_csv(index=False).encode("utf-8")


NUM4 = st.column_config.NumberColumn(format="%.4f")
NUM2 = st.column_config.NumberColumn(format="%.2f")
NUM3 = st.column_config.NumberColumn(format="%.3f")
NUM0 = st.column_config.NumberColumn(format="%d")


def _section_scores(art: Artifacts, default_model: str | None) -> None:
    st.subheader("1 · Model selection on validation, then the full test period")
    if default_model is None:
        st.info("Default not selected yet: the frozen `config.json` written by the pipeline has no `default_model`.")
    st.markdown(f"**Validation selection** · {period_label(art.config, 'validation')}")
    if require(art, ("validation_results",)):
        st.dataframe(
            validation_selection_summary(art.tables["validation_results"], default_model),
            hide_index=True, use_container_width=True, key="validation_summary",
            column_config={"Validation MAE": NUM4, "Validation hours": NUM0, "Rank": NUM0},
        )
        st.caption(
            "Rank uses unrounded validation MAE (shown to 4 decimals; ties broken by model order). "
            "Small differences in the third decimal place between the top linear models are negligible in practice. "
            "★ = saved default (lowest validation MAE)."
        )

    st.markdown(f"**Full test period scores** · {period_label(art.config, 'test')}")
    if require(art, ("metrics",)):
        scores = test_score_summary(art.tables["metrics"], default_model)
        st.dataframe(
            scores, hide_index=True, use_container_width=True, key="test_summary",
            column_config={"MAE": NUM2, "RMSE": NUM2, "Test hours": NUM0, "Training time (s)": NUM3},
        )
        missing = [MODEL_LABELS[m] for m, v in zip(MODEL_IDS, scores["MAE"]) if pd.isna(v)]
        if missing:
            st.warning("No saved test scores for: " + ", ".join(missing) + ". Their cells are left empty, not zero.")
        hours = scores["Test hours"].dropna().unique()
        if len(hours) > 1:
            st.warning("Models were scored on different numbers of test hours. PDF p.16 requires the same hours for all.")
        definition = art.config.get("training_time_definition", "not documented yet (task 4.8)")
        st.caption(f"Rows in fixed model order, not sorted by test score. Training time: {definition}")
        st.download_button(
            "Download complete score table (metrics.csv)",
            data=(art.directory / TABLE_FILES["metrics"]).read_bytes(),
            file_name="metrics.csv", mime="text/csv", key="download_metrics",
        )

    if art.has("validation_results"):
        with st.expander("All validation candidates (how each setting was chosen)"):
            v = art.tables["validation_results"]
            grid = v[v["experiment"] == "model_selection"].copy()
            grid["order"] = grid["model"].map(MODEL_IDS.index)
            grid = grid.sort_values(["order", "val_mae"])
            st.dataframe(
                pd.DataFrame({
                    "Model": grid["model"].map(MODEL_LABELS).to_numpy(),
                    "Setting": grid["params"].map(format_params).to_numpy(),
                    "Validation MAE": grid["val_mae"].to_numpy(dtype=float),
                    "Validation hours": grid["n_hours"].to_numpy(dtype=float),
                    "Selected": grid["selected"].astype(bool).map({True: "✓", False: ""}).to_numpy(),
                }),
                hide_index=True, use_container_width=True, key="validation_grid",
                column_config={"Validation MAE": NUM4, "Validation hours": NUM0},
            )


def _section_poisson(art: Artifacts) -> None:
    st.subheader("2 · Poisson probability score")
    st.caption(period_label(art.config, "test"))
    if not require(art, ("metrics",)):
        return
    m = art.tables["metrics"]
    row = m[(m["period"] == "test") & (m["model"] == "poisson")]
    if row.empty or pd.isna(row["poisson_nll"].iloc[0]):
        st.warning("`metrics.csv` has no `poisson_nll` for the Poisson model.")
        return
    a, b = st.columns(2)
    a.metric("Mean −log P(Y = y | μ)", f"{row['poisson_nll'].iloc[0]:.4f}")
    b.metric("Evaluated test hours", f"{int(row['n_hours'].iloc[0]):,}")
    st.caption(
        "Average negative log-probability that the fitted Poisson(μ) assigns to the recorded count "
        "(natural log; lower is better). A discrete count-probability score, not a Gaussian density score, "
        "so it is shown for the Poisson model only."
    )


def _section_actual_vs_predicted(art: Artifacts, default_model: str | None) -> None:
    st.subheader("3 · Actual vs predicted")
    if not require(art, ("predictions",)):
        return
    pred = art.tables["predictions"]
    bounds = art.config["periods"]["test"]
    t_start, t_end = pd.Timestamp(bounds["start"]).date(), pd.Timestamp(bounds["end"]).date()

    c1, c2 = st.columns([1, 2])
    model = c1.selectbox(
        "Model", MODEL_IDS, format_func=MODEL_LABELS.get, key="compare_model",
        index=MODEL_IDS.index(default_model) if default_model in MODEL_IDS else 0,
    )
    picked = c2.date_input(
        "Test date range", value=(t_start, min(t_start + dt.timedelta(days=6), t_end)),
        min_value=t_start, max_value=t_end, key="compare_range",
    )
    if not isinstance(picked, (tuple, list)) or len(picked) != 2:
        st.info("Pick an end date to complete the range.")
        return
    start, end = picked
    rows = displayed_forecast_rows(pred, model, start, end)
    label = f"{MODEL_LABELS[model]} · test period, {start} – {end}"
    if rows.empty:
        st.warning(f"No saved test forecasts for {label}.")
        return

    calendar = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    plotted = rows.set_index("timestamp").reindex(calendar)  # missing hours stay NaN -> gaps, never 0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=calendar, y=plotted["actual"], name="Recorded count", mode="lines", connectgaps=False))
    fig.add_trace(go.Scatter(x=calendar, y=plotted["point"], name="Point forecast", mode="lines",
                             connectgaps=False, line=dict(dash="dash")))
    fig.update_layout(title=label, xaxis_title="Target hour", yaxis_title="Rentals per hour",
                      height=420, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    st.plotly_chart(fig, use_container_width=True)
    n_missing = len(calendar) - len(rows)
    st.caption(f"{len(rows):,} forecast hours shown; {n_missing} hour(s) in this range have no record and appear as gaps.")

    with st.expander(f"Displayed forecast rows ({len(rows):,})"):
        st.dataframe(rows, hide_index=True, key="displayed_rows")
    st.download_button(
        "Download displayed forecasts (CSV)", data=csv_bytes(rows),
        file_name=f"forecasts_test_{model}_{start}_{end}.csv", mime="text/csv", key="download_rows",
    )


def page_compare(art: Artifacts) -> None:
    st.caption(f"{period_label(art.config, 'validation')} · {period_label(art.config, 'test')}")
    default_model = art.config.get("default_model") if art.config_is_frozen else None
    _section_scores(art, default_model)
    st.divider()
    _section_poisson(art)
    st.divider()
    _section_actual_vs_predicted(art, default_model)


# ---- Inspect model behaviour (task 5.5; PDF pp.17 §3, 18 §2, 19 §2, 21 §1-2) ----------------------------
# Same rule as Compare models: no score is computed here. Coverage, widths, validation MAEs, coefficient
# counts and hourly residuals are read from the saved files. The app only selects, sorts and labels rows.

INSPECT_TABS = ("Interval coverage", "Regularisation", "History experiment", "Largest errors", "Residuals by hour")
LEVELS = (0.8, 0.95)
LARGEST_ERRORS_N = 10
UNAVAILABLE = "Unavailable: no test hours in this group"
INPUT_SET_LABELS = {
    "calendar_only": ("Calendar only", "Hour, weekday, month, holiday and workingday (hour, weekday and month one-hot)."),
    "full": ("Full required input set",
             "The same calendar inputs, plus the counts 1, 24 and 168 hours earlier, the mean of the previous 24 "
             "counts, the previous-hour temperature, humidity and wind speed, and the seven missing-history flags."),
}


def _alpha_label(alpha: float) -> str:
    return f"{alpha:g}"


# -- Interval coverage (PDF p.17 §2-3) ------------------------------------------------------------------


def coverage_rows(cov: pd.DataFrame, model: str, level: float, group_type: str) -> pd.DataFrame:
    rows = cov[(cov["model"] == model) & np.isclose(cov["level"], level) & (cov["group_type"] == group_type)].copy()
    rows["order"] = pd.to_numeric(rows["group"], errors="coerce")
    return rows.sort_values("order", kind="stable").reset_index(drop=True)


def coverage_table(cov: pd.DataFrame, model: str, level: float, group_type: str) -> pd.DataFrame:
    """One row per group, from metrics_coverage.csv: n, observed and nominal coverage in %, mean width."""
    rows = coverage_rows(cov, model, level, group_type)
    if group_type == "hour":
        groups = [f"{int(g):02d}:00" for g in rows["order"]]
    else:
        groups = [f"{int(g)} ({'working day' if int(g) == 1 else 'weekend/holiday'})" for g in rows["order"]]
    n = rows["n"].to_numpy(dtype=int)
    return pd.DataFrame({
        "Hour of day" if group_type == "hour" else "workingday": groups,
        "Hours (n)": n,
        "Observed coverage (%)": rows["coverage"].to_numpy(dtype=float) * 100,
        "Nominal (%)": rows["nominal"].to_numpy(dtype=float) * 100,
        "Mean width (rentals)": rows["mean_width"].to_numpy(dtype=float),
        "Status": [UNAVAILABLE if k == 0 else "" for k in n],
    })


PCT1 = st.column_config.NumberColumn(format="%.1f")


def _panel_coverage(art: Artifacts) -> None:
    st.caption(f"{period_label(art.config, 'test')} · saved interval endpoints from `predictions.csv`, scored in "
               "`metrics_coverage.csv`")
    if not require(art, ("metrics_coverage",)):
        return
    cov = art.tables["metrics_coverage"]
    c1, c2 = st.columns(2)
    model = c1.selectbox("Model", INTERVAL_MODELS, format_func=MODEL_LABELS.get, key="cov_model")
    level = c2.selectbox("Nominal level", LEVELS, format_func=lambda x: f"{x:.0%}", key="cov_level")
    overall = coverage_rows(cov, model, level, "all")
    if overall.empty:
        st.warning(f"`metrics_coverage.csv` has no rows for {MODEL_LABELS[model]} at {level:.0%}.")
        return
    o = overall.iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observed coverage", "Unavailable" if int(o["n"]) == 0 else f"{o['coverage'] * 100:.1f}%")
    m2.metric("Nominal level", f"{o['nominal'] * 100:.0f}%")
    m3.metric("Mean width (rentals)", "Unavailable" if int(o["n"]) == 0 else f"{o['mean_width']:.2f}")
    m4.metric("Test hours", f"{int(o['n']):,}")
    kind = ("Poisson(μ) quantiles, μ treated as fixed" if model == "poisson"
            else "Gaussian μ* ± z·√v*, negative lower endpoints kept as saved")
    st.caption(f"An interval covers an outcome when lower ≤ actual ≤ upper, both bounds included. Intervals: {kind}. "
               "Read coverage together with width: a wide interval covers more outcomes but says less.")

    by_hour = coverage_table(cov, model, level, "hour")
    fig = go.Figure(go.Bar(x=by_hour["Hour of day"], y=by_hour["Observed coverage (%)"], name="Observed coverage",
                           customdata=by_hour["Hours (n)"], hovertemplate="%{x}: %{y:.1f}% of n = %{customdata}<extra></extra>"))
    fig.add_hline(y=level * 100, line_dash="dash")
    fig.add_annotation(x=1.01, xref="paper", xanchor="left", y=level * 100, yref="y",
                       text=f"nominal {level:.0%}", showarrow=False)
    fig.update_layout(title=f"Observed {level:.0%} coverage by hour of day · {MODEL_LABELS[model]} · test period",
                      xaxis_title="Hour of day of the target", yaxis_title="Observed coverage (%)",
                      yaxis_range=[0, 105], margin=dict(r=100), height=380)
    st.plotly_chart(fig, use_container_width=True, key="cov_chart")

    config = {"Observed coverage (%)": PCT1, "Nominal (%)": PCT1, "Mean width (rentals)": NUM2, "Hours (n)": NUM0}
    st.markdown("**By hour of day**")
    st.dataframe(by_hour, hide_index=True, use_container_width=True, key="cov_by_hour", column_config=config)
    st.markdown("**By workingday**")
    st.dataframe(coverage_table(cov, model, level, "workingday"), hide_index=True, use_container_width=True,
                 key="cov_by_workingday", column_config=config)
    sizes = by_hour["Hours (n)"]
    st.caption(f"Each group is scored on its own n. Hour groups hold {sizes.min()}–{sizes.max()} test hours, "
               "so one hour's coverage is less precise than the overall figure.")


# -- Regularisation (PDF p.18 §2) ------------------------------------------------------------------------


def lasso_penalty_table(validation: pd.DataFrame) -> pd.DataFrame:
    rows = validation[validation["experiment"] == "lasso_path"].copy()
    rows["alpha"] = rows["params"].map(lambda p: float(json.loads(p)["alpha"]))
    rows = rows.sort_values("alpha").reset_index(drop=True)
    return pd.DataFrame({
        "Penalty α": rows["alpha"].to_numpy(dtype=float),
        "Validation MAE": rows["val_mae"].to_numpy(dtype=float),
        "Validation hours": rows["n_hours"].to_numpy(dtype=int),
        "Non-zero coefficients": rows["n_nonzero_coef"].to_numpy(dtype=int),
        "Selected": rows["selected"].astype(bool).map({True: "✓ selected", False: ""}).to_numpy(),
    })


def _is_true(value) -> bool:
    return value is True or str(value) == "True"


def lasso_coefficients(path: pd.DataFrame, alpha: float) -> tuple[float | None, pd.DataFrame]:
    """(intercept, table of feature / coefficient / zero) for one tested penalty, in the saved column order."""
    rows = path[np.isclose(path["alpha"], alpha)]
    icpt = rows.loc[rows["term"] == "intercept", "coefficient"]
    coef = rows[rows["term"] == "coefficient"]
    return (None if icpt.empty else float(icpt.iloc[0])), pd.DataFrame({
        "Feature": coef["feature"].to_numpy(),
        "Coefficient": coef["coefficient"].to_numpy(dtype=float),
        "Zero": coef["nonzero"].map(lambda v: "" if _is_true(v) else "zero").to_numpy(),
    })


def lasso_comparison(path: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coefficients of every feature (rows) at every tested penalty (columns), plus the matching zero mask."""
    coef = path[path["term"] == "coefficient"]
    order = list(dict.fromkeys(coef["feature"]))
    alphas = sorted(coef["alpha"].unique())
    values = coef.pivot(index="feature", columns="alpha", values="coefficient").reindex(index=order, columns=alphas)
    zero = (coef.assign(z=~coef["nonzero"].map(_is_true))
            .pivot(index="feature", columns="alpha", values="z").reindex(index=order, columns=alphas))
    names = [f"α={_alpha_label(a)}" for a in alphas]
    values.columns, zero.columns = names, names
    values.index.name = zero.index.name = "Feature"
    return values, zero.astype(bool)


def comparison_display(values: pd.DataFrame, zero: pd.DataFrame) -> pd.DataFrame:
    """Text view of `lasso_comparison`: a coefficient with 4 decimals, or `0` where it is zero at that penalty,
    plus the list of penalties at which each feature is zero. (Text, not a pandas Styler: Styler imports
    matplotlib, which emits a deprecation warning with the pinned versions.)"""
    cells = values.map(lambda v: f"{v:+.4f}").where(~zero, "0")
    zero_at = zero.apply(lambda r: ", ".join(c.removeprefix("α=") for c, z in r.items() if z) or "never", axis=1)
    return pd.concat([pd.DataFrame({"Feature": values.index, "Zero at penalties α": zero_at.to_numpy()},
                                   index=values.index), cells], axis=1).reset_index(drop=True)


def _penalty_figure(table: pd.DataFrame, y: str, y_title: str, title: str) -> go.Figure:
    sel = table[table["Selected"] != ""]
    fig = go.Figure(go.Scatter(x=table["Penalty α"], y=table[y], mode="lines+markers", name="tested penalties",
                               hovertemplate="α=%{x:g}: %{y}<extra></extra>"))
    if not sel.empty:
        fig.add_trace(go.Scatter(x=sel["Penalty α"], y=sel[y], mode="markers", name="selected on validation",
                                 marker=dict(size=14, symbol="star")))
    fig.update_layout(title=title, xaxis_title="Lasso penalty α (log scale; markers = tested values)",
                      yaxis_title=y_title, height=360, legend=dict(orientation="h", y=-0.3))
    fig.update_xaxes(type="log", tickvals=table["Penalty α"], ticktext=[_alpha_label(a) for a in table["Penalty α"]])
    return fig


def _panel_regularisation(art: Artifacts) -> None:
    st.caption(f"{period_label(art.config, 'train')} (fit) · {period_label(art.config, 'validation')} (MAE) · "
               "saved fits, nothing is refitted here")
    if not require(art, ("validation_results", "lasso_path")):
        return
    table = lasso_penalty_table(art.tables["validation_results"])
    if table.empty:
        st.warning("`validation_results.csv` has no `lasso_path` rows.")
        return
    tol = art.config.get("lasso_experiment", {}).get("zero_tolerance", art.config.get("lasso_zero_tolerance"))
    left, right = st.columns(2)
    left.plotly_chart(_penalty_figure(table, "Validation MAE", "Validation MAE (rentals/hour)",
                                      "Validation MAE by penalty"), use_container_width=True, key="lasso_mae")
    right.plotly_chart(_penalty_figure(table, "Non-zero coefficients", "Non-zero predictor coefficients",
                                       "Retained coefficients by penalty"), use_container_width=True, key="lasso_nnz")
    st.dataframe(table, hide_index=True, key="lasso_penalties",
                 column_config={"Validation MAE": st.column_config.NumberColumn(format="%.4f"),
                                "Validation hours": NUM0, "Non-zero coefficients": NUM0})
    tol_text = "the saved tolerance" if tol is None else f"{float(tol):g}"
    st.caption(f"A coefficient counts as zero when |w| ≤ {tol_text}, the tolerance in `config.json`. The intercept is "
               "not counted. Validation MAE need not change monotonically with the penalty.")

    st.markdown("**Fitted coefficients at one penalty**")
    alphas = list(table["Penalty α"])
    selected = table.loc[table["Selected"] != "", "Penalty α"]
    start = alphas.index(selected.iloc[0]) if not selected.empty else 0
    alpha = st.selectbox("Penalty", alphas, index=start, format_func=lambda a: f"α = {_alpha_label(a)}"
                         + (" (selected)" if not selected.empty and a == selected.iloc[0] else ""), key="lasso_alpha")
    intercept, coefs = lasso_coefficients(art.tables["lasso_path"], alpha)
    a, b = st.columns([1, 3])
    a.metric("Intercept (shown separately)", "Unavailable" if intercept is None else f"{intercept:.4f}")
    a.metric("Non-zero coefficients", f"{int((coefs['Zero'] == '').sum())} of {len(coefs)}")
    b.dataframe(coefs, hide_index=True, key="lasso_coefficients", height=320,
                column_config={"Coefficient": st.column_config.NumberColumn(format="%.4f")})

    st.markdown("**Which coefficients become zero: all tested penalties**")
    values, zero = lasso_comparison(art.tables["lasso_path"])
    changing = zero.any(axis=1) & ~zero.all(axis=1)
    only = st.toggle(f"Only features that are zero at some penalties but not at all ({int(changing.sum())} of "
                     f"{len(values)})", value=True, key="lasso_only_changing")
    shown = comparison_display(values, zero)
    st.dataframe(shown[changing.to_numpy()] if only else shown, hide_index=True, key="lasso_comparison", height=420)
    st.caption("A cell shows `0` when the coefficient is zero at that penalty (within the tolerance above). "
               "Coefficients are on the scale of the transformed inputs "
               "(history inputs standardised; one-hot and 0/1 columns not). The inputs are exactly collinear: each "
               "one-hot block sums to one like the intercept, workingday + holiday equals the sum of weekday=1…5, and "
               "the four previous-hour missing flags are identical. So which of those columns keeps a weight is a "
               "property of this penalised fit, and a zero does not show that the quantity is unrelated to rentals.")


# -- History experiment (PDF p.19 §2) ----------------------------------------------------------------------


def history_table(validation: pd.DataFrame) -> pd.DataFrame:
    """The two selected rows (one per input set) of the Ridge input-set experiment."""
    rows = validation[(validation["experiment"] == "history") & validation["selected"].astype(bool)]
    rows = rows.set_index("input_set").reindex(list(INPUT_SET_LABELS))
    return pd.DataFrame({
        "Input set": [INPUT_SET_LABELS[k][0] for k in INPUT_SET_LABELS],
        "Selected Ridge penalty": [format_params(p) for p in rows["params"]],
        "Validation hours": rows["n_hours"].to_numpy(dtype=float),
        "Validation MAE": rows["val_mae"].to_numpy(dtype=float),
        "Inputs": [INPUT_SET_LABELS[k][1] for k in INPUT_SET_LABELS],
    })


def _panel_history(art: Artifacts) -> None:
    st.caption(f"{period_label(art.config, 'train')} (fit) · {period_label(art.config, 'validation')} (MAE) · "
               "Ridge regression, each input set tuned on its own penalty grid")
    if not require(art, ("validation_results",)):
        return
    v = art.tables["validation_results"]
    if not (v["experiment"] == "history").any():
        st.warning("`validation_results.csv` has no `history` rows.")
        return
    st.dataframe(history_table(v), hide_index=True, key="history_table",
                 column_config={"Validation MAE": st.column_config.NumberColumn(format="%.4f"),
                                "Validation hours": NUM0})
    summary = art.config.get("history_experiment", {})
    diff = summary.get("mae_calendar_only_minus_full")
    st.metric("Calendar-only MAE − full-input MAE", "Unavailable" if diff is None else f"{diff:+.4f} rentals/hour")
    st.caption("A positive difference means the full-input model had the lower validation error. The full set adds "
               "rental history and previous-hour weather together, so this comparison does not show which of the two "
               "made the difference, and it is not a causal effect. Test outcomes were not used here.")
    with st.expander("All tested penalties for both input sets"):
        grid = v[v["experiment"] == "history"].copy()
        grid["alpha"] = grid["params"].map(lambda p: float(json.loads(p)["alpha"]))
        grid["set_order"] = grid["input_set"].map(list(INPUT_SET_LABELS).index)
        grid = grid.sort_values(["set_order", "alpha"])
        st.dataframe(pd.DataFrame({
            "Input set": grid["input_set"].map(lambda k: INPUT_SET_LABELS[k][0]).to_numpy(),
            "Ridge penalty": grid["alpha"].to_numpy(dtype=float),
            "Validation MAE": grid["val_mae"].to_numpy(dtype=float),
            "Validation hours": grid["n_hours"].to_numpy(dtype=int),
            "Selected": grid["selected"].astype(bool).map({True: "✓", False: ""}).to_numpy(),
        }), hide_index=True, key="history_grid",
            column_config={"Validation MAE": st.column_config.NumberColumn(format="%.4f"), "Validation hours": NUM0})


# -- Largest errors (PDF p.21 §1) -------------------------------------------------------------------------


def largest_errors(pred: pd.DataFrame, model: str, n: int = LARGEST_ERRORS_N) -> pd.DataFrame:
    """The n largest absolute test errors of `model`, from predictions.csv. Deterministic order: larger
    absolute error first; equal absolute errors in timestamp order (earlier first)."""
    rows = pred[(pred["period"] == "test") & (pred["model"] == model)]
    rows = rows.sort_values(["abs_error", "timestamp"], ascending=[False, True], kind="mergesort").head(n)
    return pd.DataFrame({
        "Rank": np.arange(1, len(rows) + 1),
        "Timestamp": rows["timestamp"].dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
        "Model": [MODEL_LABELS[model]] * len(rows),
        "Actual count": rows["actual"].to_numpy(dtype=float),
        "Point forecast": rows["point"].to_numpy(dtype=float),
        "Signed residual (actual − forecast)": rows["signed_error"].to_numpy(dtype=float),
        "Absolute error": rows["abs_error"].to_numpy(dtype=float),
    })


def picked_rank(selection_rows, n: int) -> int:
    """Index of the row to detail: the clicked row, or the first (largest error) when none is selected."""
    rows = list(selection_rows or [])
    return rows[0] if rows and 0 <= rows[0] < n else 0


def saved_input_rows(inputs: pd.DataFrame, t: pd.Timestamp, model: str) -> pd.DataFrame | None:
    """The Inputs used table for hour t, read from inputs.csv (the values each saved forecast was built from)."""
    hit = inputs[inputs["timestamp"] == t]
    if hit.empty:
        return None
    r = hit.iloc[0]
    return input_rows(r, {name: float(r[f"{name}__used"]) for name in HISTORY_LABELS}, model)


def _panel_largest_errors(art: Artifacts, default_model: str | None) -> None:
    st.caption(f"{period_label(art.config, 'test')} · the default model chosen on validation, not the model that "
               "scores best on test")
    if default_model is None:
        st.info("No default model yet: the frozen `config.json` written by the pipeline has no `default_model`.")
        return
    if not require(art, ("predictions",)):
        return
    pred = art.tables["predictions"]
    top = largest_errors(pred, default_model)
    if top.empty:
        st.warning(f"`predictions.csv` has no test rows for {MODEL_LABELS[default_model]}.")
        return
    event = st.dataframe(top, hide_index=True, use_container_width=True, key="largest_errors", on_select="rerun",
                         selection_mode="single-row",
                         column_config={c: NUM2 for c in top.columns[4:]} | {"Rank": NUM0, "Actual count": NUM0})
    st.caption("Click a row to open that hour's forecast details below (the largest error is shown until you do). "
               "Order: absolute error, largest first; equal absolute errors by timestamp, earlier first.")

    i = picked_rank(event.selection.rows if event is not None else None, len(top))
    row = top.iloc[i]
    t = pd.Timestamp(row["Timestamp"])
    saved = pred[(pred["period"] == "test") & (pred["model"] == default_model) & (pred["timestamp"] == t)].iloc[0]
    st.markdown(f"#### Selected hour: {t:%Y-%m-%d %H:%M}–{t:%H}:59 ({t:%A}) · rank {i + 1} of {len(top)} · "
                f"{MODEL_LABELS[default_model]}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Actual count", f"{int(saved['actual']):,}")
    m2.metric("Point forecast", f"{saved['point']:.2f}")
    m3.metric("Signed residual", f"{saved['signed_error']:+.2f}")
    m4.metric("Raw model mean", f"{saved['raw_mean']:.4f}")
    if default_model in INTERVAL_MODELS:
        st.dataframe(pd.DataFrame({"Nominal level": ["80%", "95%"], "Lower": [saved["lower80"], saved["lower95"]],
                                   "Upper": [saved["upper80"], saved["upper95"]]}),
                     hide_index=True, key="le_intervals", column_config={"Lower": NUM2, "Upper": NUM2})
    else:
        st.caption("Prediction intervals: **Unavailable**. This model has no predictive distribution.")

    st.markdown("**Inputs used** (calendar of the target hour, history values with their source times, missing "
                "flags and training-median replacements)")
    if not require(art, ("inputs",)):
        return
    detail = saved_input_rows(art.tables["inputs"], t, default_model)
    if detail is None:
        st.warning(f"`inputs.csv` has no row for {t:%Y-%m-%d %H:%M}.")
        return
    st.dataframe(detail, hide_index=True, key="le_inputs")
    n_missing = int((detail["Missing"] == "Yes").sum())
    st.caption("Read from `inputs.csv`, the inputs the saved forecast was built from. History comes only from hours "
               f"that ended before {t:%H:%M}. " + (f"{n_missing} history input(s) missing: the model received the "
                                                   "training median and a missing flag set to 1."
                                                   if n_missing else "No history input is missing for this hour."))


# -- Residuals by hour (PDF p.21 §2) ---------------------------------------------------------------------


def residuals_table(res: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = res[res["model"] == model].set_index("hour").reindex(range(24))
    n = rows["n"].fillna(0).to_numpy(dtype=int)
    return pd.DataFrame({
        "Hour of day": [f"{h:02d}:00" for h in range(24)],
        "Mean signed residual": rows["mean_residual"].to_numpy(dtype=float),
        "Hours (n)": n,
        "Status": [UNAVAILABLE if k == 0 else "" for k in n],
    })


def _panel_residuals(art: Artifacts, default_model: str | None) -> None:
    st.caption(f"{period_label(art.config, 'test')} · default model chosen on validation")
    if default_model is None:
        st.info("No default model yet: the frozen `config.json` written by the pipeline has no `default_model`.")
        return
    if not require(art, ("metrics_residuals_by_hour",)):
        return
    res = art.tables["metrics_residuals_by_hour"]
    if not (res["model"] == default_model).any():
        st.warning(f"`metrics_residuals_by_hour.csv` has no rows for the default model ({MODEL_LABELS[default_model]}).")
        return
    table = residuals_table(res, default_model)
    fig = go.Figure(go.Bar(x=table["Hour of day"], y=table["Mean signed residual"], customdata=table["Hours (n)"],
                           hovertemplate="%{x}: %{y:+.2f} rentals (n = %{customdata})<extra></extra>"))
    fig.add_hline(y=0, line_color="gray")
    fig.update_layout(title=f"Mean signed residual (actual − forecast) by hour · {MODEL_LABELS[default_model]} · "
                            "test period",
                      xaxis_title="Hour of day of the target", yaxis_title="Mean residual (rentals/hour)", height=400)
    st.plotly_chart(fig, use_container_width=True, key="residuals_chart")
    st.dataframe(table, hide_index=True, key="residuals_table",
                 column_config={"Mean signed residual": NUM2, "Hours (n)": NUM0})
    st.caption("Above zero: the model under-predicted on average at that hour; below zero: it over-predicted. This is "
               "a signed mean, not MAE, so large errors of opposite sign can cancel.")


def page_inspect(art: Artifacts) -> None:
    st.caption(f"{period_label(art.config, 'validation')} · {period_label(art.config, 'test')}")
    default_model = art.config.get("default_model") if art.config_is_frozen else None
    tabs = st.tabs(list(INSPECT_TABS))
    with tabs[0]:
        _panel_coverage(art)
    with tabs[1]:
        _panel_regularisation(art)
    with tabs[2]:
        _panel_history(art)
    with tabs[3]:
        _panel_largest_errors(art, default_model)
    with tabs[4]:
        _panel_residuals(art, default_model)


RENDERERS = {
    "Data overview": page_data_overview,
    "Forecast one hour": page_forecast,
    "Compare models": page_compare,
    "Inspect model behaviour": page_inspect,
}


def sidebar_status(art: Artifacts) -> None:
    with st.sidebar.expander("Saved artifacts", expanded=False):
        st.caption(f"Folder: `{art.directory.relative_to(ROOT) if art.directory.is_relative_to(ROOT) else art.directory}`")
        st.caption("Config: " + ("frozen (written by the pipeline)" if art.config_is_frozen else "input `config.json`"))
        for name, fname in TABLE_FILES.items():
            st.caption(("✅ " if art.has(name) else "❌ ") + fname)
        st.caption(("✅ " if art.models_available else "❌ ") + "models/")
        default = art.config.get("default_model")
        if default:
            st.caption(f"Default model: **{MODEL_LABELS.get(default, default)}**")


def main() -> None:
    st.set_page_config(page_title="Bike-Rental Forecast Dashboard", layout="wide")
    art = get_artifacts()

    st.sidebar.title("Bike-rental forecasts")
    page = st.sidebar.radio("Screen", PAGES)
    sidebar_status(art)

    if art.is_dummy:
        st.error(
            "**DUMMY DATA.** These are placeholder artifacts from `scripts/make_dummy_artifacts.py`, "
            "not model results. Do not quote any number from this view."
        )
    for problem in art.problems:
        st.error(problem)

    st.title(page)
    RENDERERS[page](art)


if __name__ == "__main__":
    main()
