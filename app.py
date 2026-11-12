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
}
# Page-level requirements block the whole screen. Screens built from independent sections
# (Compare models) check per section instead, so one missing file does not hide the rest.
PAGE_REQUIREMENTS = {
    "Data overview": ("data_audit",),
    "Forecast one hour": ("predictions", "models"),
    "Compare models": (),
    "Inspect model behaviour": ("predictions", "validation_results"),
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


def under_construction(page: str) -> None:
    st.info(f"Screen not implemented yet: task {PAGE_TASKS[page]} in PROJECT_PLAN.md.")


# --------------------------------------------------------------------------- screens


def page_data_overview(art: Artifacts) -> None:
    if not require(art, PAGE_REQUIREMENTS["Data overview"]):
        return
    under_construction("Data overview")


def page_forecast(art: Artifacts) -> None:
    st.caption(period_label(art.config, "test"))
    if not require(art, PAGE_REQUIREMENTS["Forecast one hour"]):
        return
    under_construction("Forecast one hour")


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


NUM2 = st.column_config.NumberColumn(format="%.2f")
NUM0 = st.column_config.NumberColumn(format="%d")


def _section_scores(art: Artifacts, default_model: str | None) -> None:
    st.subheader("1 · Model selection on validation, then the full test period")
    if default_model is None:
        st.info("Default not selected yet: the frozen `config.json` written by the pipeline has no `default_model`.")
    left, right = st.columns(2)

    with left:
        st.markdown(f"**Validation selection** · {period_label(art.config, 'validation')}")
        if require(art, ("validation_results",)):
            st.dataframe(
                validation_selection_summary(art.tables["validation_results"], default_model),
                hide_index=True, key="validation_summary",
                column_config={"Validation MAE": NUM2, "Validation hours": NUM0, "Rank": NUM0},
            )
            st.caption("Rank = validation MAE, ties broken by model order. ★ = saved default (lowest validation MAE).")

    with right:
        st.markdown(f"**Full test period scores** · {period_label(art.config, 'test')}")
        if require(art, ("metrics",)):
            scores = test_score_summary(art.tables["metrics"], default_model)
            st.dataframe(
                scores, hide_index=True, key="test_summary",
                column_config={"MAE": NUM2, "RMSE": NUM2, "Test hours": NUM0, "Training time (s)": NUM2},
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
                hide_index=True, key="validation_grid",
                column_config={"Validation MAE": NUM2, "Validation hours": NUM0},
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


def page_inspect(art: Artifacts) -> None:
    if not require(art, PAGE_REQUIREMENTS["Inspect model behaviour"]):
        return
    under_construction("Inspect model behaviour")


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
