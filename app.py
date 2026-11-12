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

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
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
    "validation_results": "validation_results.csv",
    "data_audit": "data_audit.csv",
}
PAGE_REQUIREMENTS = {
    "Data overview": ("data_audit",),
    "Forecast one hour": ("predictions", "models"),
    "Compare models": ("predictions", "metrics"),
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
        df = pd.read_csv(path)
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


def page_compare(art: Artifacts) -> None:
    st.caption(period_label(art.config, "test"))
    if not require(art, PAGE_REQUIREMENTS["Compare models"]):
        return
    under_construction("Compare models")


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
