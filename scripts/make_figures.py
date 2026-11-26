"""Report figures from the saved results (PDF p.25: "readable figures/tables and references to measured results").

Every figure is drawn from files in artifacts/ only. Nothing is refitted or rescored: the plotted values are the
saved values, and checks/test_make_figures.py asserts that. Each figure names its model, period and source file,
and reports/figures/README.md (written by this script) maps every figure to the app panel that shows the same data.

Run after the pipeline, from the repository root:

    python scripts/make_figures.py                 # artifacts/ -> reports/figures/
    python scripts/make_figures.py --artifacts artifacts_dummy --out /tmp/figs

Owner: Ariel (C)
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    # matplotlib 3.9.2 (pinned) calls pyparsing's deprecated `oneOf` at import time. pyparsing is not pinned, and
    # 3.3.x warns about it with a PyparsingDeprecationWarning (a UserWarning). Only that warning, only during this
    # import, is silenced: it concerns matplotlib's own font-pattern parser, not anything this script computes.
    try:
        from pyparsing.warnings import PyparsingDeprecationWarning
        warnings.simplefilter("ignore", PyparsingDeprecationWarning)
    except ImportError:  # older pyparsing: no such warning
        pass
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
MODEL_LABELS = {
    "baseline": "Seasonal baseline", "ridge": "Ridge regression", "lasso": "Lasso regression",
    "poisson": "Poisson count forecast", "bayesian": "Bayesian linear regression",
}
INTERVAL_MODELS = ("poisson", "bayesian")
PNG_METADATA = {"Software": None}  # no library version in the file, so a rerun gives the same bytes


def read(art: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(art / name, float_precision="round_trip")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def period_text(config: dict, period: str) -> str:
    b = config["periods"][period]
    return f"{period} period {str(b['start'])[:10]} – {str(b['end'])[:10]}"


# ---------------------------------------------------------------- the data behind each figure (tested)


def count_distribution_data(art: Path) -> pd.DataFrame:
    return read(art, "count_distribution.csv")


def week_data(art: Path, config: dict) -> tuple[str, pd.DataFrame]:
    """The default model's saved test forecasts for the first 7 days of the test period, on an hourly calendar
    (a missing hour stays NaN, so it is drawn as a gap, never as 0)."""
    model = config["default_model"]
    start = pd.Timestamp(config["periods"]["test"]["start"]).normalize()
    calendar = pd.date_range(start, start + pd.Timedelta(days=7) - pd.Timedelta(hours=1), freq="h")
    pred = read(art, "predictions.csv")
    rows = pred[(pred["period"] == "test") & (pred["model"] == model)].set_index("timestamp")
    return model, rows.reindex(calendar)[["actual", "point"]]


def coverage_data(art: Path) -> pd.DataFrame:
    cov = read(art, "metrics_coverage.csv")
    return cov[cov["group_type"] == "hour"].assign(hour=lambda d: pd.to_numeric(d["group"])).sort_values(
        ["model", "level", "hour"])


def lasso_data(art: Path) -> pd.DataFrame:
    v = read(art, "validation_results.csv")
    rows = v[v["experiment"] == "lasso_path"].copy()
    rows["alpha"] = rows["params"].map(lambda p: float(json.loads(p)["alpha"]))
    return rows.sort_values("alpha")[["alpha", "val_mae", "n_nonzero_coef", "selected", "n_hours"]]


def residual_data(art: Path, config: dict) -> pd.DataFrame:
    res = read(art, "metrics_residuals_by_hour.csv")
    return res[res["model"] == config["default_model"]].set_index("hour").reindex(range(24))


# ---------------------------------------------------------------- drawing


def _save(fig, path: Path, rect=(0, 0, 1, 1)) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=150, metadata=PNG_METADATA)
    plt.close(fig)


def fig_count_distribution(art: Path, config: dict, out: Path) -> Path:
    cd = count_distribution_data(art)
    x = np.arange(len(cd))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - 0.2, cd["train_proportion"], 0.4, label=f"Training (n = {int(cd['n_train'].iloc[0]):,} hours)")
    ax.bar(x + 0.2, cd["validation_proportion"], 0.4, label=f"Validation (n = {int(cd['n_validation'].iloc[0]):,} hours)")
    ax.set_xticks(x, cd["label"], rotation=60, ha="right", fontsize=8)
    ax.set_xlabel("Rentals per hour (bins fitted on training counts; last bin = overflow)")
    ax.set_ylabel("Proportion of observed hours")
    ax.set_title(f"Count distribution, training vs validation · TV = {cd['tv'].iloc[0]:.4f}\n"
                 f"{period_text(config, 'train')} · {period_text(config, 'validation')}", fontsize=11)
    ax.legend()
    path = out / "count_distribution.png"
    _save(fig, path)
    return path


def fig_week(art: Path, config: dict, out: Path) -> Path:
    model, rows = week_data(art, config)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rows.index, rows["actual"], label="Recorded count", linewidth=1.4)
    ax.plot(rows.index, rows["point"], label="Point forecast", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Target hour")
    ax.set_ylabel("Rentals per hour")
    first, last = rows.index[0], rows.index[-1]
    ax.set_title(f"{MODEL_LABELS[model]} (default) · test, {first:%Y-%m-%d} – {last:%Y-%m-%d} · gaps = missing hours")
    fig.autofmt_xdate()
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    path = out / "actual_vs_predicted_first_test_week.png"
    _save(fig, path, rect=(0, 0.06, 1, 1))
    return path


def fig_coverage(art: Path, config: dict, out: Path) -> Path:
    cov = coverage_data(art)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, level in zip(axes, (0.8, 0.95)):
        for k, model in enumerate(INTERVAL_MODELS):
            rows = cov[(cov["model"] == model) & np.isclose(cov["level"], level)]
            ax.bar(rows["hour"] + (k - 0.5) * 0.4, rows["coverage"] * 100, 0.4, label=MODEL_LABELS[model])
        ax.axhline(level * 100, color="black", linestyle="--", linewidth=1, label="nominal level")
        ax.set_title(f"{level:.0%} intervals")
        ax.set_xlabel("Hour of day of the target")
        ax.set_xticks(range(0, 24, 2))
    axes[0].set_ylabel("Observed coverage (%)")
    axes[0].set_ylim(0, 100)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Observed interval coverage by hour · {period_text(config, 'test')} · metrics_coverage.csv")
    path = out / "coverage_by_hour.png"
    _save(fig, path, rect=(0, 0.08, 1, 1))
    return path


def fig_lasso(art: Path, config: dict, out: Path) -> Path:
    d = lasso_data(art)
    sel = d[d["selected"].astype(bool)]
    tol = config.get("lasso_experiment", {}).get("zero_tolerance", config.get("lasso_zero_tolerance"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, label, title in (
            (axes[0], "val_mae", "Validation MAE (rentals/hour)", "Validation MAE"),
            (axes[1], "n_nonzero_coef", "Non-zero coefficients",
             f"Non-zero predictor coefficients (|w| > {tol:g}; intercept excluded)")):
        ax.plot(d["alpha"], d[col], marker="o")
        ax.plot(sel["alpha"], sel[col], marker="*", markersize=16, linestyle="none", label="selected on validation")
        ax.set_xscale("log")
        ax.set_xticks(d["alpha"], [f"{a:g}" for a in d["alpha"]])
        ax.minorticks_off()
        ax.set_xlabel("Lasso penalty α (log scale; markers = tested values)")
        ax.set_ylabel(label)
        ax.set_title(title, fontsize=10)
        ax.legend()
    fig.suptitle(f"Lasso penalty experiment · fit on training, scored on {period_text(config, 'validation')}")
    path = out / "lasso_penalty.png"
    _save(fig, path)
    return path


def fig_residuals(art: Path, config: dict, out: Path) -> Path:
    rows = residual_data(art, config)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(rows.index, rows["mean_residual"])
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour of day of the target")
    ax.set_ylabel("Mean residual, actual − forecast (rentals/hour)")
    ax.set_title(f"Mean signed residual by hour · {MODEL_LABELS[config['default_model']]} (default) · "
                 f"{period_text(config, 'test')}")
    path = out / "residuals_by_hour.png"
    _save(fig, path)
    return path


FIGURES = (  # (function, source files, app panel)
    (fig_count_distribution, "count_distribution.csv", "Data overview → 3 · Count distribution"),
    (fig_week, "predictions.csv", "Compare models → 3 · Actual vs predicted (first 7 test days)"),
    (fig_coverage, "metrics_coverage.csv", "Inspect model behaviour → Interval coverage"),
    (fig_lasso, "validation_results.csv (lasso_path rows)", "Inspect model behaviour → Regularisation"),
    (fig_residuals, "metrics_residuals_by_hour.csv", "Inspect model behaviour → Residuals by hour"),
)


def make_all(art: Path, out: Path) -> list[Path]:
    config = json.loads((art / "config.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    made, lines = [], [
        "# Report figures",
        "",
        "Generated by `python scripts/make_figures.py` from the saved files in `artifacts/`. Do not edit by hand:",
        "regenerate after the artifacts change. Every value plotted is a saved value.",
        "",
        "| Figure | Source in `artifacts/` | Same data in the app |",
        "| --- | --- | --- |",
    ]
    for fn, source, panel in FIGURES:
        path = fn(art, config, out)
        made.append(path)
        lines.append(f"| [{path.name}]({path.name}) | `{source}` | {panel} |")
    (out / "README.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "figures")
    args = parser.parse_args()
    for path in make_all(args.artifacts, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
