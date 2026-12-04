"""Offline pipeline: split -> fit -> validate -> freeze -> replay val/test -> save (spec §2, §8).

Owner: Member C

Usage:
    python train_evaluate.py --config config.json

Writes to config["output_dir"] (default: artifacts/):
    predictions.csv, metrics.csv, validation_results.csv, data_audit.csv,
    config.json (frozen: input config + fitted choices + default model),
    models/ (frozen models, preprocessor, baseline table, Bayesian m and S,
             Lasso coefficient path, histogram bins/proportions)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- selection (task 4.3)
#
# PDF p.13 §3: keep each regression family's lowest-validation-MAE configuration, compare those four with
# the seasonal baseline, and make the lowest the default. Documented tie rule (config.json → tie_break_rule):
#   1. lower validation MAE (exact comparison; no rounding),
#   2. within a family: the smaller penalty (bayesian: smaller prior precision alpha, then smaller sigma2),
#   3. across families: the fixed order below (so a simpler method wins a tie, PDF p.8 §3).
# These functions see ONLY validation scores. Test scoring must call `require_frozen` first.

MODEL_ORDER = ("baseline", "ridge", "lasso", "poisson", "bayesian")
SELECTION_COLUMNS = ("experiment", "model", "params", "val_mae", "n_hours")
# validation_results.csv (PROJECT_PLAN.md §2): n_nonzero_coef only on lasso_path rows, input_set only on history rows
VALIDATION_COLUMNS = (*SELECTION_COLUMNS, "selected", "n_nonzero_coef", "input_set")


class SelectionError(ValueError):
    """Validation results that cannot support a fair, deterministic choice."""


def _penalty_key(model: str, params: dict) -> tuple:
    if model == "baseline":
        return ()
    if model == "bayesian":
        return (float(params["alpha"]), float(params["sigma2"]))
    return (float(params["alpha"]),)


def select_configurations(validation_results: pd.DataFrame) -> pd.DataFrame:
    """Return validation_results with a boolean `selected` column: exactly one True per model family,
    among rows with experiment == "model_selection". Rows of other experiments (lasso_path, history)
    are returned unchanged with selected=False — a diagnostic fit can never become the chosen model."""
    missing_cols = [c for c in SELECTION_COLUMNS if c not in validation_results.columns]
    if missing_cols:
        raise SelectionError(f"validation_results is missing columns: {missing_cols}")

    out = validation_results.copy()
    out["selected"] = False
    cand = out[out["experiment"] == "model_selection"]

    absent = [m for m in MODEL_ORDER if m not in set(cand["model"])]
    if absent:
        raise SelectionError(f"no model_selection candidates for: {absent}")
    unknown = sorted(set(cand["model"]) - set(MODEL_ORDER))
    if unknown:
        raise SelectionError(f"unknown model ids: {unknown}")
    bad = cand[cand["val_mae"].isna() | ~cand["val_mae"].map(lambda v: math.isfinite(float(v)))]
    if not bad.empty:
        raise SelectionError(f"non-finite validation MAE for: {sorted(set(bad['model']))}")
    hours = sorted(set(cand["n_hours"]))
    if len(hours) != 1:  # PDF p.13 §2: every candidate is scored on the same validation hours
        raise SelectionError(f"candidates were scored on different numbers of validation hours: {hours}")

    for model in MODEL_ORDER:
        rows = cand[cand["model"] == model]
        best = min(rows.index, key=lambda i: (float(rows.at[i, "val_mae"]),
                                              _penalty_key(model, json.loads(rows.at[i, "params"] or "{}"))))
        out.at[best, "selected"] = True
    return out


def select_default_model(validation_results: pd.DataFrame) -> str:
    """Default = lowest validation MAE among the five selected configurations; ties -> MODEL_ORDER."""
    sel = validation_results[(validation_results["experiment"] == "model_selection") & validation_results["selected"]]
    if sorted(sel["model"]) != sorted(MODEL_ORDER):
        raise SelectionError("expected exactly one selected configuration per model; run select_configurations first")
    mae = sel.set_index("model")["val_mae"].astype(float)
    return min(MODEL_ORDER, key=lambda m: (mae[m], MODEL_ORDER.index(m)))


def freeze_selection(config: dict, validation_results: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Make all validation-based choices at once and return (frozen config, marked validation_results).
    The frozen config is what gets written to artifacts/config.json BEFORE any test score is computed."""
    marked = select_configurations(validation_results)
    sel = marked[(marked["experiment"] == "model_selection") & marked["selected"]].set_index("model")
    frozen = {
        **config,
        "selected": {m: json.loads(sel.at[m, "params"] or "{}") for m in MODEL_ORDER},
        "selected_validation_mae": {m: float(sel.at[m, "val_mae"]) for m in MODEL_ORDER},
        "default_model": select_default_model(marked),
    }
    return frozen, marked


def require_frozen(frozen: dict) -> None:
    """Guard for every test-period computation: the choices must already be fixed."""
    if not isinstance(frozen.get("selected"), dict) or set(frozen["selected"]) != set(MODEL_ORDER):
        raise SelectionError("test replay requested before the per-model settings were frozen")
    if frozen.get("default_model") not in MODEL_ORDER:
        raise SelectionError("test replay requested before the default model was frozen")


# --------------------------------------------------------------------------- pipeline (task 4.1 / 4.2)
#
# The pipeline reaches the other modules only through a Toolkit, so it can run end to end on simple
# stand-ins in checks/test_pipeline.py before data.py / features.py / models.py / metrics.py are done.
# `default_toolkit()` wires the real modules.
#
# Order of stages (and the rule each one protects):
#   1. load + audit                       -> data_audit.csv
#   2. raw features for every observed hour (exact-timestamp history, built by features.py);
#      count distribution, bins fitted on training counts -> count_distribution.csv
#   3. Preprocessor.fit on TRAINING rows only; transform every row
#   4. every candidate: fit on TRAINING rows, score MAE on VALIDATION rows -> validation_results.csv
#   5. freeze_selection -> artifacts/config.json written to disk BEFORE anything touches test rows;
#      save Preprocessor + selected models to models/, reload them, verify they reproduce memory;
#      the inputs of every validation/test hour, read through the reloaded Preprocessor -> inputs.csv
#   6. require_frozen, then replay validation + test with the RELOADED models (outcome attached
#      after predicting)                  -> predictions.csv, metrics.csv,
#                                            metrics_coverage.csv, metrics_residuals_by_hour.csv
# The Lasso penalty and Ridge input-set experiments (4.4, 4.5) run in stage 4, before the freeze, and add their
# rows to validation_results.csv (Lasso coefficients -> lasso_path.csv). Stage 5 also writes readable copies of
# every fitted model to models/ (4.6).

PREDICTION_COLUMNS = (
    "timestamp", "period", "model", "raw_mean", "point", "actual", "signed_error", "abs_error",
    "lower80", "upper80", "lower95", "upper95", "var_noise", "var_coef", "var_total",
)
FORECAST_FIELDS = ("lower80", "upper80", "lower95", "upper95", "var_noise", "var_coef", "var_total")
TRAINING_TIME_DEFINITION = (
    "wall-clock seconds (perf_counter) to fit the selected configuration on training hours, "
    "plus Preprocessor fit time for the four regression models (Ridge, Lasso, Poisson, Bayesian); "
    "the seasonal baseline does not use the Preprocessor, so its time is fit only. "
    "Excludes data loading, feature construction, the other candidates of the validation search and prediction."
)


@dataclass
class Toolkit:
    load_hourly: Callable
    audit: Callable
    assign_period: Callable
    build_raw_features: Callable
    make_preprocessor: Callable          # make_preprocessor(use_history: bool) -> Preprocessor
    load_preprocessor: Callable          # load_preprocessor(path) -> fitted Preprocessor
    model_classes: dict                  # model id -> class; constructed as cls(**params)
    mae: Callable
    rmse: Callable
    poisson_nll: Callable
    interval_coverage: Callable          # (y, lower, upper) -> share with lower <= y <= upper
    mean_width: Callable                 # (lower, upper) -> mean(upper - lower)
    residuals_by_hour: Callable          # (y, y_hat, hours) -> hour, mean_signed_residual, n
    histogram_bins: Callable             # (train_counts, n_bins, upper_quantile) -> edges (+inf last)
    bin_proportions: Callable            # (counts, edges) -> (bin counts, proportions)
    total_variation: Callable            # (p, q) -> TV


def default_toolkit() -> Toolkit:
    import data
    import features
    import metrics
    import models

    return Toolkit(
        load_hourly=data.load_hourly, audit=data.audit, assign_period=data.assign_period,
        build_raw_features=features.build_raw_features,
        make_preprocessor=lambda use_history=True: features.Preprocessor(use_history=use_history),
        load_preprocessor=features.Preprocessor.load,
        model_classes={"baseline": models.SeasonalBaseline, "ridge": models.RidgeModel,
                       "lasso": models.LassoModel, "poisson": models.PoissonModel,
                       "bayesian": models.BayesianLinearRegression},
        mae=metrics.mae, rmse=metrics.rmse, poisson_nll=metrics.poisson_nll,
        interval_coverage=metrics.interval_coverage, mean_width=metrics.mean_width,
        residuals_by_hour=metrics.residuals_by_hour,
        histogram_bins=metrics.histogram_bins, bin_proportions=metrics.bin_proportions,
        total_variation=metrics.total_variation,
    )


# ---- count distribution for screen 1 (task 5.2; PDF p.20) ----

COUNT_DISTRIBUTION_COLUMNS = ("bin", "label", "lower", "upper", "train_count", "train_proportion",
                              "validation_count", "validation_proportion", "n_train", "n_validation", "tv")


def count_distribution_table(train_counts, validation_counts, config: dict, tk: Toolkit) -> pd.DataFrame:
    """Bins fitted on TRAINING counts only (decision 5), frozen, then applied to validation.
    One row per bin; n_train, n_validation and tv repeat on every row so the file stands alone."""
    h = config["count_histogram"]
    edges = tk.histogram_bins(train_counts, h["n_bins"], h["upper_quantile"])
    k_tr, p = tk.bin_proportions(train_counts, edges)
    k_va, q = tk.bin_proportions(validation_counts, edges)
    lower, upper = edges[:-1], edges[1:]
    labels = [f"[{a:g}, {b:g})" if np.isfinite(b) else f"[{a:g}, inf) overflow" for a, b in zip(lower, upper)]
    return pd.DataFrame({
        "bin": np.arange(len(lower)), "label": labels, "lower": lower, "upper": upper,
        "train_count": k_tr, "train_proportion": p, "validation_count": k_va, "validation_proportion": q,
        "n_train": len(train_counts), "n_validation": len(validation_counts),
        "tv": float(tk.total_variation(p, q)),
    })[list(COUNT_DISTRIBUTION_COLUMNS)]


# ---- companion summaries for screen 4 (task 4.7; PDF p.17 §2–3, p.21 §2) ----

INTERVAL_MODELS = ("poisson", "bayesian")
COVERAGE_LEVELS = ((0.8, "lower80", "upper80"), (0.95, "lower95", "upper95"))


def coverage_table(test_frames: dict, cal_test: pd.DataFrame, tk: Toolkit) -> pd.DataFrame:
    """metrics_coverage.csv: coverage (inclusive bounds) and mean width of the SAVED endpoints, overall,
    by hour of day and by workingday. A group with no test hours gets n=0 and empty values."""
    hour = cal_test["hour"].to_numpy()
    workingday = cal_test["workingday"].to_numpy()
    groups = [("all", "all", np.ones(len(cal_test), bool))]
    groups += [("hour", str(h), hour == h) for h in range(24)]
    groups += [("workingday", str(w), workingday == w) for w in (0, 1)]
    rows = []
    for model in INTERVAL_MODELS:
        f = test_frames[model]
        for level, lo, hi in COVERAGE_LEVELS:
            for group_type, group, mask in groups:
                n = int(mask.sum())
                rows.append({
                    "model": model, "level": level, "group_type": group_type, "group": group, "n": n,
                    "coverage": float(tk.interval_coverage(f["actual"][mask], f[lo][mask], f[hi][mask])) if n else np.nan,
                    "nominal": level,
                    "mean_width": float(tk.mean_width(f[lo][mask], f[hi][mask])) if n else np.nan,
                })
    return pd.DataFrame(rows)


def residuals_table(frame: pd.DataFrame, cal_test: pd.DataFrame, model: str, tk: Toolkit) -> pd.DataFrame:
    """metrics_residuals_by_hour.csv: mean signed residual (actual - point) of the DEFAULT model on test,
    for all 24 hours; an hour without test observations gets n=0 and an empty mean."""
    r = tk.residuals_by_hour(frame["actual"].to_numpy(), frame["point"].to_numpy(), cal_test["hour"].to_numpy())
    r = pd.DataFrame(r).set_index("hour").reindex(range(24))
    return pd.DataFrame({"model": model, "hour": range(24),
                         "mean_residual": r["mean_signed_residual"].to_numpy(dtype=float),
                         "n": r["n"].fillna(0).astype(int).to_numpy()})


def candidate_grid(config: dict, sigma2_base: float) -> dict[str, list[dict]]:
    """All configurations tried on validation (config.json → hyperparameter_grids, decision 1).

    Bayesian: sigma2 is the training-only estimate `sigma2_base` for every candidate; only alpha is
    searched. MAE depends on alpha and sigma2 only through alpha*sigma2, so it cannot choose sigma2."""
    grids = config["hyperparameter_grids"]
    return {
        "baseline": [{}],
        "ridge": [{"alpha": a} for a in grids["ridge"]["alpha"]],
        "lasso": [{"alpha": a} for a in grids["lasso"]["alpha"]],
        "poisson": [{"alpha": a} for a in grids["poisson"]["alpha"]],
        "bayesian": [{"alpha": a, "sigma2": sigma2_base} for a in grids["bayesian"]["alpha"]],
    }


def estimate_sigma2_base(config: dict, tk: Toolkit, X_train, y_train, cal_train) -> float:
    """Decision 1: variance (ddof=0) of TRAINING residuals of a Ridge with the FIXED alpha from config
    (not the validation-selected one), so the estimate uses training data only. It is the Bayesian
    model's noise variance sigma2."""
    ridge = tk.model_classes["ridge"](alpha=config["hyperparameter_grids"]["bayesian"]["sigma2"]["ridge_alpha"])
    ridge.fit(X_train, y_train, calendar=cal_train)
    resid = y_train - ridge.predict(X_train, calendar=cal_train).raw_mean
    return float(np.var(resid))


INPUTS_FILE = "inputs.csv"
MISSING_SUFFIX, SOURCE_SUFFIX, USED_SUFFIX = "__missing", "__source", "__used"


def inputs_table(raw: pd.DataFrame, prep, period: pd.Series, keep: np.ndarray) -> pd.DataFrame:
    """inputs.csv: what each validation/test forecast was built from, for the row detail of the
    largest errors (PDF p.21) and for chapter 4. One row per hour, no outcome column.

    Calendar inputs first, then for every history input (a column with a `__missing` companion):
    the looked-up value (empty when missing), `__source` when features.py provides it, `__missing`,
    and `__used`, the value the model received before scaling (the training median when missing),
    taken from `prep.impute(raw) -> (filled, flags)` of the frozen Preprocessor."""
    rows = raw.loc[keep]
    history = [c[: -len(MISSING_SUFFIX)] for c in rows.columns if c.endswith(MISSING_SUFFIX)]
    calendar = [c for c in rows.columns if "__" not in c and c not in history]
    used, _flags = prep.impute(rows)
    out = pd.DataFrame({"timestamp": rows.index, "period": np.asarray(period)[keep]})
    for c in calendar:
        out[c] = rows[c].to_numpy()
    for name in history:
        out[name] = rows[name].to_numpy(dtype=float)
        if name + SOURCE_SUFFIX in rows:
            out[name + SOURCE_SUFFIX] = rows[name + SOURCE_SUFFIX].to_numpy()
        out[name + MISSING_SUFFIX] = rows[name + MISSING_SUFFIX].to_numpy(dtype=bool)
        out[name + USED_SUFFIX] = used[name].to_numpy(dtype=float)
    return out


def _forecast_frame(fc, timestamps, period: str, model: str, actual: np.ndarray) -> pd.DataFrame:
    """Rows in the predictions.csv schema. `actual` is attached only here, after predicting."""
    out = pd.DataFrame({"timestamp": timestamps, "period": period, "model": model,
                        "raw_mean": np.asarray(fc.raw_mean, float), "point": np.asarray(fc.point, float)})
    out["actual"] = actual
    out["signed_error"] = out["actual"] - out["point"]
    out["abs_error"] = out["signed_error"].abs()
    for f in FORECAST_FIELDS:
        v = getattr(fc, f)
        out[f] = np.nan if v is None else np.asarray(v, float)
    return out[list(PREDICTION_COLUMNS)]


# ---- diagnostic experiments on validation (tasks 4.4, 4.5; PDF pp.18-19) ----
#
# Both run BEFORE the freeze and read only training and validation rows, so no test outcome can reach
# them. Their rows go into validation_results.csv next to the model_selection rows; they can never
# become the chosen model (select_configurations only looks at experiment == "model_selection").

LASSO_PATH_FILE = "lasso_path.csv"
LASSO_PATH_COLUMNS = ("alpha", "term", "feature", "coefficient", "nonzero")


def lasso_experiment(selection_rows: list[dict], fitted: dict, feature_names, tol: float):
    """PDF p.18: for every tested Lasso penalty, its validation MAE and hours (from the model-selection
    fit, not refitted), the number of non-zero predictor coefficients (|w| > tol, intercept excluded)
    and every fitted coefficient. Returns (validation rows, lasso_path frame)."""
    rows, path = [], []
    for r in selection_rows:
        if r["model"] != "lasso":
            continue
        est = fitted[("lasso", r["params"])]
        coef = np.asarray(est.coef_, dtype=float)
        if len(coef) != len(feature_names):
            raise ValueError(f"lasso has {len(coef)} coefficients for {len(feature_names)} feature names")
        alpha = float(json.loads(r["params"])["alpha"])
        nonzero = np.abs(coef) > tol
        rows.append({**r, "experiment": "lasso_path", "n_nonzero_coef": int(nonzero.sum())})
        path.append(pd.DataFrame({"alpha": alpha, "term": "intercept", "feature": ["(intercept)"],
                                  "coefficient": [float(est.intercept_)], "nonzero": [pd.NA]}))
        path.append(pd.DataFrame({"alpha": alpha, "term": "coefficient", "feature": list(feature_names),
                                  "coefficient": coef, "nonzero": nonzero}))
    frame = pd.concat(path, ignore_index=True).sort_values(["alpha"], kind="stable").reset_index(drop=True)
    return rows, frame[list(LASSO_PATH_COLUMNS)]


def history_experiment(config: dict, tk: "Toolkit", raw, y, calendar, is_train, is_val,
                       selection_rows: list[dict]) -> list[dict]:
    """PDF p.19: Ridge with calendar inputs only vs the full input set, each tuned separately over the
    Ridge grid on the same validation hours with the same clipping. The calendar-only variant gets its
    own training-only Preprocessor; the full variant is the model-selection Ridge (same fits, reused)."""
    prep = tk.make_preprocessor(False).fit(raw.loc[is_train])
    Xc, _ = prep.transform(raw)
    n_val = int(is_val.sum())
    rows = []
    for alpha in config["hyperparameter_grids"]["ridge"]["alpha"]:
        params = json.dumps({"alpha": alpha}, sort_keys=True)
        est = tk.model_classes["ridge"](alpha=alpha).fit(Xc[is_train], y[is_train], calendar=calendar.loc[is_train])
        point = est.predict(Xc[is_val], calendar=calendar.loc[is_val]).point
        rows.append({"experiment": "history", "model": "ridge", "params": params,
                     "val_mae": float(tk.mae(y[is_val], point)), "n_hours": n_val, "input_set": "calendar_only"})
    rows += [{**r, "experiment": "history", "input_set": "full"} for r in selection_rows if r["model"] == "ridge"]
    return rows


def mark_experiments(marked: pd.DataFrame, frozen: dict) -> pd.DataFrame:
    """`selected` for the diagnostic rows: the Lasso penalty chosen in model selection, and the best
    penalty of each history input set (lower MAE, then smaller alpha: the same tie rule)."""
    out = marked.copy()
    lasso = (out["experiment"] == "lasso_path") & (
        out["params"] == json.dumps(frozen["selected"]["lasso"], sort_keys=True))
    out.loc[lasso, "selected"] = True
    for input_set in ("calendar_only", "full"):
        rows = out[(out["experiment"] == "history") & (out["input_set"] == input_set)]
        best = min(rows.index, key=lambda i: (float(rows.at[i, "val_mae"]), _penalty_key("ridge", json.loads(rows.at[i, "params"]))))
        out.at[best, "selected"] = True
    return out


def history_summary(marked: pd.DataFrame) -> dict:
    """The two-row comparison of PDF p.19, with calendar-only MAE minus full-input MAE (positive = the
    full inputs had lower validation error). Saved in the frozen config so the app only displays it."""
    sel = marked[(marked["experiment"] == "history") & marked["selected"]].set_index("input_set")
    rows = {s: {"params": json.loads(sel.at[s, "params"]), "val_mae": float(sel.at[s, "val_mae"]),
                "n_hours": int(sel.at[s, "n_hours"])} for s in ("calendar_only", "full")}
    return {**rows, "mae_calendar_only_minus_full": rows["calendar_only"]["val_mae"] - rows["full"]["val_mae"]}


class PipelineBlocked(RuntimeError):
    """A module the pipeline needs is still a stub."""


def require_models(tk: Toolkit) -> None:
    """Stop before any work if a model class has no fit/predict yet. Without this, an empty stub class
    fails deep inside the search with a TypeError instead of a NotImplementedError."""
    stubs = [f"{cls.__module__}.{cls.__name__}" for cls in tk.model_classes.values()
             if not (callable(getattr(cls, "fit", None)) and callable(getattr(cls, "predict", None)))]
    if stubs:
        raise PipelineBlocked(f"{', '.join(stubs)} {'has' if len(stubs) == 1 else 'have'} no fit/predict yet")


def run_pipeline(config: dict, out_dir: Path, tk: Toolkit | None = None) -> dict:
    """Run every stage and write the result files into out_dir. Returns the frozen config."""
    tk = tk or default_toolkit()
    require_models(tk)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. load + audit
    hourly = tk.load_hourly(config["data_path"])
    tk.audit(hourly, config["periods"]).to_csv(out_dir / "data_audit.csv", index=False)

    # 2. raw features for every observed (target) hour
    targets = pd.DatetimeIndex(hourly.index)
    raw = tk.build_raw_features(hourly, targets)
    period = pd.Series(np.asarray(tk.assign_period(targets, config["periods"])), index=targets)
    y = hourly.loc[targets, config["target"]].to_numpy(dtype=float)
    calendar = raw[["hour", "workingday"]]
    is_train, is_val, is_test = ((period == p).to_numpy() for p in ("train", "validation", "test"))

    # 2b. count distribution (screen 1): training-fitted bins applied to validation; no test rows
    count_distribution_table(y[is_train], y[is_val], config, tk).to_csv(out_dir / "count_distribution.csv", index=False)

    # 3. preprocessing fitted on training rows only
    t0 = perf_counter()
    prep = tk.make_preprocessor(True).fit(raw.loc[is_train])
    prep_seconds = perf_counter() - t0
    X, _feature_names = prep.transform(raw)

    def split(mask):
        return X[mask], y[mask], calendar.loc[mask]

    X_tr, y_tr, c_tr = split(is_train)
    X_va, y_va, c_va = split(is_val)

    # 4. validation search: every candidate fitted on training, scored on validation
    sigma2_base = estimate_sigma2_base(config, tk, X_tr, y_tr, c_tr)
    grid = candidate_grid(config, sigma2_base)
    rows, fitted, fit_seconds = [], {}, {}
    for model, candidates in grid.items():
        for params in candidates:
            key = (model, json.dumps(params, sort_keys=True))
            t0 = perf_counter()
            est = tk.model_classes[model](**params).fit(X_tr, y_tr, calendar=c_tr)
            fit_seconds[key] = perf_counter() - t0
            fitted[key] = est
            point = est.predict(X_va, calendar=c_va).point
            rows.append({"experiment": "model_selection", "model": model, "params": key[1],
                         "val_mae": float(tk.mae(y_va, point)), "n_hours": int(is_val.sum())})

    # 4b. diagnostic experiments (PDF pp.18-19), training + validation only
    lasso_rows, lasso_path = lasso_experiment(rows, fitted, _feature_names, float(config["lasso_zero_tolerance"]))
    history_rows = history_experiment(config, tk, raw, y, calendar, is_train, is_val, rows)
    validation_results = pd.DataFrame(rows + lasso_rows + history_rows).reindex(columns=[c for c in VALIDATION_COLUMNS if c != "selected"])

    # 5. freeze BEFORE any test row is used
    frozen, marked = freeze_selection(config, validation_results)
    marked = mark_experiments(marked, frozen)[list(VALIDATION_COLUMNS)]
    frozen["history_experiment"] = history_summary(marked)
    frozen["lasso_experiment"] = {"zero_tolerance": float(config["lasso_zero_tolerance"]),
                                  "coefficients_file": LASSO_PATH_FILE, "intercept_excluded_from_count": True}
    lasso_path.to_csv(out_dir / LASSO_PATH_FILE, index=False)
    frozen["training_time_definition"] = TRAINING_TIME_DEFINITION
    frozen["model_files"] = model_references()        # PDF p.13: "selected settings, model references and default"
    frozen["bayesian_sigma2_estimate"] = {
        "value": sigma2_base, "method": config["hyperparameter_grids"]["bayesian"]["sigma2"]["method"],
        "ridge_alpha": config["hyperparameter_grids"]["bayesian"]["sigma2"]["ridge_alpha"],
        "fitted_on": "training hours only"}
    marked.to_csv(out_dir / "validation_results.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    # 5b. save the frozen objects, load them back, and continue ONLY with the reloaded copies,
    #     so predictions.csv comes from exactly the files the dashboard loads (PDF p.2, p.23 §2)
    chosen = {m: fitted[_key(m, frozen)] for m in MODEL_ORDER}
    save_frozen_models(out_dir / MODELS_DIR, prep, chosen, frozen, _feature_names)
    prep_r, models_r, _ = load_frozen_models(out_dir / MODELS_DIR, tk.load_preprocessor)
    X_r, _ = prep_r.transform(raw)
    verify_reload(X, X_r, chosen, models_r, calendar, float(frozen["prediction_tolerance"]))
    inputs_table(raw, prep_r, period, is_val | is_test).to_csv(out_dir / INPUTS_FILE, index=False)

    # 6. replay validation + test with the reloaded frozen objects
    return _replay_and_score(frozen, out_dir, tk, models_r, fit_seconds, prep_seconds,
                             X_r, y, calendar, targets, is_val, is_test)


# ---- freezing to disk (task 4.6) ----
#
# Format decision: fitted objects are saved with joblib (exact float state, the standard for sklearn
# estimators; versions are recorded in the manifest because a pickle is tied to library versions),
# and a manifest.json lists every file, the selected params and the readable feature names.
# Readable companions for the report and graders (baseline lookup table, Bayesian m and S, Lasso
# coefficient path, histogram bins) are added once models.py exposes those attributes.

MODELS_DIR = "models"
PREPROCESSOR_FILE = "preprocessor.joblib"


class ReloadMismatch(RuntimeError):
    """A saved-and-reloaded object does not reproduce the in-memory result."""


def _key(model: str, frozen: dict) -> tuple[str, str]:
    return model, json.dumps(frozen["selected"][model], sort_keys=True)


def save_frozen_models(models_dir: Path, prep, chosen: dict, frozen: dict, feature_names) -> dict:
    import sys

    import joblib
    import sklearn

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    prep.save(models_dir / PREPROCESSOR_FILE)
    entries = {}
    for model in MODEL_ORDER:
        fname = f"{model}.joblib"
        joblib.dump(chosen[model], models_dir / fname)
        entries[model] = {"file": fname, "class": type(chosen[model]).__name__, "params": frozen["selected"][model]}
    manifest = {
        "preprocessor": PREPROCESSOR_FILE,
        "models": entries,
        "default_model": frozen["default_model"],
        "feature_names": list(feature_names),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
    }
    (models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_readable_companions(models_dir, prep, chosen, feature_names, frozen)
    return manifest


# Readable companions of the joblib files (PDF p.22: "baseline lookup, medians, encoding/scaling and
# Bayesian posterior"; p.9: "selected coefficients/intercepts"). They are written FROM the fitted objects
# and checked to reproduce predictions.csv, so a reader can verify every forecast without unpickling.
# Attributes they read (the contract): Preprocessor categories_/medians_/means_/stds_; SeasonalBaseline
# table_/overall_mean_; Ridge/Lasso/Poisson coef_/intercept_; BayesianLinearRegression m_/S_/alpha/sigma2.
READABLE_FILES = {
    "preprocessing": "preprocessing.json",
    "baseline_table": "baseline_table.csv",
    "coefficients": "coefficients.csv",
    "bayesian_posterior_mean": "bayesian_posterior_mean.csv",
    "bayesian_posterior_cov": "bayesian_posterior_cov.csv",
}
LINEAR_MODELS = ("ridge", "lasso", "poisson")


def _plain(mapping: dict) -> dict:
    return {str(k): (float(v) if np.isscalar(v) else [int(x) for x in v]) for k, v in mapping.items()}


def write_readable_companions(models_dir: Path, prep, chosen: dict, feature_names, frozen: dict) -> None:
    models_dir = Path(models_dir)
    names = list(feature_names)
    doc = {
        "feature_names": names,
        "categories": _plain(prep.categories_),
        "medians": _plain(prep.medians_),
        "means": _plain(prep.means_),
        "stds": _plain(prep.stds_),
        "rules": frozen.get("preprocessing", {}),
        "note": "fitted on training hours only. A history input is imputed with its median, then scaled as "
                "(value - mean) / std; one-hot and 0/1 columns are not scaled. Column order = feature_names.",
    }
    (models_dir / READABLE_FILES["preprocessing"]).write_text(json.dumps(doc, indent=2), encoding="utf-8")

    base = chosen["baseline"]
    table = base.table_.assign(group="pair")[["group", "hour", "workingday", "mean", "n"]].astype(
        {"hour": "Int64", "workingday": "Int64"})
    fallback = pd.DataFrame({"group": ["overall (fallback)"], "hour": pd.array([pd.NA], dtype="Int64"),
                             "workingday": pd.array([pd.NA], dtype="Int64"),
                             "mean": [base.overall_mean_], "n": [int(table["n"].sum())]})
    pd.concat([table, fallback], ignore_index=True).to_csv(models_dir / READABLE_FILES["baseline_table"], index=False)

    rows = []
    for model in LINEAR_MODELS:
        est = chosen[model]
        rows.append(pd.DataFrame({"model": model, "term": "intercept", "feature": ["(intercept)"],
                                  "coefficient": [float(est.intercept_)]}))
        rows.append(pd.DataFrame({"model": model, "term": "coefficient", "feature": names,
                                  "coefficient": np.asarray(est.coef_, dtype=float)}))
    pd.concat(rows, ignore_index=True).to_csv(models_dir / READABLE_FILES["coefficients"], index=False)

    bayes = chosen["bayesian"]
    terms = ["(intercept)", *names]
    pd.DataFrame({"feature": terms, "posterior_mean": bayes.m_, "posterior_sd": np.sqrt(np.diag(bayes.S_))}).to_csv(
        models_dir / READABLE_FILES["bayesian_posterior_mean"], index=False)
    pd.DataFrame(bayes.S_, index=pd.Index(terms, name="feature"), columns=terms).to_csv(
        models_dir / READABLE_FILES["bayesian_posterior_cov"])


def model_references() -> dict:
    """Paths (relative to the artifacts folder) of every frozen object, for the frozen config.json (PDF p.13)."""
    return {"preprocessor": f"{MODELS_DIR}/{PREPROCESSOR_FILE}",
            "models": {m: f"{MODELS_DIR}/{m}.joblib" for m in MODEL_ORDER},
            "manifest": f"{MODELS_DIR}/manifest.json",
            "readable": {k: f"{MODELS_DIR}/{v}" for k, v in READABLE_FILES.items()}}


def load_frozen_models(models_dir: Path, load_preprocessor: Callable) -> tuple[object, dict, dict]:
    """(preprocessor, {model id: fitted model}, manifest) exactly as the dashboard will load them."""
    import joblib

    models_dir = Path(models_dir)
    manifest = json.loads((models_dir / "manifest.json").read_text(encoding="utf-8"))
    prep = load_preprocessor(models_dir / manifest["preprocessor"])
    loaded = {m: joblib.load(models_dir / e["file"]) for m, e in manifest["models"].items()}
    return prep, loaded, manifest


def verify_reload(X, X_reloaded, chosen: dict, reloaded: dict, calendar, tol: float) -> None:
    """Fail the run if the reloaded preprocessor or any reloaded model differs from memory by > tol."""
    if X.shape != X_reloaded.shape or np.max(np.abs(X - X_reloaded), initial=0.0) > tol:
        raise ReloadMismatch("reloaded Preprocessor gives a different feature matrix")
    for model in MODEL_ORDER:
        a = chosen[model].predict(X, calendar=calendar)
        b = reloaded[model].predict(X_reloaded, calendar=calendar)
        for field in ("raw_mean", "point", *FORECAST_FIELDS):
            va, vb = getattr(a, field), getattr(b, field)
            if (va is None) != (vb is None):
                raise ReloadMismatch(f"{model}.{field}: available before saving but not after (or vice versa)")
            if va is not None and np.max(np.abs(np.asarray(va, float) - np.asarray(vb, float)), initial=0.0) > tol:
                raise ReloadMismatch(f"reloaded {model} differs from the in-memory model in {field} by more than {tol}")


def _replay_and_score(frozen, out_dir, tk, models, fit_seconds, prep_seconds,
                      X, y, calendar, targets, is_val, is_test) -> dict:
    require_frozen(frozen)
    frames, metric_rows, test_frames = [], [], {}
    for model in MODEL_ORDER:
        key = _key(model, frozen)
        est = models[model]
        for name, mask in (("validation", is_val), ("test", is_test)):
            fc = est.predict(X[mask], calendar=calendar.loc[mask])   # inputs only; no outcome
            frames.append(_forecast_frame(fc, targets[mask], name, model, y[mask]))
        test = test_frames[model] = frames[-1]
        metric_rows.append({
            "model": model, "period": "test",
            "mae": float(tk.mae(test["actual"], test["point"])),
            "rmse": float(tk.rmse(test["actual"], test["point"])),
            "n_hours": len(test),
            "train_seconds": fit_seconds[key] if model == "baseline" else prep_seconds + fit_seconds[key],
            "poisson_nll": float(tk.poisson_nll(test["actual"], test["raw_mean"])) if model == "poisson" else np.nan,
        })
    predictions = pd.concat(frames, ignore_index=True)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(out_dir / "metrics.csv", index=False)

    cal_test = calendar.loc[is_test]
    coverage_table(test_frames, cal_test, tk).to_csv(out_dir / "metrics_coverage.csv", index=False)
    default = frozen["default_model"]  # PDF p.21: residual patterns of the validation-selected default
    residuals_table(test_frames[default], cal_test, default, tk).to_csv(
        out_dir / "metrics_residuals_by_hour.csv", index=False)
    return frozen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json", type=Path)
    return parser.parse_args()


def quiet_joblib_core_count() -> None:
    """On some Windows machines joblib cannot count physical cores and prints a UserWarning with a
    traceback the first time scikit-learn asks (PoissonRegressor.fit). The run is fine, but the output
    looks like a failure. joblib honours LOKY_MAX_CPU_COUNT only below the logical core count."""
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))


def main() -> None:
    quiet_joblib_core_count()
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out_dir = Path(config.get("output_dir", "artifacts"))
    try:
        frozen = run_pipeline(config, out_dir)
    except PipelineBlocked as exc:
        raise SystemExit(f"Pipeline blocked: {exc}. See PROJECT_PLAN.md tasks 3.1-3.5.") from exc
    except NotImplementedError as exc:
        tb = exc.__traceback__
        while tb.tb_next:  # the innermost frame is the unimplemented function
            tb = tb.tb_next
        where = f"{Path(tb.tb_frame.f_code.co_filename).stem}.{tb.tb_frame.f_code.co_name}"
        raise SystemExit(f"Pipeline blocked: {where} is not implemented yet. "
                         "See PROJECT_PLAN.md tasks 1.1-1.3, 2.1-2.4 and 3.1-3.6.") from exc
    print(f"Wrote results to {out_dir}/ (default model: {frozen['default_model']})")


if __name__ == "__main__":
    main()
