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
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    # 1. data.load_hourly + data.audit                      -> data_audit.csv
    # 2. features.build_raw_features for every observed hour
    # 3. Preprocessor.fit on train rows only, transform all
    # 4. For each model family x grid: fit on train, score MAE on validation
    # 5. Pick best per family, then default model (lowest val MAE, documented tie-break)
    # 6. Lasso path + Ridge history experiment             -> validation_results.csv
    # 7. Freeze & save models/preprocessor                 -> models/
    # 8. Replay validation + test with frozen models       -> predictions.csv, metrics.csv
    raise NotImplementedError(f"pipeline not implemented yet (config keys: {list(config)})")


if __name__ == "__main__":
    main()
