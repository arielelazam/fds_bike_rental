"""What penalties below each tested grid would score on validation (report section 2.5).

    python scripts/penalty_sensitivity.py        # 10 to 40 s, most of it one Lasso fit

Every selected penalty is the smallest one in its grid. This measures smaller ones, on validation only: the test period
is cut off before any input is built. It selects nothing, writes no file and changes no frozen setting: the choices in
artifacts/config.json were frozen after the one-time revision of commit d968a4d (report section 2.5) and were not
changed by this later sensitivity check.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import models  # noqa: E402
import train_evaluate as te  # noqa: E402

SMALLER = {"ridge": (1e-3, 1e-4, 1e-5), "lasso": (1e-4,), "poisson": (1e-6, 1e-7), "bayesian": (1e-5, 1e-6)}
CLASSES = {"ridge": models.RidgeModel, "lasso": models.LassoModel, "poisson": models.PoissonModel,
           "bayesian": models.BayesianLinearRegression}


def measure() -> pd.DataFrame:
    """One row per model and penalty: the selected one (refitted, as a control) and the smaller ones."""
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / config["frozen_config_path"]).read_text(encoding="utf-8"))
    tk = te.default_toolkit()
    hourly = tk.load_hourly(ROOT / config["data_path"])
    hourly = hourly.loc[: config["periods"]["validation"]["end"]]
    targets = pd.DatetimeIndex(hourly.index)
    raw = tk.build_raw_features(hourly, targets)
    period = np.asarray(tk.assign_period(targets, config["periods"]))
    is_train, is_val = period == "train", period == "validation"
    y = hourly["cnt"].to_numpy(dtype=float)
    X, _ = tk.make_preprocessor(True).fit(raw.loc[is_train]).transform(raw)
    rows = []
    for name, alphas in SMALLER.items():
        selected = frozen["selected"][name]
        for alpha in (selected["alpha"], *alphas):
            model = CLASSES[name](**{**selected, "alpha": alpha}).fit(X[is_train], y[is_train])
            mae = float(np.abs(y[is_val] - model.predict(X[is_val]).point).mean())
            rows.append({"model": name, "alpha": alpha, "val_mae": mae, "selected": alpha == selected["alpha"]})
    table = pd.DataFrame(rows)
    best = table[table["selected"]].set_index("model")["val_mae"]
    table["gain_over_selected"] = table["model"].map(best) - table["val_mae"]
    return table


def main() -> None:
    te.quiet_joblib_core_count()
    print("Validation MAE (2012-05-01 to 2012-07-31) at the selected penalty and at smaller ones:")
    print(measure().to_string(index=False, float_format=lambda x: f"{x:.7g}"))


if __name__ == "__main__":
    main()
