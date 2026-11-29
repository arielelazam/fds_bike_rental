"""Compare a fresh pipeline run with the committed artifacts/ (reproducibility on another machine, PDF p.25).

    python scripts/compare_runs.py run_check      # run_check = the output_dir of the fresh run

Reads both folders and prints the largest difference per model; writes nothing. The steps are in docs/remaining_tasks.md.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS = ("baseline", "ridge", "lasso", "poisson", "bayesian")
ENDPOINTS = ["lower80", "upper80", "lower95", "upper95"]


def read(folder: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(folder / name, float_precision="round_trip")


def compare_predictions(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Per model: rows, largest |raw_mean| difference, and Poisson/Bayesian rows with a changed interval endpoint."""
    keys = ["timestamp", "period", "model", "actual"]
    if not new[keys].equals(old[keys]):
        raise SystemExit("the two predictions.csv do not hold the same hours, models and recorded counts")
    rows = []
    for model in MODELS:
        a, b = new[new["model"] == model], old[old["model"] == model]
        ends = np.abs(a[ENDPOINTS].to_numpy() - b[ENDPOINTS].to_numpy())
        rows.append({"model": model, "rows": len(a), "max_raw_mean_diff": float((a["raw_mean"] - b["raw_mean"]).abs().max()),
                     "rows_with_endpoint_diff_over_1e-6": int((np.nan_to_num(ends) > 1e-6).any(axis=1).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    new, old = Path(sys.argv[1]), ROOT / "artifacts"
    print(f"Python {platform.python_version()} on {platform.platform()}, numpy {np.__version__}, {platform.processor()}")
    print(compare_predictions(read(new, "predictions.csv"), read(old, "predictions.csv")).to_string(index=False))
    a, b = (json.loads((f / "config.json").read_text(encoding="utf-8")) for f in (new, old))
    print("default model equal:", a["default_model"] == b["default_model"])
    settings = {m: {k: v for k, v in a["selected"][m].items() if k != "sigma2"} for m in MODELS}
    print("selected penalties equal:", settings == {m: {k: v for k, v in b["selected"][m].items() if k != "sigma2"} for m in MODELS})
    ma, mb = (read(f, "metrics.csv").set_index("model") for f in (new, old))
    print("largest test MAE / RMSE difference:", float((ma[["mae", "rmse"]] - mb[["mae", "rmse"]]).abs().to_numpy().max()))


if __name__ == "__main__":
    main()
