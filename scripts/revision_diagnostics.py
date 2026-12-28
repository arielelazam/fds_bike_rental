"""Reproducible diagnostics for the report revisions (sections 2.5, 3.2, 4.2, 4.3).

    python scripts/revision_diagnostics.py

Read-only: writes no file and never modifies artifacts/. Reproduces:
1. Original Bayesian rule (alpha=0.001, sigma2=0.5*base) vs. revised rule (alpha=0.0001, sigma2=base) on test.
2. Poisson working-day 18:00 mean mismatch on validation (64 hours), and validation-only comparison of
   original count lags vs. log(1 + count) on (previous_hour_count, previous_day_count, previous_week_count).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import metrics  # noqa: E402
import models  # noqa: E402
import train_evaluate as te  # noqa: E402

LOG_LAG_COLS = ("previous_hour_count", "previous_day_count", "previous_week_count")


def run_diagnostics() -> dict:
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "artifacts" / "config.json").read_text(encoding="utf-8"))
    sigma2_base = float(frozen["bayesian_sigma2_estimate"]["value"])

    tk = te.default_toolkit()
    hourly = tk.load_hourly(ROOT / cfg["data_path"])
    targets = pd.DatetimeIndex(hourly.index)
    period = tk.assign_period(targets, cfg["periods"])
    raw = tk.build_raw_features(hourly, targets)
    is_tr, is_va, is_te = period == "train", period == "validation", period == "test"
    y = hourly["cnt"].to_numpy(dtype=float)

    prep = tk.make_preprocessor(True).fit(raw.loc[is_tr])
    X_tr, _ = prep.transform(raw.loc[is_tr])
    X_va, _ = prep.transform(raw.loc[is_va])
    X_te, _ = prep.transform(raw.loc[is_te])

    bayesian_rows = []
    for label, alpha, sigma2 in (
        ("Original rule, alpha=0.001", 0.001, 0.5 * sigma2_base),
        ("Revised rule, alpha=0.0001", 0.0001, sigma2_base),
    ):
        fc = models.BayesianLinearRegression(alpha=alpha, sigma2=sigma2).fit(X_tr, y[is_tr]).predict(X_te)
        c95 = (fc.lower95 <= y[is_te]) & (y[is_te] <= fc.upper95)
        c80 = (fc.lower80 <= y[is_te]) & (y[is_te] <= fc.upper80)
        bayesian_rows.append({
            "rule": label,
            "n": int(len(y[is_te])),
            "covered_95": int(c95.sum()),
            "coverage_95": float(c95.mean()),
            "width_95": float(metrics.mean_width(fc.lower95, fc.upper95)),
            "covered_80": int(c80.sum()),
            "coverage_80": float(c80.mean()),
            "width_80": float(metrics.mean_width(fc.lower80, fc.upper80)),
        })

    po = models.PoissonModel(alpha=1e-5).fit(X_tr, y[is_tr])
    fc_va = po.predict(X_va)
    w18 = ((raw.loc[is_va, "workingday"] == 1) & (raw.loc[is_va, "hour"] == 18)).to_numpy()
    w18_summary = {
        "n": int(w18.sum()),
        "pred_mean": float(fc_va.raw_mean[w18].mean()),
        "actual_mean": float(y[is_va][w18].mean()),
    }

    raw_log = raw.copy()
    for col in LOG_LAG_COLS:
        raw_log[col] = np.log1p(raw_log[col])
    prep_log = tk.make_preprocessor(True).fit(raw_log.loc[is_tr])
    X_tr_log, _ = prep_log.transform(raw_log.loc[is_tr])
    X_va_log, _ = prep_log.transform(raw_log.loc[is_va])
    fc_va_log = models.PoissonModel(alpha=1e-5).fit(X_tr_log, y[is_tr]).predict(X_va_log)

    poisson_rows = []
    for label, fc in (("Original counts", fc_va), ("Log of 1 + count", fc_va_log)):
        poisson_rows.append({
            "inputs": label,
            "n": int(len(y[is_va])),
            "mae": float(metrics.mae(y[is_va], fc.point)),
            "pearson": float(np.mean((y[is_va] - fc.raw_mean) ** 2 / fc.raw_mean)),
            "coverage_95": float(metrics.interval_coverage(y[is_va], fc.lower95, fc.upper95)),
            "width_95": float(metrics.mean_width(fc.lower95, fc.upper95)),
        })

    point_mae_rows = []
    for name, cls, orig_p, rev_p in (
        ("ridge", models.RidgeModel, {"alpha": 0.1}, {"alpha": 0.01}),
        ("lasso", models.LassoModel, {"alpha": 0.01}, {"alpha": 0.001}),
        ("poisson", models.PoissonModel, {"alpha": 1e-4}, {"alpha": 1e-5}),
        ("bayesian", models.BayesianLinearRegression, {"alpha": 0.001, "sigma2": 0.5 * sigma2_base},
         {"alpha": 0.0001, "sigma2": sigma2_base}),
    ):
        fc_o = cls(**orig_p).fit(X_tr, y[is_tr]).predict(X_te)
        fc_r = cls(**rev_p).fit(X_tr, y[is_tr]).predict(X_te)
        point_mae_rows.append({
            "model": name,
            "orig_test_mae": float(metrics.mae(y[is_te], fc_o.point)),
            "rev_test_mae": float(metrics.mae(y[is_te], fc_r.point)),
        })

    return {"bayesian": bayesian_rows, "point_mae": point_mae_rows, "poisson_w18": w18_summary, "poisson_log": poisson_rows}


def main() -> None:
    res = run_diagnostics()
    print("=== Bayesian test comparison (n=3,632) ===")
    for r in res["bayesian"]:
        print(f"{r['rule']:28s} | 95%: {r['covered_95']}/{r['n']} ({r['coverage_95']*100:.2f}%), "
              f"width {r['width_95']:.2f} | 80%: {r['covered_80']}/{r['n']} ({r['coverage_80']*100:.2f}%), "
              f"width {r['width_80']:.2f}")
    print("\n=== Original vs. revised test MAE across all four regularised models (n=3,632) ===")
    for r in res["point_mae"]:
        print(f"{r['model']:10s} | orig {r['orig_test_mae']:.4f} | rev {r['rev_test_mae']:.4f}")
    w = res["poisson_w18"]
    print(f"\n=== Poisson validation working-day 18:00 (n={w['n']}) ===")
    print(f"predicted mean: {w['pred_mean']:.2f} | actual mean: {w['actual_mean']:.2f}")
    print("\n=== Poisson validation comparison (n=2,208, alpha=1e-5) ===")
    for r in res["poisson_log"]:
        print(f"{r['inputs']:20s} | MAE {r['mae']:.2f} | Pearson {r['pearson']:.2f} | "
              f"95% cov {r['coverage_95']*100:.2f}% | width {r['width_95']:.2f}")


if __name__ == "__main__":
    main()
