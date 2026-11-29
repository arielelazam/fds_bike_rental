"""Reproducible secondary diagnostics from saved predictions for the report (PDF pp. 17, 25).

Reads only `artifacts/predictions.csv` (with `float_precision="round_trip"`) and
`artifacts/config.json`. Never retrains any model, never mixes validation and test periods,
and never modifies any file in the artifacts directory.

Run from the repository root:

    python scripts/report_diagnostics.py
    python scripts/report_diagnostics.py --artifacts artifacts

Owner: Doron (B)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_ORDER = ("baseline", "ridge", "lasso", "poisson", "bayesian")
PERIOD_ORDER = ("validation", "test")


def load_saved_inputs(art_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Read saved predictions (round-trip float precision) and frozen config without modifying disk."""
    pred_path = art_dir / "predictions.csv"
    cfg_path = art_dir / "config.json"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Missing predictions file: {pred_path}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing frozen config file: {cfg_path}")
    pred = pd.read_csv(pred_path, float_precision="round_trip")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    return pred, config


def pearson_dispersion(actual, mu) -> float:
    """Mean Pearson dispersion: (1/n) * sum((y - mu)^2 / mu). Well-specified Poisson gives ~1."""
    y = np.asarray(actual, dtype=float)
    m = np.asarray(mu, dtype=float)
    if y.ndim != 1 or m.ndim != 1 or len(y) != len(m) or len(y) == 0:
        raise ValueError("actual and mu must be non-empty 1-D arrays of equal length")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(m))):
        raise ValueError("actual and mu must contain only finite values")
    if np.any(m <= 0):
        raise ValueError("mu must be strictly positive for Pearson dispersion")
    return float(np.mean(((y - m) ** 2) / m))


def bayesian_variance_ratio(actual, raw_mean, sigma2_train: float) -> tuple[float, float]:
    """Return (raw_residual_variance, ratio_to_training_sigma2) using ddof=0 to match training."""
    y = np.asarray(actual, dtype=float)
    mu = np.asarray(raw_mean, dtype=float)
    if y.ndim != 1 or mu.ndim != 1 or len(y) != len(mu) or len(y) == 0:
        raise ValueError("actual and raw_mean must be non-empty 1-D arrays of equal length")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(mu))):
        raise ValueError("actual and raw_mean must contain only finite values")
    if not (np.isfinite(sigma2_train) and sigma2_train > 0):
        raise ValueError(f"sigma2_train must be finite and positive, got {sigma2_train}")
    res_var = float(np.var(y - mu, ddof=0))
    return res_var, float(res_var / sigma2_train)


def dispersion_summary(pred: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Per-period Poisson Pearson dispersion and Bayesian residual-variance ratio (periods kept separate)."""
    sigma2_train = float(config["bayesian_sigma2_estimate"]["value"])
    rows = []
    for period in PERIOD_ORDER:
        sub = pred[pred["period"] == period]
        if sub.empty:
            continue
        po = sub[sub["model"] == "poisson"]
        ba = sub[sub["model"] == "bayesian"]
        if po.empty or ba.empty:
            raise ValueError(f"Period '{period}' must contain both poisson and bayesian rows")
        disp = pearson_dispersion(po["actual"], po["raw_mean"])
        res_var, ratio = bayesian_variance_ratio(ba["actual"], ba["raw_mean"], sigma2_train)
        rows.append({
            "period": period,
            "n_hours": int(len(po)),
            "poisson_pearson_dispersion": disp,
            "bayesian_residual_var": res_var,
            "bayesian_sigma2_train": sigma2_train,
            "bayesian_var_ratio": ratio,
        })
    return pd.DataFrame(rows)


def clipping_and_bounds_summary(pred: pd.DataFrame, period: str = "test") -> pd.DataFrame:
    """Count negative raw means (clipped to 0) and negative Gaussian lower endpoints in one period."""
    sub = pred[pred["period"] == period]
    rows = []
    for model in MODEL_ORDER:
        g = sub[sub["model"] == model]
        if g.empty:
            continue
        low80 = g["lower80"].dropna()
        low95 = g["lower95"].dropna()
        rows.append({
            "period": period,
            "model": model,
            "n_hours": int(len(g)),
            "n_negative_raw_mean": int((g["raw_mean"] < 0).sum()),
            "n_negative_lower80": int((low80 < 0).sum()),
            "n_negative_lower95": int((low95 < 0).sum()),
        })
    return pd.DataFrame(rows)


def poisson_tail_summary(pred: pd.DataFrame, period: str = "test", top_n: int = 3) -> dict:
    """Summarise extreme Poisson forecasts and misses in a single period (deterministic tie order)."""
    sub = pred[(pred["period"] == period) & (pred["model"] == "poisson")].copy()
    if sub.empty:
        raise ValueError(f"No poisson rows for period '{period}'")
    top = sub.sort_values(["abs_error", "timestamp"], ascending=[False, True], kind="mergesort").head(top_n)
    return {
        "period": period,
        "n_hours": int(len(sub)),
        "max_mu": float(sub["raw_mean"].max()),
        "max_abs_error": float(sub["abs_error"].max()),
        "n_mu_gt_1000": int((sub["raw_mean"] > 1000.0).sum()),
        "n_abs_error_gt_500": int((sub["abs_error"] > 500.0).sum()),
        "top_errors": top[["timestamp", "actual", "raw_mean", "signed_error", "abs_error"]].reset_index(drop=True),
    }


def bayesian_variance_decomposition(pred: pd.DataFrame, period: str = "test") -> dict:
    """Check how much of Bayesian total predictive variance comes from noise vs. coefficients."""
    sub = pred[(pred["period"] == period) & (pred["model"] == "bayesian")]
    if sub.empty:
        raise ValueError(f"No bayesian rows for period '{period}'")
    share = (sub["var_coef"] / sub["var_total"]) * 100.0
    return {
        "period": period,
        "n_hours": int(len(sub)),
        "var_noise": float(sub["var_noise"].iloc[0]),
        "var_coef_min": float(sub["var_coef"].min()),
        "var_coef_median": float(sub["var_coef"].median()),
        "var_coef_max": float(sub["var_coef"].max()),
        "max_coef_share_pct": float(share.max()),
    }


def ridge_hourly_diagnostics(pred: pd.DataFrame, period: str) -> pd.DataFrame:
    """Per-hour mean signed residual and MAE for Ridge in one period (periods kept separate)."""
    sub = pred[(pred["period"] == period) & (pred["model"] == "ridge")].copy()
    if sub.empty:
        raise ValueError(f"No ridge rows for period '{period}'")
    sub["hour"] = pd.to_datetime(sub["timestamp"]).dt.hour
    grouped = (
        sub.groupby("hour")
        .agg(mean_residual=("signed_error", "mean"), mae=("abs_error", "mean"), n=("abs_error", "size"))
        .reindex(range(24))
        .reset_index()
    )
    grouped["n"] = grouped["n"].fillna(0).astype(int)
    return grouped


def format_report(art_dir: Path) -> str:
    """Compute all secondary report diagnostics from `art_dir` and return a readable text report."""
    pred, config = load_saved_inputs(art_dir)
    disp = dispersion_summary(pred, config)
    clip_val = clipping_and_bounds_summary(pred, period="validation")
    clip_test = clipping_and_bounds_summary(pred, period="test")
    tail_test = poisson_tail_summary(pred, period="test", top_n=3)
    bvar_test = bayesian_variance_decomposition(pred, period="test")
    ridge_val = ridge_hourly_diagnostics(pred, period="validation")
    ridge_test = ridge_hourly_diagnostics(pred, period="test")

    lines = [
        f"Secondary report diagnostics (source: {art_dir})",
        "",
        "1. Poisson Pearson dispersion and Bayesian residual-variance ratio (by period):",
        disp.to_string(index=False),
        "",
        "2. Negative raw means and negative lower interval endpoints (validation):",
        clip_val.to_string(index=False),
        "",
        "3. Negative raw means and negative lower interval endpoints (test):",
        clip_test.to_string(index=False),
        "",
        "4. Poisson forecast tail (test):",
        (
            f"n_hours={tail_test['n_hours']}  max_mu={tail_test['max_mu']:.4f}  "
            f"max_abs_error={tail_test['max_abs_error']:.4f}  "
            f"n_mu_gt_1000={tail_test['n_mu_gt_1000']}  "
            f"n_abs_error_gt_500={tail_test['n_abs_error_gt_500']}"
        ),
        tail_test["top_errors"].to_string(index=False),
        "",
        "5. Bayesian predictive variance decomposition (test):",
        (
            f"var_noise={bvar_test['var_noise']:.4f}  "
            f"var_coef min/median/max={bvar_test['var_coef_min']:.4f}/"
            f"{bvar_test['var_coef_median']:.4f}/{bvar_test['var_coef_max']:.4f}  "
            f"max_coef_share={bvar_test['max_coef_share_pct']:.2f}%"
        ),
        "",
        "6. Ridge hourly mean signed residual and MAE (validation):",
        ridge_val.to_string(index=False),
        "",
        "7. Ridge hourly mean signed residual and MAE (test):",
        ridge_test.to_string(index=False),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args(argv)
    print(format_report(args.artifacts), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
