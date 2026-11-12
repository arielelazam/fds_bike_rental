"""Write PLACEHOLDER artifacts so the dashboard screens can be built before the pipeline exists.

Owner: Ariel (C). Task 5.1 (PROJECT_PLAN.md).

    python scripts/make_dummy_artifacts.py            # -> artifacts_dummy/  (git-ignored)
    FDS_ARTIFACTS_DIR=artifacts_dummy streamlit run app.py

The numbers are NOT model output: forecasts are noisy hour-of-day averages, and the
intervals/variances only have the right *shape* (Poisson ppf bounds, unclipped Gaussian
bounds, var_total = var_noise + var_coef). The folder gets a DUMMY marker file and the
app shows a red banner whenever it reads it. Never copy these files into artifacts/.

predictions.csv follows the agreed schema (PROJECT_PLAN.md §2). metrics.csv is
PROVISIONAL: its real columns are decided in task 4.7.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

ROOT = Path(__file__).resolve().parent.parent
MODEL_IDS = ("baseline", "ridge", "lasso", "poisson", "bayesian")
PREDICTION_COLUMNS = (
    "timestamp", "period", "model", "raw_mean", "point", "actual", "signed_error", "abs_error",
    "lower80", "upper80", "lower95", "upper95", "var_noise", "var_coef", "var_total",
)


def load_hours(config: dict) -> pd.DataFrame:
    """Observed hours with cnt/hr/workingday. Real hour.csv if present, else a synthetic year."""
    csv = ROOT / config["data_path"]
    if csv.is_file():
        raw = pd.read_csv(csv)
        ts = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
        return pd.DataFrame({"timestamp": ts, "cnt": raw["cnt"], "hr": raw["hr"], "workingday": raw["workingday"]})
    rng = np.random.default_rng(0)
    ts = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")
    ts = ts[rng.random(len(ts)) > 0.01]  # drop ~1% of hours, like the real file
    hr = ts.hour.to_numpy()
    workingday = (ts.dayofweek < 5).astype(int)
    shape = 50 + 200 * np.exp(-((hr - 8) ** 2) / 4) * workingday + 250 * np.exp(-((hr - 17) ** 2) / 6)
    return pd.DataFrame({"timestamp": ts, "cnt": rng.poisson(shape), "hr": hr, "workingday": workingday})


def make_predictions(hours: pd.DataFrame, periods: dict, rng: np.random.Generator) -> pd.DataFrame:
    def in_period(name: str) -> pd.Series:
        return hours["timestamp"].between(pd.Timestamp(periods[name]["start"]), pd.Timestamp(periods[name]["end"]))

    train = hours[in_period("train")]
    table = train.groupby(["hr", "workingday"])["cnt"].mean()
    frames = []
    for period in ("validation", "test"):
        rows = hours[in_period(period)].reset_index(drop=True)
        base = table.reindex(pd.MultiIndex.from_frame(rows[["hr", "workingday"]])).to_numpy()
        base = np.where(np.isnan(base), train["cnt"].mean(), base)
        actual = rows["cnt"].to_numpy()
        n = len(rows)
        for i, model in enumerate(MODEL_IDS):
            # Mix in some of the actual count so models differ and errors look plausible.
            weight = 0.15 * i
            raw = (1 - weight) * base + weight * actual + rng.normal(0, 25 + 5 * i, n)
            if model in ("baseline", "poisson"):
                raw = np.maximum(raw, 0.5)  # baseline means and Poisson mu are positive
            point = np.maximum(raw, 0.0)
            out = pd.DataFrame({
                "timestamp": rows["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                "period": period,
                "model": model,
                "raw_mean": raw,
                "point": point,
                "actual": actual,
                "signed_error": actual - point,
                "abs_error": np.abs(actual - point),
            })
            for col in PREDICTION_COLUMNS[8:]:
                out[col] = np.nan
            if model == "poisson":
                out["lower80"], out["upper80"] = poisson.ppf(0.10, raw), poisson.ppf(0.90, raw)
                out["lower95"], out["upper95"] = poisson.ppf(0.025, raw), poisson.ppf(0.975, raw)
            elif model == "bayesian":
                var_noise = np.full(n, 95.0**2)
                var_coef = rng.uniform(5, 60, n)
                var_total = var_noise + var_coef
                sd = np.sqrt(var_total)
                z80, z95 = norm.ppf(0.90), norm.ppf(0.975)
                out["lower80"], out["upper80"] = raw - z80 * sd, raw + z80 * sd  # NOT clipped (spec §5.4)
                out["lower95"], out["upper95"] = raw - z95 * sd, raw + z95 * sd
                out["var_noise"], out["var_coef"], out["var_total"] = var_noise, var_coef, var_total
            frames.append(out)
    return pd.concat(frames, ignore_index=True)[list(PREDICTION_COLUMNS)]


def make_metrics(pred: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    test = pred[pred["period"] == "test"]
    rows = []
    for model, g in test.groupby("model", sort=False):
        rows.append({
            "model": model,
            "period": "test",
            "mae": g["abs_error"].mean(),
            "rmse": float(np.sqrt((g["signed_error"] ** 2).mean())),
            "n_hours": len(g),
            "train_seconds": round(float(rng.uniform(0.01, 3.0)), 3),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=ROOT / "config.json", type=Path)
    parser.add_argument("--out", default=ROOT / "artifacts_dummy", type=Path)
    args = parser.parse_args()

    if args.out.resolve() == (ROOT / "artifacts").resolve():
        raise SystemExit("Refusing to write dummy files into artifacts/ (that folder is for real results).")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    rng = np.random.default_rng(config.get("random_seed", 42))
    hours = load_hours(config)
    pred = make_predictions(hours, config["periods"], rng)
    metrics = make_metrics(pred, rng)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "models").mkdir(exist_ok=True)
    pred.to_csv(args.out / "predictions.csv", index=False)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    # Same rule as the real pipeline: choose on VALIDATION, never on test.
    val_mae = pred[pred["period"] == "validation"].groupby("model")["abs_error"].mean()
    default_model = min(MODEL_IDS, key=lambda m: (val_mae[m], MODEL_IDS.index(m)))
    frozen = {**config, "default_model": default_model, "dummy": True}
    (args.out / "config.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    (args.out / "DUMMY").write_text("Placeholder artifacts. Not model output.\n", encoding="utf-8")

    source = "hour.csv" if (ROOT / config["data_path"]).is_file() else "synthetic hours (hour.csv not found)"
    print(f"Wrote {len(pred):,} prediction rows from {source} to {args.out}")


if __name__ == "__main__":
    main()
