"""Write PLACEHOLDER artifacts so the dashboard screens can be built before the pipeline exists.

Owner: Ariel (C). Tasks 5.1 / 5.4 (PROJECT_PLAN.md).

    python scripts/make_dummy_artifacts.py            # -> artifacts_dummy/  (git-ignored)
    FDS_ARTIFACTS_DIR=artifacts_dummy streamlit run app.py

The numbers are NOT model output: forecasts are noisy hour-of-day averages, and the
intervals/variances only have the right *shape* (Poisson ppf bounds, unclipped Gaussian
bounds, var_total = var_noise + var_coef). The folder gets a DUMMY marker file and the
app shows a red banner whenever it reads it. Never copy these files into artifacts/.

All files follow the schemas in PROJECT_PLAN.md §2 and are internally consistent:
metrics*.csv are computed from the dummy predictions.csv, and the selected rows of
validation_results.csv carry the validation MAE of the dummy validation predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import data  # noqa: E402  (repo-root modules; the script lives in scripts/)
import features  # noqa: E402
import metrics  # noqa: E402
import train_evaluate  # noqa: E402
MODEL_IDS = ("baseline", "ridge", "lasso", "poisson", "bayesian")
PREDICTION_COLUMNS = (
    "timestamp", "period", "model", "raw_mean", "point", "actual", "signed_error", "abs_error",
    "lower80", "upper80", "lower95", "upper95", "var_noise", "var_coef", "var_total",
)
VALIDATION_COLUMNS = train_evaluate.VALIDATION_COLUMNS
DUMMY_SIGMA2_BASE = 9000.0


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
                var_noise = np.full(n, DUMMY_SIGMA2_BASE)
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
    """metrics.csv (PROJECT_PLAN.md §2): one row per model, test period, computed from predictions."""
    test = pred[pred["period"] == "test"]
    rows = []
    for model in MODEL_IDS:
        g = test[test["model"] == model]
        nll = float(-poisson.logpmf(g["actual"], g["raw_mean"]).mean()) if model == "poisson" else np.nan
        rows.append({
            "model": model,
            "period": "test",
            "mae": float(g["abs_error"].mean()),
            "rmse": float(np.sqrt((g["signed_error"] ** 2).mean())),
            "n_hours": len(g),
            "train_seconds": round(float(rng.uniform(0.01, 3.0)), 3),
            "poisson_nll": nll,
        })
    return pd.DataFrame(rows)


def make_coverage(pred: pd.DataFrame) -> pd.DataFrame:
    """metrics_coverage.csv: inclusive-bound coverage and mean width by all / hour / workingday."""
    test = pred[pred["period"] == "test"].copy()
    ts = pd.to_datetime(test["timestamp"])
    test["hour"] = ts.dt.hour
    test["workingday"] = (ts.dt.dayofweek < 5).astype(int)  # dummy only: real files use the dataset column
    rows = []
    for model in ("poisson", "bayesian"):
        g = test[test["model"] == model]
        for level, (lo, hi) in ((0.8, ("lower80", "upper80")), (0.95, ("lower95", "upper95"))):
            covered = (g[lo] <= g["actual"]) & (g["actual"] <= g[hi])
            width = g[hi] - g[lo]
            groups = [("all", "all", np.ones(len(g), bool))]
            groups += [("hour", str(h), (g["hour"] == h).to_numpy()) for h in range(24)]
            groups += [("workingday", str(w), (g["workingday"] == w).to_numpy()) for w in (0, 1)]
            for group_type, group, mask in groups:
                n = int(mask.sum())
                rows.append({
                    "model": model, "level": level, "group_type": group_type, "group": group, "n": n,
                    "coverage": float(covered[mask].mean()) if n else np.nan,
                    "nominal": level,
                    "mean_width": float(width[mask].mean()) if n else np.nan,
                })
    return pd.DataFrame(rows)


def make_residuals_by_hour(pred: pd.DataFrame, default_model: str) -> pd.DataFrame:
    g = pred[(pred["period"] == "test") & (pred["model"] == default_model)]
    hour = pd.to_datetime(g["timestamp"]).dt.hour
    stats = g.groupby(hour)["signed_error"].agg(["mean", "size"]).reindex(range(24))
    return pd.DataFrame({
        "model": default_model, "hour": range(24),
        "mean_residual": stats["mean"].to_numpy(), "n": stats["size"].fillna(0).astype(int).to_numpy(),
    })


def make_data_audit(config: dict, hours: pd.DataFrame) -> pd.DataFrame:
    """The real data.audit, so the dummy file has exactly the real schema. On the real hour.csv it is the
    real audit (the cleaning rules see the raw file); on synthetic hours nothing was dropped."""
    csv = ROOT / config["data_path"]
    hourly = data.load_hourly(csv) if csv.is_file() else hours.set_index("timestamp")
    return data.audit(hourly, config["periods"])


def make_count_distribution(hours: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Same function the pipeline uses, so the dummy file has exactly the real schema."""
    p = config["periods"]
    cnt = hours.set_index("timestamp")["cnt"]
    train = cnt[pd.Timestamp(p["train"]["start"]):pd.Timestamp(p["train"]["end"])].to_numpy()
    val = cnt[pd.Timestamp(p["validation"]["start"]):pd.Timestamp(p["validation"]["end"])].to_numpy()
    tk = SimpleNamespace(histogram_bins=metrics.histogram_bins, bin_proportions=metrics.bin_proportions,
                         total_variation=metrics.total_variation)
    return train_evaluate.count_distribution_table(train, val, config, tk)


def candidate_grid(config: dict) -> dict[str, list[dict]]:
    """The pipeline's own grid, with the dummy sigma2 estimate, so the two cannot drift apart."""
    return train_evaluate.candidate_grid(config, DUMMY_SIGMA2_BASE)


def dummy_feature_names(config: dict) -> list[str]:
    """The real Preprocessor's column names when data.py/features.py work, else generic placeholders."""
    try:
        hourly = data.load_hourly(ROOT / config["data_path"])
        raw = features.build_raw_features(hourly, hourly.index)
        train = np.asarray(data.assign_period(hourly.index, config["periods"])) == "train"
        return features.Preprocessor().fit(raw.loc[train]).transform(raw.iloc[:1])[1]
    except (NotImplementedError, FileNotFoundError):
        return [f"x{i:02d}" for i in range(59)]


def make_lasso_path(validation: pd.DataFrame, config: dict, rng: np.random.Generator) -> pd.DataFrame:
    """lasso_path.csv in the real schema, with each penalty's non-zero count matching validation_results."""
    names = dummy_feature_names(config)
    tol = float(config["lasso_zero_tolerance"])
    frames = []
    for _, row in validation[validation["experiment"] == "lasso_path"].iterrows():
        alpha = json.loads(row["params"])["alpha"]
        coef = np.zeros(len(names))
        keep = rng.choice(len(names), size=int(row["n_nonzero_coef"]), replace=False)
        coef[keep] = rng.normal(0, 40, size=len(keep)) + np.sign(rng.normal(size=len(keep))) * 2 * tol
        frames.append(pd.DataFrame({"alpha": alpha, "term": "intercept", "feature": ["(intercept)"],
                                    "coefficient": [float(rng.uniform(150, 250))], "nonzero": [pd.NA]}))
        frames.append(pd.DataFrame({"alpha": alpha, "term": "coefficient", "feature": names,
                                    "coefficient": coef, "nonzero": np.abs(coef) > tol}))
    return pd.concat(frames, ignore_index=True)[list(train_evaluate.LASSO_PATH_COLUMNS)]


def make_validation_results(pred: pd.DataFrame, config: dict, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """validation_results.csv (PROJECT_PLAN.md §2). The selected candidate of each model gets the
    validation MAE of the dummy predictions; the others get a strictly larger MAE."""
    val = pred[pred["period"] == "validation"]
    n_val = int(val["timestamp"].nunique())
    val_mae = val.groupby("model")["abs_error"].mean()
    rows, selected = [], {}
    for model, candidates in candidate_grid(config).items():
        pick = int(rng.integers(len(candidates)))
        selected[model] = candidates[pick]
        for i, params in enumerate(candidates):
            mae = val_mae[model] if i == pick else val_mae[model] + float(rng.uniform(0.5, 15.0))
            rows.append({"experiment": "model_selection", "model": model, "params": json.dumps(params),
                         "val_mae": mae, "n_hours": n_val, "selected": i == pick})
    lasso_alphas = sorted(c["alpha"] for c in candidate_grid(config)["lasso"])
    sel_lasso = {r["params"]: r["val_mae"] for r in rows if r["model"] == "lasso"}
    n_features = len(dummy_feature_names(config))
    for k, a in enumerate(lasso_alphas):                         # fewer non-zero coefficients as alpha grows
        params = json.dumps({"alpha": a})
        rows.append({"experiment": "lasso_path", "model": "lasso", "params": params, "val_mae": sel_lasso[params],
                     "n_hours": n_val, "selected": selected["lasso"] == {"alpha": a},
                     "n_nonzero_coef": max(2, n_features - 9 * k)})
    # history: like the real pipeline, the "full" rows ARE the model-selection Ridge rows
    ridge_rows = [r for r in rows if r["experiment"] == "model_selection" and r["model"] == "ridge"]
    rows += [{**r, "experiment": "history", "input_set": "full"} for r in ridge_rows]
    alphas = [c["alpha"] for c in candidate_grid(config)["ridge"]]
    pick = int(rng.integers(len(alphas)))
    for i, a in enumerate(alphas):
        mae = val_mae["ridge"] + 40.0 + (0.0 if i == pick else float(rng.uniform(0.5, 10.0)))
        rows.append({"experiment": "history", "model": "ridge", "params": json.dumps({"alpha": a}), "val_mae": mae,
                     "n_hours": n_val, "selected": i == pick, "input_set": "calendar_only"})
    df = pd.DataFrame(rows).reindex(columns=VALIDATION_COLUMNS)
    return df, selected


def make_inputs(config: dict) -> pd.DataFrame | None:
    """inputs.csv built with the REAL data/features code and the pipeline's own inputs_table, so the
    columns are exactly those of the real file. Returns None until data.py and features.py are
    implemented (or without hour.csv); the app then shows its "file missing" message for that panel."""
    try:
        hourly = data.load_hourly(ROOT / config["data_path"])
        raw = features.build_raw_features(hourly, hourly.index)
        period = pd.Series(np.asarray(data.assign_period(hourly.index, config["periods"])), index=hourly.index)
        prep = features.Preprocessor().fit(raw.loc[(period == "train").to_numpy()])
    except (NotImplementedError, FileNotFoundError):
        return None
    return train_evaluate.inputs_table(raw, prep, period, period.isin(["validation", "test"]).to_numpy())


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
    validation, selected = make_validation_results(pred, config, rng)

    # Same rule as the real pipeline: choose on VALIDATION (selected candidates), never on test.
    sel = validation[(validation["experiment"] == "model_selection") & validation["selected"]].set_index("model")["val_mae"]
    default_model = min(MODEL_IDS, key=lambda m: (sel[m], MODEL_IDS.index(m)))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "models").mkdir(exist_ok=True)
    pred.to_csv(args.out / "predictions.csv", index=False)
    make_metrics(pred, rng).to_csv(args.out / "metrics.csv", index=False)
    make_coverage(pred).to_csv(args.out / "metrics_coverage.csv", index=False)
    make_residuals_by_hour(pred, default_model).to_csv(args.out / "metrics_residuals_by_hour.csv", index=False)
    validation.to_csv(args.out / "validation_results.csv", index=False)
    make_lasso_path(validation, config, rng).to_csv(args.out / train_evaluate.LASSO_PATH_FILE, index=False)
    make_data_audit(config, hours).to_csv(args.out / "data_audit.csv", index=False)
    make_count_distribution(hours, config).to_csv(args.out / "count_distribution.csv", index=False)
    inputs = make_inputs(config)
    if inputs is not None:
        inputs.to_csv(args.out / "inputs.csv", index=False)
    frozen = {
        **config,
        "selected": selected,
        "default_model": default_model,
        "training_time_definition": "DUMMY: random numbers. The real definition is decided in task 4.8.",
        "history_experiment": train_evaluate.history_summary(validation),
        "lasso_experiment": {"zero_tolerance": float(config["lasso_zero_tolerance"]),
                             "coefficients_file": train_evaluate.LASSO_PATH_FILE, "intercept_excluded_from_count": True},
        "dummy": True,
    }
    (args.out / "config.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    (args.out / "DUMMY").write_text("Placeholder artifacts. Not model output.\n", encoding="utf-8")

    source = "hour.csv" if (ROOT / config["data_path"]).is_file() else "synthetic hours (hour.csv not found)"
    print(f"Wrote {len(pred):,} prediction rows from {source} to {args.out} (default model: {default_model})")
    if inputs is None:
        print("inputs.csv skipped: needs data.load_hourly, features.build_raw_features and features.Preprocessor")


if __name__ == "__main__":
    main()
