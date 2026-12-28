"""Every number in the report's result tables, and the measured numbers in its text, against their exact source.

PDF p.25: "Provide the necessary explanations in writing, with readable figures/tables and references to measured
results." AGENTS.md §7: "Every number comes from a saved file … Do not round silently."

How it works:
  * tables: each table of chapters 1-4 that holds measured values is rebuilt cell by cell from the exact row and
    column of artifacts/ (or data/raw/hour.csv for the counts of 2.1 and 2.3), formatted with the decimals the report
    uses, and must equal the table in the Markdown file, integers and labels included;
  * text: each sentence fragment below is rebuilt from the exact value and must occur in its chapter, so a number is
    tied to the words around it and cannot match some other value by chance.

Not covered, because they are not in a file that can be re-read: the first-run and alpha = 0.001 comparison values that
2.5 quotes from ai_log.md entry 8, and the machine and timing records of docs/checks_record.md quoted in 4.4.

Owner: Ariel (C)
"""
from __future__ import annotations

import importlib.util
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data
import features

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
CSV = ROOT / "data" / "raw" / "hour.csv"
pytestmark = pytest.mark.skipif(not CSV.is_file(), reason="needs the real hour.csv")

MODELS = ("baseline", "ridge", "lasso", "poisson", "bayesian")
NAMES = {"baseline": "Seasonal baseline", "ridge": "Ridge regression (default ★)", "lasso": "Lasso regression",
         "poisson": "Poisson count forecast", "bayesian": "Bayesian linear regression"}
EXAMPLE = pd.Timestamp("2012-08-01 08:00")
CHAPTERS = {"1": "chapter1_application_and_design.md", "2a": "chapter2_data_and_modelling.md", "2b": "chapter2_models.md",
            "3": "chapter3_results.md", "4": "chapter4_limitations.md"}

_spec = importlib.util.spec_from_file_location("chapter2_numbers", ROOT / "scripts" / "chapter2_numbers.py")
c2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c2)


# ------------------------------------------------------------------ sources


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(ART / name, float_precision="round_trip")


CONFIG = json.loads((ART / "config.json").read_text(encoding="utf-8"))
PREP = json.loads((ART / "models" / "preprocessing.json").read_text(encoding="utf-8"))
PRED = read("predictions.csv").assign(timestamp=lambda d: pd.to_datetime(d["timestamp"]))
TEST, VAL = PRED[PRED["period"] == "test"], PRED[PRED["period"] == "validation"]
INPUTS = read("inputs.csv").assign(timestamp=lambda d: pd.to_datetime(d["timestamp"])).set_index("timestamp")
METRICS = read("metrics.csv").set_index("model")
VALIDATION = read("validation_results.csv").assign(p=lambda d: d["params"].map(json.loads))
SELECTION = VALIDATION[VALIDATION["experiment"] == "model_selection"]
COVERAGE = read("metrics_coverage.csv")
LASSO = read("lasso_path.csv")
COUNTS = read("count_distribution.csv")
RESIDUALS = read("metrics_residuals_by_hour.csv").set_index("hour")
AUDIT = read("data_audit.csv").set_index("period")
COEF = read("models/coefficients.csv").set_index(["model", "feature"])["coefficient"]
POSTERIOR = read("models/bayesian_posterior_mean.csv").set_index("feature")
BASELINE = read("models/baseline_table.csv")
SIGMA2 = CONFIG["bayesian_sigma2_estimate"]["value"]


@pytest.fixture(scope="module")
def hourly() -> pd.DataFrame:
    return data.load_hourly(CSV)


@pytest.fixture(scope="module")
def raw_file() -> pd.DataFrame:
    """hour.csv itself, for the fields the model does not receive (weathersit) and for source hours."""
    raw = pd.read_csv(CSV)
    raw.index = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    return raw


# ------------------------------------------------------------------ formatting and parsing


def num(x: float, d: int = 2, sign: bool = False) -> str:
    """A number as the report prints it: d decimals (an exact half rounds up), thousands separators, a real minus."""
    x = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    return f"{x:{'+' if sign else ''},.{d}f}".replace("-", "−")


def plain(x: float, d: int = 2, sign: bool = False) -> str:
    return num(x, d, sign).replace(",", "")


def pct(x: float, d: int = 2, sign: bool = False) -> str:
    return num(x * 100, d, sign) + "%"


def clean(cell: str) -> str:
    return re.sub(r"\s+", " ", cell.replace("**", "").replace("`", "")).strip()


def tables(chapter: str) -> dict[str, list[list[str]]]:
    """All Markdown tables of a chapter, by header row; cells without bold and code marks."""
    found, rows = {}, []
    lines = (ROOT / "reports" / CHAPTERS[chapter]).read_text(encoding="utf-8").splitlines() + [""]
    for line in lines:
        if line.startswith("|"):
            rows.append([clean(c) for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))])
        elif rows:
            found[" | ".join(rows[0])] = rows[2:]
            rows = []
    return found


def table(chapter: str, *header: str) -> list[list[str]]:
    hits = [body for head, body in tables(chapter).items() if all(h in head for h in header)]
    assert len(hits) == 1, (chapter, header, len(hits))
    return hits[0]


def text(chapter: str) -> str:
    """Running text of a chapter: no HTML comments, no tables, single spaces, no bold and code marks."""
    s = (ROOT / "reports" / CHAPTERS[chapter]).read_text(encoding="utf-8")
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    return clean("\n".join(line for line in s.splitlines() if not line.startswith("|")))


def saved(model: str, t=EXAMPLE) -> pd.Series:
    return TEST[(TEST["model"] == model) & (TEST["timestamp"] == pd.Timestamp(t))].iloc[0]


def val_mae(model: str, **params) -> float:
    g = SELECTION[SELECTION["model"] == model]
    g = g[g["selected"]] if not params else g[g["p"].map(lambda p: all(p.get(k) == v for k, v in params.items()))]
    return g["val_mae"].item()


def coverage(model: str, level: float, group_type: str = "all", group: str = "all") -> pd.Series:
    hit = ((COVERAGE["model"] == model) & np.isclose(COVERAGE["level"], level)
           & (COVERAGE["group_type"] == group_type) & (COVERAGE["group"] == group))
    return COVERAGE[hit].iloc[0]


def lasso(alpha: float, feature: str) -> float:
    return LASSO[(LASSO["alpha"] == alpha) & (LASSO["feature"] == feature)]["coefficient"].item()


def base_mean(hour: int, workingday: int) -> float:
    return BASELINE[(BASELINE["hour"] == hour) & (BASELINE["workingday"] == workingday)]["mean"].item()


def settings(model: str, sigma_decimals: int) -> str:
    p = CONFIG["selected"][model]
    if not p:
        return "—"
    out = f"alpha={p['alpha']:g}"
    return out + (f", sigma2={p['sigma2']:.{sigma_decimals}f}" if "sigma2" in p else "")


# ------------------------------------------------------------------ chapter 1 tables


def test_table_of_walkthrough_inputs():
    row = INPUTS.loc[EXAMPLE]
    expected = []
    for label, name, fmt in (("Count one hour earlier", "previous_hour_count", "{:.0f}"),
                             ("Count 24 hours earlier", "previous_day_count", "{:.0f}"),
                             ("Count 168 hours earlier", "previous_week_count", "{:.0f}"),
                             ("Mean of the previous 24 counts", "previous_24_hour_mean", "{:.4f}"),
                             ("Previous-hour temperature (normalised)", "previous_hour_temp", "{:g}"),
                             ("Previous-hour humidity (normalised)", "previous_hour_hum", "{:g}"),
                             ("Previous-hour wind speed (normalised)", "previous_hour_windspeed", "{:g}")):
        assert not row[f"{name}__missing"]
        source = row[f"{name}__source"].replace("..", " to ") + (" (all 24 hours recorded)" if "24_hour" in name else "")
        expected.append([label, fmt.format(row[name]), source])
    assert table("1", "Input", "Source hour(s)") == expected


def test_table_of_walkthrough_forecasts():
    labels = {"baseline": "Seasonal baseline (mean of 08:00 on working days)", "ridge": "Ridge regression (default)"}
    expected = []
    for m in MODELS:
        r, d = saved(m), 0 if m == "poisson" else 2
        ranges = ["Unavailable" if pd.isna(r[f"lower{k}"]) else f"[{plain(r[f'lower{k}'], d)}, {plain(r[f'upper{k}'], d)}]"
                  for k in (80, 95)]
        expected.append([labels.get(m, NAMES[m]), plain(r["point"]), *ranges, plain(r["signed_error"], sign=True)])
    assert table("1", "Point forecast", "80% interval") == expected


# ------------------------------------------------------------------ chapter 2 tables


def test_table_of_the_audit():
    names = {"train": "Training", "validation": "Validation", "test": "Test", "all": "All"}
    expected = [[label, f"{AUDIT.loc[p, 'start']} – {AUDIT.loc[p, 'end']}",
                 *(num(AUDIT.loc[p, c], 0) for c in ("expected_hours", "observed_hours", "missing_hours"))]
                for p, label in names.items()]
    assert table("2a", "Period", "Calendar hours") == expected
    assert (AUDIT[["duplicate_rows", "excluded_rows"]] == 0).all().all()


def test_table_of_gap_lengths(hourly):
    missing = data.expected_hours(hourly.index.min(), hourly.index.max()).difference(hourly.index)
    counts = c2.gap_runs(missing)["hours"].value_counts().sort_index()
    single = [int(h) for h in counts.index if counts[h] == 1]
    assert table("2a", "Gap length") == [
        ["1 hour", str(counts[1])], ["2 hours", str(counts[2])],
        [", ".join(map(str, single)) + " hours", "1 each"]]
    assert set(counts.index) == {1, 2, *single}
    assert f"The {len(missing)} missing hours form {int(counts.sum())} separate gaps" in text("2a")


def test_table_of_missing_history_shares(hourly):
    raw = features.build_raw_features(hourly, hourly.index)
    period = data.assign_period(hourly.index, CONFIG["periods"]).to_numpy()
    expected = []
    for label, name in (("previous hour (count and weather)", "previous_hour_count"), ("previous day", "previous_day_count"),
                        ("previous week", "previous_week_count"), ("previous 24-hour mean", "previous_24_hour_mean")):
        cells = []
        for p in ("train", "validation", "test"):
            flag = raw.loc[period == p, f"{name}__missing"]
            cells.append("0% (0)" if not flag.any() else f"{flag.mean() * 100:.2f}% ({int(flag.sum()):,})")
        expected.append([label, *cells])
    assert table("2a", "Training (11,539 h)", "Test (3,632 h)") == expected
    for name in ("previous_hour_temp", "previous_hour_hum", "previous_hour_windspeed"):      # "count and weather"
        assert (raw[f"{name}__missing"] == raw["previous_hour_count__missing"]).all()


def test_table_2_5_selected_settings():
    rank = {m: r + 1 for r, m in enumerate(sorted(MODELS, key=lambda m: CONFIG["selected_validation_mae"][m]))}
    expected = [[NAMES[m], str(int((SELECTION["model"] == m).sum())), settings(m, 4), num(val_mae(m), 4), str(rank[m]),
                 num(METRICS.loc[m, "mae"], 4)] for m in MODELS]
    assert table("2b", "Candidate count") == expected


def test_table_2_6_worked_bayesian_mean():
    row = INPUTS.loc[EXAMPLE]
    expected, total = [], 0.0
    terms = [("(intercept)", "constant 1", 1.0), ("hour=08", "hour 8", 1.0), ("weekday=3", "Wednesday", 1.0),
             ("month=08", "August", 1.0), ("workingday", "1", 1.0)]
    labels = {"previous_hour_count": "{:.0f} (07:00)", "previous_day_count": "{:.0f} (t − 24h)",
              "previous_week_count": "{:.0f} (t − 168h)", "previous_24_hour_mean": "{:.4f}",
              "previous_hour_temp": "{:g} (07:00)", "previous_hour_hum": "{:g} (07:00)", "previous_hour_windspeed": "{:g} (07:00)"}
    for name, label in labels.items():
        terms.append((name, label.format(row[name]), (row[f"{name}__used"] - PREP["means"][name]) / PREP["stds"][name]))
    for name, label, phi in terms:
        m, sd = POSTERIOR.loc[name, ["posterior_mean", "posterior_sd"]]
        total += phi * m
        expected.append([name, label, num(phi, 4, True), num(m, 4, True), num(sd, 4), num(phi * m, 4, True)])
    body = table("2b", "Posterior mean")
    assert body[:-1] == expected
    assert body[-1][-1] == num(total, 4) and total == pytest.approx(saved("bayesian")["raw_mean"], abs=1e-9)


# ------------------------------------------------------------------ chapter 3 tables


def test_table_3_1_point_errors():
    b = METRICS.loc["baseline", "mae"]
    expected_deterministic = []
    for m in MODELS:
        r = METRICS.loc[m]
        delta = "—" if m == "baseline" else f"{num(r['mae'] - b, 4, True)} ({pct(r['mae'] / b - 1, 2, True)})"
        expected_deterministic.append([
            NAMES[m], settings(m, 2), num(val_mae(m), 4), num(r["mae"], 4), num(r["rmse"], 4), delta,
            num(r["rmse"] / r["mae"], 3),
        ])
    rows = table("3", "Train time (s)")
    assert [row[:-1] for row in rows] == expected_deterministic
    # Train time (s) is machine-dependent wall-clock timing of the committed run; verify valid positive formatting
    # without breaking when train_evaluate.py is rerun on another machine before pytest.
    assert all(re.fullmatch(r"\d+\.\d{3}", row[-1]) and float(row[-1]) > 0 for row in rows)
    assert np.isfinite(METRICS["train_seconds"]).all() and (METRICS["train_seconds"] > 0).all()


def test_table_of_largest_poisson_misses():
    top = TEST[TEST["model"] == "poisson"].sort_values(["abs_error", "timestamp"], ascending=[False, True]).head(3)
    expected = [[f"{r.timestamp:%Y-%m-%d %H:%M}", num(r.raw_mean), num(r.actual, 0), num(r.signed_error)]
                for r in top.itertuples()]
    assert table("3", "Poisson μ") == expected


def test_table_3_2_coverage():
    expected = []
    for m, label in (("poisson", "Poisson"), ("bayesian", "Bayesian")):
        for level in (0.8, 0.95):
            everything = coverage(m, level)
            expected.append([label, f"{level:.0%}", pct(everything["coverage"]),
                             *(pct(coverage(m, level, "workingday", g)["coverage"]) for g in ("0", "1")),
                             num(everything["mean_width"])])
    assert table("3", "Nominal level", "All test hours (3,632)", "Weekend/holiday (1,175)", "Working day (2,457)") == expected
    assert [int(coverage("poisson", 0.8, "workingday", g)["n"]) for g in ("0", "1")] == [1175, 2457]
    w = {(m, k, g): num(coverage(m, k, "workingday", g)["mean_width"])
         for m in ("poisson", "bayesian") for k in (0.8, 0.95) for g in ("0", "1")}
    p, b = ([w[m, k, g] for k in (0.8, 0.95) for g in ("0", "1")] for m in ("poisson", "bayesian"))
    assert (f"Poisson {p[0]} / {p[1]} (80%) and {p[2]} / {p[3]} (95%); Bayesian {b[0]} / {b[1]} and {b[2]} / {b[3]}."
            in text("3"))


def test_table_3_3a_lasso_penalties():
    rows = VALIDATION[VALIDATION["experiment"] == "lasso_path"]
    chosen = CONFIG["selected"]["lasso"]["alpha"]
    best = val_mae("lasso")
    expected = []
    for r in rows.assign(a=rows["p"].map(lambda p: float(p["alpha"]))).sort_values("a").itertuples():
        coefs = LASSO[(LASSO["alpha"] == r.a) & (LASSO["term"] == "coefficient")]["coefficient"]
        nonzero = int((coefs.abs() > CONFIG["lasso_zero_tolerance"]).sum())
        assert nonzero == r.n_nonzero_coef and len(coefs) == 59
        expected.append([str(r.a), num(r.val_mae, 4), num(r.val_mae - best, 4, True), str(nonzero),
                         num(lasso(r.a, "(intercept)"), 4), "✓" if r.a == chosen else ""])
    assert table("3", "Non-zero predictors (of 59)") == expected


def test_table_3_3b_lasso_coefficients():
    alphas = (0.001, 0.1, 0.5, 1.0, 5.0, 10.0)
    body = table("3", "Encoded feature")
    assert len(body) == 12
    for feature, scale, *cells in body:
        kind = ("0/1 flag" if feature.endswith("__missing") else "0/1 indicator" if "=" in feature else "standardised")
        values = [lasso(a, feature) for a in alphas]
        assert (scale, cells) == (kind, ["0" if abs(v) <= CONFIG["lasso_zero_tolerance"] else num(v, 4, True) for v in values]), feature


def test_table_3_4_history():
    h = CONFIG["history_experiment"]
    cal, full, diff = h["calendar_only"], h["full"], h["mae_calendar_only_minus_full"]
    n = len(PREP["feature_names"])
    expected = [["Calendar only", str(n - 14), f"{cal['params']['alpha']}", num(cal["n_hours"], 0), num(cal["val_mae"], 4)],
                ["Full required input set", str(n), f"{full['params']['alpha']}", num(full["n_hours"], 0), num(full["val_mae"], 4)],
                ["Difference (calendar-only − full)", "—", "—", num(full["n_hours"], 0),
                 f"{num(diff, 4, True)} ({pct(-diff / cal['val_mae'])})"]]
    assert table("3", "Encoded predictors") == expected
    rows = VALIDATION[(VALIDATION["experiment"] == "history") & VALIDATION["selected"]].set_index("input_set")["val_mae"]
    assert rows["calendar_only"] == cal["val_mae"] and rows["full"] == full["val_mae"]
    assert sum(not f.startswith("previous_") for f in PREP["feature_names"]) == n - 14


def test_table_3_5_count_distribution():
    d = COUNTS.assign(shift=COUNTS["validation_proportion"] - COUNTS["train_proportion"])
    expected = []
    for r in d.reindex(d["shift"].abs().sort_values(ascending=False, kind="stable").index).head(5).itertuples():
        expected.append([str(r.bin), r.label, num(r.train_count, 0), pct(r.train_proportion), num(r.validation_count, 0),
                         pct(r.validation_proportion), num(r.shift * 100, 2, True) + " pp"])
    for label, part in (("All bins < 243.6 (bins 0–7)", d[d["bin"] <= 7]), ("All bins ≥ 243.6 (bins 8–20)", d[d["bin"] >= 8])):
        expected.append(["—", label, num(part["train_count"].sum(), 0), pct(part["train_proportion"].sum()),
                         num(part["validation_count"].sum(), 0), pct(part["validation_proportion"].sum()),
                         num(part["shift"].sum() * 100, 2, True) + " pp"])
    assert table("3", "Bin", "Training share") == expected
    assert d.loc[d["bin"] == 8, "lower"].item() == pytest.approx(243.6) and len(d) == 21


def test_table_3_6_largest_errors():
    ridge = TEST[TEST["model"] == CONFIG["default_model"]]
    top = ridge.sort_values(["abs_error", "timestamp"], ascending=[False, True]).head(10)
    expected = [[str(i), f"{r.timestamp:%Y-%m-%d %H:%M}", num(r.actual, 0), num(r.point), num(r.signed_error, sign=True), num(r.abs_error)]
                for i, r in enumerate(top.itertuples(), 1)]
    assert table("3", "Absolute error") == expected


# ------------------------------------------------------------------ chapter 4 table


def test_table_4_1_cases():
    ridge = TEST[TEST["model"] == "ridge"].sort_values(["abs_error", "timestamp"], ascending=[False, True]).reset_index(drop=True)
    expected = []
    for case, stamp in enumerate(("2012-10-02 08:00", "2012-09-25 17:00", "2012-10-09 08:00"), 1):
        t = pd.Timestamp(stamp)
        rank = ridge.index[ridge["timestamp"] == t][0] + 1
        r, i = ridge.loc[rank - 1], INPUTS.loc[t]
        assert not i[[c for c in INPUTS.columns if c.endswith("__missing")]].any()
        expected.append([str(case), str(rank), f"{stamp} ({t:%a})", f"{i['workingday']}, {i['holiday']}", num(r["actual"], 0),
                         num(r["point"]), num(r["signed_error"], sign=True),
                         *(f"{i[f'previous_{k}_count']:.0f}" for k in ("hour", "day", "week")),
                         " / ".join(f"{i[f'previous_hour_{k}']:g}" for k in ("temp", "hum", "windspeed"))])
    assert table("4", "Case", "Rank") == expected


# ------------------------------------------------------------------ running text


def assert_in(chapter: str, *fragments: str) -> None:
    s = text(chapter)
    missing = [f for f in fragments if f not in s]
    assert not missing, missing


def test_text_chapter_1():
    r = saved("ridge")
    assert_in("1", f"The saved Ridge model returns {plain(r['point'])} rentals",
              f"shows the recorded count, {r['actual']:.0f}. The signed error (actual − forecast) is {plain(r['signed_error'], sign=True)}",
              f"giving the {len(PREP['feature_names'])}-column input vector",
              f"the Bayesian 80% interval contains {pct(coverage('bayesian', 0.8)['coverage'])} of the recorded counts and the "
              f"Poisson 80% interval {pct(coverage('poisson', 0.8)['coverage'])}",
              f"{len(TEST) // 5:,} recorded hours", f"missing {AUDIT.loc['all', 'missing_hours']} hours")
    linear = [saved(m)["point"] for m in ("ridge", "lasso", "bayesian")]
    assert max(linear) - min(linear) < 0.03                              # "agree to within 0.03 rentals"
    assert_in("1", "agree to within 0.03 rentals and miss by about 17", f"misses by {saved('baseline')['signed_error']:.0f};",
              f"Poisson over-forecasts by {saved('poisson')['abs_error']:.0f}")


def test_text_chapter_2_data(hourly):
    missing = data.expected_hours(hourly.index.min(), hourly.index.max()).difference(hourly.index)
    h = missing.hour
    assert_in("2a", f"{len(hourly):,} rows, one per recorded hour",
              f"{int(((h == 3) | (h == 4)).sum())} of the {len(missing)} missing hours fall at 03:00 or 04:00, and "
              f"{int((h >= 7).sum())} fall in the 17 hours from 07:00 to 23:00",
              f"The smallest recorded count in the whole file is {hourly['cnt'].min()}. No hour is recorded with cnt = 0",
              f"{PREP['medians']['previous_hour_count']:.0f} rentals for previous_hour_count, "
              f"{PREP['medians']['previous_24_hour_mean']:.2f} for previous_24_hour_mean",
              f"one matrix with {len(PREP['feature_names'])} columns", "keeps the 45 calendar columns")
    assert not (hourly["cnt"] == 0).any()
    runs = c2.gap_runs(missing).sort_values(["hours", "first"], ascending=[False, True]).head(5)
    f, *rest = runs.itertuples()
    assert_in("2a", f"{f.first:%Y-%m-%d %H:%M} – {f.last:%m-%d %H:%M} ({f.hours} h, test)")
    for r in rest:
        end = f"{r.last:%H:%M}" if r.last.date() == r.first.date() else f"{r.last:%m-%d %H:%M}"
        assert_in("2a", f"{r.first:%Y-%m-%d %H:%M} – {end} ({r.hours} h)")


def test_text_chapter_2_models():
    pairs = BASELINE[BASELINE["group"] == "pair"]
    n0, n1 = (pairs[pairs["workingday"] == w]["n"] for w in (0, 1))
    at8 = pairs[pairs["hour"] == 8].set_index("workingday")
    overall = BASELINE[BASELINE["group"] != "pair"].iloc[0]
    b = saved("bayesian")
    sd = np.sqrt(b["var_total"])
    top = {m: val_mae(m) for m in MODELS}

    def step(model):
        g = SELECTION[SELECTION["model"] == model]
        g = g.assign(a=g["p"].map(lambda p: p["alpha"])).sort_values("a")
        assert CONFIG["selected"][model]["alpha"] == g["a"].iloc[0]       # "the smallest one tested"
        return g["val_mae"].iloc[1] - g["val_mae"].iloc[0]

    assert_in("2b", f"All {len(pairs)} pairs occur in training, with {n0.min()}–{n0.max()} hours per non-working-day hour and "
              f"{n1.min()}–{n1.max()} per working-day hour",
              f"08:00 on a working day has mean {at8.loc[1, 'mean']:.2f} ({at8.loc[1, 'n']} hours), and 08:00 on other days "
              f"{at8.loc[0, 'mean']:.2f} ({at8.loc[0, 'n']} hours)",
              f"overall training mean, {overall['mean']:.2f} ({overall['n']:,} hours)",
              f"σ² = {SIGMA2:,.6f}",
              f"lowest validation MAE, {top['ridge']:.4f}, ahead of Bayesian by {top['bayesian'] - top['ridge']:.4f} and Lasso by "
              f"{top['lasso'] - top['ridge']:.4f}",
              f"differ by {step('ridge'):.4f} for Ridge, {step('lasso'):.4f} for Lasso, {step('poisson'):.4f} for Poisson and "
              f"{step('bayesian'):.4f} for Bayesian",
              "ranking stayed the same: " + ", ".join(f"{label} {METRICS.loc[m, 'mae']:.4f}" for m, label in (
                  ("ridge", "Ridge"), ("bayesian", "Bayesian"), ("lasso", "Lasso"))),
              f"forecasts {b['point']:.2f} with predictive variance {b['var_total']:,.2f}",
              f"The sum, {b['raw_mean']:.6f}, equals",
              f"σ² = {b['var_noise']:,.2f}, {b['var_noise'] / b['var_total']:.2%} of the predictive variance",
              f"φᵀSφ = {b['var_coef']:.2f}, {b['var_coef'] / b['var_total']:.2%} (a standard deviation of about {np.sqrt(b['var_coef']):.2f})",
              f"around the unclipped μ* = {b['raw_mean']:.4f}",
              f"is {b['actual']:.0f} (signed error {b['signed_error']:+.2f}), inside both intervals",
              f"intervals cover {coverage('bayesian', 0.8)['coverage']:.2%} of hours at 80% and {coverage('bayesian', 0.95)['coverage']:.2%} at 95%")
    for k, z in ((80, "1.28155"), (95, "1.95996")):
        lo, hi = b[f"lower{k}"], b[f"upper{k}"]
        assert_in("2b", f"{k}%: {b['raw_mean']:.4f} ± {z} × {sd:.4f} = [{lo:.2f}, {hi:.2f}] ([{lo:.4f}, {hi:.4f}])")
    source = (ROOT / "reports" / CHAPTERS["2b"]).read_text(encoding="utf-8").replace("{,}", ",")
    for piece in (f"{b['var_noise']:,.4f} + {b['var_coef']:.4f} = \\mathbf{{{b['var_total']:,.4f}}}", f"\\mathbf{{{sd:.4f}}}"):
        assert piece in source, piece
    used = [POSTERIOR.loc[n, "posterior_sd"] for n in ("(intercept)", "hour=08", "weekday=3", "month=08", "workingday")]
    assert_in("2b", f"({min(used):.2f} to {max(used):.2f})")
    val = VAL[VAL["model"] == "bayesian"]
    test = TEST[TEST["model"] == "bayesian"]
    ratio = np.var(test["actual"] - test["raw_mean"])
    assert_in("2b", f"({ratio:,.2f}, python scripts/report_diagnostics.py) is {ratio / SIGMA2:.2f} times the training σ²")
    assert len(val) == 2208
    grids = CONFIG["hyperparameter_grids"]
    assert_in("2b", "Ridge: five penalties, α ∈ {" + ", ".join(f"{a:g}" for a in grids["ridge"]["alpha"]) + "}",
              "Lasso: seven penalties, α ∈ {" + ", ".join(f"{a:g}" for a in grids["lasso"]["alpha"]) + "}",
              "Bayesian: five prior precisions, α ∈ {" + ", ".join(f"{a:g}" if a != 1e-4 else "0.0001" for a in grids["bayesian"]["alpha"]) + "}")
    assert grids["poisson"]["alpha"] == [1e-5, 1e-4, 1e-3, 1e-2, 0.1]
    assert_in("2b", "Poisson: five penalties, α ∈ {10⁻⁵, 10⁻⁴, 10⁻³, 10⁻², 0.1}")


def test_text_2_5_smaller_penalties():
    """2.5: what smaller penalties would score on validation (10 to 40 s, most of it one Lasso fit)."""
    spec = importlib.util.spec_from_file_location("penalty_sensitivity", ROOT / "scripts" / "penalty_sensitivity.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    t = script.measure()
    for m in script.SMALLER:                                             # the control: the selected penalty, refitted
        assert t[(t["model"] == m) & t["selected"]]["val_mae"].item() == pytest.approx(val_mae(m), abs=1e-6)
    gain = t.groupby("model")["gain_over_selected"].max()
    best = t.loc[t["val_mae"].idxmin()]
    assert best["model"] == "ridge"
    assert {m: min(a) for m, a in script.SMALLER.items()} == {"ridge": 1e-5, "lasso": 1e-4, "poisson": 1e-7, "bayesian": 1e-6}
    assert_in("2b", f"by at most {gain['ridge']:.4f}, {gain['lasso']:.4f}, {gain['poisson']:.4f} and {gain['bayesian']:.4f}, and Ridge "
              f"({best['val_mae']:.4f}) would still be the lowest", "Ridge down to 10⁻⁵, Lasso 10⁻⁴, Poisson 10⁻⁷, Bayesian 10⁻⁶")


def test_text_3_1_point_errors():
    b, r, p = METRICS.loc["baseline"], METRICS.loc["ridge"], METRICS.loc["poisson"]
    linear = METRICS.loc[["ridge", "lasso", "bayesian"]]
    po = TEST[TEST["model"] == "poisson"]
    clipped = {m: int((TEST[TEST["model"] == m]["raw_mean"] < 0).sum()) for m in MODELS}
    assert clipped["ridge"] == clipped["bayesian"] and clipped["baseline"] == clipped["poisson"] == 0
    assert_in("3", f"on {clipped['ridge']} test hours for Ridge and Bayesian and {clipped['lasso']} for Lasso",
              f"same {int(r['n_hours']):,} observed test hours", f"the {AUDIT.loc['test', 'missing_hours']} missing hours",
              f"cut the baseline's test MAE by {1 - r['mae'] / b['mae']:.0%}, Poisson by {1 - p['mae'] / b['mae']:.0%}",
              f"test MAE from {b['mae']:.2f} to {r['mae']:.2f} ({pct(r['mae'] / b['mae'] - 1, 1)}) and test RMSE from {b['rmse']:.2f} to "
              f"{r['rmse']:.2f} ({pct(r['rmse'] / b['rmse'] - 1, 1)})",
              f"test MAE spans {np.ptp(linear['mae']):.4f} and test RMSE {np.ptp(linear['rmse']):.4f} rentals/hour",
              f"Poisson cuts test MAE by {1 - p['mae'] / b['mae']:.0%} against the baseline ({p['mae']:.2f}), but stays about "
              f"{p['mae'] - r['mae']:.0f} above the linear models",
              f"({p['rmse']:.2f} vs {b['rmse']:.2f}, {p['rmse'] / b['rmse'] - 1:+.1%})",
              f"(RMSE/MAE = {b['rmse'] / b['mae']:.2f}) and the linear models ({r['rmse'] / r['mae']:.2f})",
              f"the ratio rises to {p['rmse'] / p['mae']:.2f}",
              f"μ > 1,000 on {int((po['raw_mean'] > 1000).sum())} test hours and misses by more than 500 on {int((po['abs_error'] > 500).sum())}",
              f"validation MAE ({val_mae('ridge'):.4f}), ahead of Bayesian by {val_mae('bayesian') - val_mae('ridge'):.4f} and Lasso by "
              f"{val_mae('lasso') - val_mae('ridge'):.4f}",
              f"The {METRICS.loc['bayesian', 'mae'] - r['mae']:.4f} test gap between Ridge and Bayesian",
              f"baseline ({b['mae']:.2f} vs {val_mae('baseline'):.2f}) and the linear models ({r['mae']:.2f} vs {val_mae('ridge'):.2f}), while "
              f"Poisson gets worse ({p['mae']:.2f} vs {val_mae('poisson'):.2f})")
    order = METRICS["mae"].sort_values().index.tolist()
    assert order == ["ridge", "bayesian", "lasso", "poisson", "baseline"]
    assert np.isfinite(METRICS["train_seconds"]).all() and (METRICS["train_seconds"] > 0).all()
    # The training times quoted in the text are those of the committed run, which a rerun replaces (README step 3), so
    # only the form of the sentence is checked here, as for the time column of Table 3.1.
    assert re.search(r"Lasso took \d+\.\d{2} s in the committed run", text("3"))
    top3 = po.sort_values("abs_error", ascending=False).head(3)
    assert (top3["signed_error"] < 0).all() and (top3["timestamp"].dt.hour == 18).all()     # "all over-forecasts at 18:00"


def test_text_3_2_uncertainty():
    po, ba = TEST[TEST["model"] == "poisson"], TEST[TEST["model"] == "bayesian"]
    vpo, vba = VAL[VAL["model"] == "poisson"], VAL[VAL["model"] == "bayesian"]
    disp = {k: float(np.mean((g["actual"] - g["raw_mean"]) ** 2 / g["raw_mean"])) for k, g in (("val", vpo), ("test", po))}
    var = {k: float(np.var(g["actual"] - g["raw_mean"])) for k, g in (("val", vba), ("test", ba))}

    def hour(model, level, h):
        return coverage(model, level, "hour", str(h))

    n = [int(hour("poisson", 0.8, h)["n"]) for h in range(24)]
    by = {(m, k): [hour(m, k, h)["coverage"] for h in range(24)] for m in ("poisson", "bayesian") for k in (0.8, 0.95)}
    width = {k: [hour("bayesian", k, h)["mean_width"] for h in range(24)] for k in (0.8, 0.95)}
    for k in (0.8, 0.95):
        assert max(by["poisson", k]) < k                                      # "under-covers at every hour of the day"
    assert list(np.argsort(by["poisson", 0.8])[:5]) == [6, 7, 17, 9, 8] and int(np.argmax(by["poisson", 0.8])) == 4
    assert (ba["var_noise"] / ba["var_total"]).min() > 0.97
    P, B = {k: coverage("poisson", k)["coverage"] for k in (0.8, 0.95)}, {k: coverage("bayesian", k)["coverage"] for k in (0.8, 0.95)}

    def wd(model, level, g, d=0):
        return f"{coverage(model, level, 'workingday', g)['coverage']:.{d}%}"

    night = range(0, 6)
    assert_in("3", f"fall {(0.8 - B[0.8]) * 100:.1f} percentage points short at 80% ({B[0.8]:.2%}) and {(0.95 - B[0.95]) * 100:.1f} at 95% ({B[0.95]:.2%}); "
              f"the Poisson intervals cover only {P[0.8]:.2%} and {P[0.95]:.2%}",
              f"{int((ba['lower80'] < 0).sum())} of the {len(ba):,} test hours at 80% and {int((ba['lower95'] < 0).sum()):,} at 95%",
              f"of {METRICS.loc['poisson', 'poisson_nll']:.4f} nats/hour", f"each hour of the day has {min(n)}–{max(n)} test hours",
              f"{P[0.8]:.0%} at 80% and {P[0.95]:.0%} at 95%, lower on weekends and holidays ({wd('poisson', 0.8, '0')} / "
              f"{wd('poisson', 0.95, '0')}) than on working days ({wd('poisson', 0.8, '1')} / {wd('poisson', 0.95, '1')})",
              f"06:00 ({by['poisson', 0.8][6]:.1%}), 07:00 ({by['poisson', 0.8][7]:.1%}), 17:00 ({by['poisson', 0.8][17]:.1%}), 09:00 "
              f"({by['poisson', 0.8][9]:.1%}) and 08:00 "
              f"({by['poisson', 0.8][8]:.1%}), and highest at 04:00 ({by['poisson', 0.8][4]:.0%})",
              f"is {disp['val']:.2f} on validation and {disp['test']:.2f} on test",
              f"mean 80% width ({coverage('poisson', 0.8)['mean_width']:.2f}) is under a third of the Bayesian width "
              f"({coverage('bayesian', 0.8)['mean_width']:.2f})",
              f"Poisson forecasts {saved('poisson')['point']:,.2f} with an 80% interval of [{saved('poisson')['lower80']:.0f}, "
              f"{saved('poisson')['upper80']:.0f}], and {saved('poisson')['actual']:.0f} rentals",
              f"nominal: {B[0.8]:.2%} at 80% and {B[0.95]:.2%} at 95%, similar on weekends ({wd('bayesian', 0.8, '0', 2)} / "
              f"{wd('bayesian', 0.95, '0', 2)}) and working days ({wd('bayesian', 0.8, '1', 2)} / {wd('bayesian', 0.95, '1', 2)})",
              f"({min(width[0.8]):.1f}–{max(width[0.8]):.1f} at 80%, {min(width[0.95]):.1f}–{max(width[0.95]):.1f} at 95%)",
              f"φᵀSφ ranges from {ba['var_coef'].min():.2f} to {ba['var_coef'].max():.2f} (median {ba['var_coef'].median():.2f})",
              f"reach {min(by['bayesian', 0.8][h] for h in night):.1%}".replace("%", "") + "–100% coverage at 80% and "
              + f"{min(by['bayesian', 0.95][h] for h in night):.1%}".replace("%", "") + "–100% at 95%",
              f"falls to {by['bayesian', 0.8][9]:.0%} at 09:00, {by['bayesian', 0.8][17]:.0%} at 17:00, {by['bayesian', 0.8][7]:.0%} at 07:00 and "
              f"{by['bayesian', 0.8][8]:.0%} at 08:00; 95% coverage to {by['bayesian', 0.95][17]:.0%} at 17:00 and {by['bayesian', 0.95][9]:.0%} at 09:00",
              f"shortfall is {(0.8 - B[0.8]) * 100:.1f} percentage points at 80% and {(0.95 - B[0.95]) * 100:.1f} at 95%",
              f"estimate {SIGMA2:,.2f} to {var['val']:,.2f} on validation ({var['val'] / SIGMA2:.2f}×) and {var['test']:,.2f} on test "
              f"({var['test'] / SIGMA2:.2f}×)")


def test_text_3_3_lasso():
    path = VALIDATION[VALIDATION["experiment"] == "lasso_path"]
    path = path.assign(a=path["p"].map(lambda p: float(p["alpha"]))).sort_values("a").set_index("a")
    assert path["val_mae"].is_monotonic_increasing and path["n_nonzero_coef"].is_monotonic_decreasing
    tol = CONFIG["lasso_zero_tolerance"]

    def zero(alpha):
        c = LASSO[(LASSO["alpha"] == alpha) & (LASSO["term"] == "coefficient")]
        return set(c.loc[c["coefficient"].abs() <= tol, "feature"])

    feats = PREP["feature_names"]
    assert zero(0.001) == {"hour=03", "weekday=4", "month=10", "previous_hour_hum__missing", "previous_hour_windspeed__missing"}
    assert {f for f in feats if f.startswith("weekday=")} | {"holiday", "workingday", "previous_24_hour_mean"} <= zero(0.5)
    assert len({f for f in feats if f.startswith("month=")} & zero(0.5)) == 11
    flags = {f"previous_hour_{k}__missing" for k in ("count", "temp", "hum", "windspeed")}
    assert flags <= zero(0.5)
    hours = {f for f in feats if f.startswith("hour=")}
    assert hours - zero(1.0) == {f"hour={h:02d}" for h in (6, 7, 8, 9, 16, 17, 19, 20)} and hours <= zero(5.0)
    assert {"previous_hour_temp", "previous_hour_windspeed"} <= zero(5.0)
    assert set(feats) - zero(10.0) == {"previous_hour_count", "previous_day_count", "previous_week_count"}
    drop = int(path.loc[0.001, "n_nonzero_coef"] - path.loc[0.1, "n_nonzero_coef"])
    c = lambda a, f: num(lasso(a, f), 2, True)                                     # noqa: E731
    assert_in("3", f"error rises from {path['val_mae'].iloc[0]:.2f} to {path['val_mae'].iloc[-1]:.2f} while the non-zero inputs fall from "
              f"{int(path['n_nonzero_coef'].iloc[0])} to {int(path['n_nonzero_coef'].iloc[-1])}",
              f"α = 0.1 removes {drop} more inputs for only {path.loc[0.1, 'val_mae'] - path.loc[0.001, 'val_mae']:+.2f} in MAE",
              f"within {val_mae('lasso') - val_mae('ridge'):.4f} of Ridge ({val_mae('ridge'):.4f})",
              f"at α = 10 ({path['val_mae'].iloc[-1]:.2f}) stays far below the baseline ({val_mae('baseline'):.2f})",
              f"previous_hour_count__missing ({c(0.001, 'previous_hour_count__missing')})",
              f"({c(0.1, 'previous_hour_count__missing')} and {c(0.1, 'previous_hour_temp__missing')})",
              f"previous_day_count grows from {c(0.001, 'previous_day_count')} to {c(5.0, 'previous_day_count')} and previous_week_count from "
              f"{c(0.001, 'previous_week_count')} to {c(5.0, 'previous_week_count')}, while previous_hour_count shrinks from "
              f"{c(0.001, 'previous_hour_count')} to {c(5.0, 'previous_hour_count')}",
              f"{PREP['stds']['previous_hour_count']:.2f} rentals/hour for previous_hour_count and {PREP['stds']['previous_hour_hum']:.4f} for "
              "previous_hour_hum",
              f"positive weights ({c(0.001, 'hour=08')}, {c(0.001, 'hour=17')}), hour=09 and hour=19 large negative ones "
              f"({c(0.001, 'hour=09')}, {c(0.001, 'hour=19')}), and previous_24_hour_mean a small negative one ({c(0.001, 'previous_24_hour_mean')})")


def test_text_3_4_history():
    h = CONFIG["history_experiment"]
    cal, full, diff = h["calendar_only"]["val_mae"], h["full"]["val_mae"], h["mae_calendar_only_minus_full"]
    rows = VALIDATION[VALIDATION["experiment"] == "history"]
    worst = rows[rows["input_set"] == "full"].sort_values("val_mae").iloc[-1]
    best = rows[rows["input_set"] == "calendar_only"]["val_mae"].min()
    assert len(rows) == 10 and best - worst["val_mae"] > 64
    assert_in("3", f"validation MAE from {cal:.2f} to {full:.2f}, by {diff:.2f} rentals/hour ({pct(-diff / cal, 1)})",
              f"({worst['val_mae']:.2f} at α = {worst['p']['alpha']:g}) beats the best calendar-only setting ({best:.2f})",
              f"Against the baseline ({val_mae('baseline'):.2f}), the calendar-only Ridge gains only {val_mae('baseline') - cal:.2f}; the other "
              f"{diff:.2f} of the {val_mae('baseline') - full:.2f} gap")


def test_text_3_5_distribution():
    d = COUNTS.assign(s=COUNTS["validation_proportion"] - COUNTS["train_proportion"]).set_index("bin")
    assert (d.loc[0:6, "s"] < 0).all() and (d.loc[7:20, "s"] > 0).all()
    tv = 0.5 * d["s"].abs().sum()
    assert tv == pytest.approx(d["tv"].iloc[0], rel=1e-12) and d.loc[7, "lower"] == pytest.approx(213.15)
    over = d.loc[20]
    assert_in("3", f"20 equal-width bins [a, b) of {d.loc[0, 'upper']:.2f} rentals from 0 to the training 99th percentile ({over['lower']:.0f})",
              f"TV = {tv:.4f}", f"against {d.loc[8:, 'train_proportion'].sum():.0%} in training",
              f"[0, 30.45) (from {d.loc[0, 'train_proportion']:.1%} to {d.loc[0, 'validation_proportion']:.1%})",
              f"(bins 2–4 together: {num(d.loc[2:4, 's'].sum() * 100, 1)} percentage points)",
              f"from {over['train_proportion']:.1%} of training hours ({over['train_count']:.0f}, the top 1% by construction) to "
              f"{over['validation_proportion']:.1%} of validation hours ({over['validation_count']:.0f}), about nine times as many")
    assert round(over["validation_proportion"] / over["train_proportion"]) == 9
    assert f"\\mathbf{{{tv:.4f}}}" in (ROOT / "reports" / CHAPTERS["3"]).read_text(encoding="utf-8")
    assert {f"{val_mae(m):.2f}" for m in ("ridge", "lasso", "bayesian")} == {"50.23"}


def test_text_3_6_errors_and_residuals():
    ridge = TEST[TEST["model"] == "ridge"]
    top = ridge.sort_values(["abs_error", "timestamp"], ascending=[False, True]).head(10)
    h, w = top["timestamp"].dt.hour, INPUTS.loc[top["timestamp"], "workingday"].to_numpy()
    assert (top["abs_error"] > 304).all() and top["abs_error"].min() / METRICS.loc["ridge", "mae"] > 6
    assert set(h) <= {8, 9, 16, 17, 18, 19} and w.sum() == 8
    weekend = top[w == 0]
    assert sorted(f"{t:%Y-%m-%d %H:%M %A}" for t in weekend["timestamp"]) == ["2012-09-08 16:00 Saturday", "2012-10-07 17:00 Sunday"]
    assert (weekend["signed_error"] < 0).all() and (top["signed_error"] < 0).sum() == 6
    e8, e17 = (top.loc[h == k, "signed_error"] for k in (8, 17))
    assert_in("3", f"at 08:00 three under-forecasts of {e8[e8 > 0].min():.0f}–{e8[e8 > 0].max():.0f} and one over-forecast of {-e8[e8 < 0].item():.0f}",
              f"at 17:00 one under-forecast of {e17[e17 > 0].item():.0f} and two over-forecasts of {-e17[e17 < 0].min():.0f} and {-e17[e17 < 0].max():.0f}")
    assert (e8 > 0).sum() == 3 and (e17 < 0).sum() == 2
    mean = lambda k: num(RESIDUALS.loc[k, "mean_residual"], 2, True)               # noqa: E731
    mae = lambda k: f"{ridge.loc[ridge['timestamp'].dt.hour == k, 'abs_error'].mean():.2f}"  # noqa: E731
    near = RESIDUALS.loc[[0, 1, 2, 3, 4, 13, 14], "mean_residual"].abs().max()
    assert near <= 5.2
    assert_in("3", f"The overall mean residual is small ({ridge['signed_error'].mean():+.2f})",
              f"07:00 ({mean(7)}), 08:00 ({mean(8)}), 17:00 ({mean(17)}), 16:00 ({mean(16)}) and 06:00 ({mean(6)}), with a smaller midday rise at "
              f"11:00 ({mean(11)}) and 12:00 ({mean(12)})",
              f"09:00 ({mean(9)}), 19:00 ({mean(19)}), 20:00 ({mean(20)}) and 18:00 ({mean(18)})",
              f"at 17:00 the mean is {mean(17)} but the MAE {mae(17)}; at 09:00 {mean(9)} against {mae(9)}; at 07:00 and 08:00 {mean(7)} and {mean(8)} "
              f"against {mae(7)} and {mae(8)}; at 18:00 {mean(18)} against {mae(18)}",
              f"peak at {base_mean(8, 1):.2f} (08:00) and {base_mean(17, 1):.2f} (17:00), while non-working days have only {base_mean(8, 0):.2f} at 08:00 "
              f"and {base_mean(17, 0):.2f} at 17:00 and peak at {base_mean(13, 0):.2f} at 13:00")
    assert BASELINE[BASELINE["workingday"] == 0].set_index("hour")["mean"].idxmax() == 13


def test_text_values_repeated_in_other_sections(hourly):
    """The same measured values quoted again elsewhere must agree with the source too."""
    ba, vba = TEST[TEST["model"] == "bayesian"], VAL[VAL["model"] == "bayesian"]
    width = [coverage("bayesian", 0.8, "hour", str(k))["mean_width"] for k in range(24)]
    i = INPUTS.loc[EXAMPLE]
    clipped = sorted({int((TEST[TEST["model"] == m]["raw_mean"] < 0).sum()) for m in ("ridge", "lasso", "bayesian")})
    assert_in("2b", f"almost the same at every hour ({min(width):.2f}–{max(width):.2f} at 80%)",
              f"observed: {i['previous_hour_count']:.0f} at 07:00, {i['previous_day_count']:.0f} a day earlier, {i['previous_week_count']:.0f} a week "
              f"earlier, a 24-hour mean of {i['previous_24_hour_mean']:.4f}, and the 07:00 weather (temp {i['previous_hour_temp']:g}, hum "
              f"{i['previous_hour_hum']:g}, wind speed {i['previous_hour_windspeed']:g})")
    assert_in("3", f"large positive weight ({num(lasso(0.001, 'previous_hour_count'), 2, True)})",
              f"Baseline and calendar-only Ridge ({val_mae('baseline'):.2f} and {CONFIG['history_experiment']['calendar_only']['val_mae']:.2f})",
              f"at 243.6 or more and {COUNTS['validation_proportion'].iloc[-1]:.1%} above the training 99th percentile",
              f"residual variance at {np.var(vba['actual'] - vba['raw_mean']) / SIGMA2:.2f}× the training σ²",
              f"past its training range (validation MAE {val_mae('poisson'):.2f})", f"Ridge's test MAE ({METRICS.loc['ridge', 'mae']:.2f})",
              f"does not split the {CONFIG['history_experiment']['mae_calendar_only_minus_full']:.2f} between them")
    assert (ba["var_noise"] == SIGMA2).all()
    c = INPUTS.loc["2012-10-02 08:00"]
    assert_in("4", f"clipping at zero on {clipped[0]}–{clipped[-1]} test hours",
              f"temp {c['previous_hour_temp']:g}, hum {c['previous_hour_hum']:g} and windspeed {c['previous_hour_windspeed']:g}. Humidity alone",
              f"week-before count ({num(COEF['ridge', 'previous_week_count'], 2, True)}) more than the day-before count "
              f"({num(COEF['ridge', 'previous_day_count'], 2, True)})",
              f"a date with {24 - int((hourly.index.normalize() == pd.Timestamp('2012-10-29')).sum())} missing hours (2012-10-29)")


def test_text_4_1_cases(raw_file):
    at = lambda s: raw_file.loc[pd.Timestamp(s)]                                   # noqa: E731
    day = raw_file.loc["2012-10-02 06:00":"2012-10-02 11:00"]
    assert (day["weathersit"] == 3).all() and at("2012-10-02 05:00")["weathersit"] != 3 and at("2012-10-02 12:00")["weathersit"] != 3
    train = raw_file.loc[: CONFIG["periods"]["train"]["end"]]
    share = (train["hum"] >= 0.83).mean()
    i = INPUTS.loc["2012-10-02 08:00"]
    coef = lambda f: num(COEF["ridge", f], 2, True)                                # noqa: E731
    res = lambda k: num(RESIDUALS.loc[k, "mean_residual"], 2, True)                # noqa: E731
    ridge = TEST[TEST["model"] == "ridge"]
    cnt = lambda s: f"{at(s)['cnt']:.0f}"                                          # noqa: E731
    assert_in("4", f"{cnt('2012-10-01 08:00')} rentals at 08:00 the day before and {cnt('2012-09-25 08:00')} a week before, and {cnt('2012-10-02 07:00')} at "
              f"07:00, above the training mean for 07:00 on working days ({base_mean(7, 1):.2f},",
              f"The mean of the previous 24 hours was {i['previous_24_hour_mean']:.2f}",
              f"{cnt('2012-10-02 06:00')} at 06:00, {cnt('2012-10-02 07:00')} at 07:00, {cnt('2012-10-02 08:00')} at 08:00 and {cnt('2012-10-02 09:00')} at 09:00",
              f"{share:.2%} of training hours have hum ≥ 0.83",
              f"(2012-10-03 08:00) had hum {at('2012-10-03 08:00')['hum']:g}, weathersit = {at('2012-10-03 08:00')['weathersit']:.0f} and "
              f"{cnt('2012-10-03 08:00')} rentals",
              f"under-forecast of {RESIDUALS.loc[8, 'mean_residual']:.2f}",
              f"day-before count ({coef('previous_day_count')} per standard deviation), the week-before count ({coef('previous_week_count')}) and the 08:00 "
              f"indicator ({coef('hour=08')})",
              f"from 16:00 ({cnt('2012-09-25 16:00')}) to 17:00 ({cnt('2012-09-25 17:00')}), matching the previous day's 17:00 ({cnt('2012-09-24 17:00')}, "
              f"weathersit = {at('2012-09-24 17:00')['weathersit']:.0f})",
              f"At 16:00 the weather was weathersit = {at('2012-09-25 16:00')['weathersit']:.0f}, temp {at('2012-09-25 16:00')['temp']:g}, hum "
              f"{at('2012-09-25 16:00')['hum']:g} and windspeed {at('2012-09-25 16:00')['windspeed']:g}",
              f"The week-before count was only {cnt('2012-09-18 17:00')}",
              f"(2012-09-18 17:00) had weathersit = {at('2012-09-18 17:00')['weathersit']:.0f} and hum {at('2012-09-18 17:00')['hum']:g}",
              f"17:00 ({res(17)}; hourly MAE {ridge.loc[ridge['timestamp'].dt.hour == 17, 'abs_error'].mean():.2f}, Section 3.6)",
              f"the 17:00 weight ({coef('hour=17')})",
              f"from {base_mean(16, 1):.2f} at 16:00 to {base_mean(17, 1):.2f} at 17:00, while on other days it falls from {base_mean(16, 0):.2f} to "
              f"{base_mean(17, 0):.2f}",
              f"weathersit = {at('2012-10-09 07:00')['weathersit']:.0f} and {cnt('2012-10-09 07:00')} rentals "
              f"({at('2012-10-09 07:00')['cnt'] - at('2012-10-02 07:00')['cnt']:.0f} more than a week before), temp {at('2012-10-09 07:00')['temp']:g}, hum "
              f"{at('2012-10-09 07:00')['hum']:g} and windspeed {at('2012-10-09 07:00')['windspeed']:g}; at 08:00 demand reached {cnt('2012-10-09 08:00')} "
              f"(weathersit = {at('2012-10-09 08:00')['weathersit']:.0f})",
              f"2012-10-08 08:00 ({cnt('2012-10-08 08:00')} rentals), is marked holiday = {at('2012-10-08 08:00')['holiday']:.0f}, workingday = "
              f"{at('2012-10-08 08:00')['workingday']:.0f}",
              f"Case 1 itself ({cnt('2012-10-02 08:00')} rentals, weathersit = {at('2012-10-02 08:00')['weathersit']:.0f})",
              f"its day-before hour is a Sunday ({cnt('2012-09-09 08:00')} rentals) and its week-before hour a holiday Monday ({cnt('2012-09-03 08:00')})")
    assert at("2012-09-03 08:00")["holiday"] == 1 and pd.Timestamp("2012-09-09").day_name() == "Sunday"
    for stamp, word in (("2012-10-02 08:00", "over"), ("2012-09-25 17:00", "under"), ("2012-10-09 08:00", "under")):
        r = saved("ridge", stamp)
        assert (r["signed_error"] < 0) == (word == "over")
        assert_in("4", f"{stamp} — {word}-forecast by {r['abs_error']:.0f} (actual {r['actual']:.0f}, forecast {r['point']:.2f})")


def test_text_4_2_failure_modes_and_4_3():
    res = lambda k: num(RESIDUALS.loc[k, "mean_residual"], 2, True)                # noqa: E731
    v = VAL[VAL["model"] == "ridge"]
    vh = v.groupby(v["timestamp"].dt.hour)["signed_error"].agg(["mean", "size"])
    val = lambda k: num(vh.loc[k, "mean"], 2, True)                                # noqa: E731
    assert set(vh["size"]) == {92}
    po, ba = TEST[TEST["model"] == "poisson"], TEST[TEST["model"] == "bayesian"]
    vba, vpo = VAL[VAL["model"] == "bayesian"], VAL[VAL["model"] == "poisson"]
    disp = [float(np.mean((g["actual"] - g["raw_mean"]) ** 2 / g["raw_mean"])) for g in (vpo, po)]
    var = [float(np.var(g["actual"] - g["raw_mean"])) for g in (vba, ba)]
    cover = [((vba[f"lower{k}"] <= vba["actual"]) & (vba["actual"] <= vba[f"upper{k}"])).mean() for k in (80, 95)]
    width = [coverage("bayesian", 0.8, "hour", str(k))["mean_width"] for k in range(24)]
    hour = lambda k: coverage("bayesian", 0.8, "hour", str(k))["coverage"]         # noqa: E731
    P = [coverage("poisson", k)["coverage"] for k in (0.8, 0.95)]
    n80, n95 = int((ba["lower80"] < 0).sum()), int((ba["lower95"] < 0).sum())
    night = min(hour(k) for k in range(6))
    assert_in("4", f"07:00 ({res(7)}), 08:00 ({res(8)}) and 17:00 ({res(17)}), then over-forecasts at 09:00 ({res(9)}), 18:00 ({res(18)}) and 19:00 ({res(19)})",
              f"(92 hours per clock hour): {val(7)} at 07:00, {val(8)} at 08:00, {val(9)} at 09:00, {val(17)} at 17:00 and {val(19)} at 19:00, with 18:00 "
              f"near zero ({val(18)})",
              f"({METRICS.loc['poisson', 'rmse']:.2f} vs {METRICS.loc['baseline', 'rmse']:.2f}), with {int((po['raw_mean'] > 1000).sum())} test forecasts above "
              f"1,000, up to {po['raw_mean'].max():,.2f}",
              f"log-probability is {METRICS.loc['poisson', 'poisson_nll']:.2f} nats/hour, and its 80% and 95% intervals cover only {P[0]:.2%} and {P[1]:.2%} of test hours",
              f"MAE {val_mae('poisson'):.2f} (Ridge {val_mae('ridge'):.2f}) and Pearson dispersion {disp[0]:.2f} ({disp[1]:.2f} on test)",
              f"(σ² = {SIGMA2:,.2f}), which is over 97% of the predictive variance on every test hour (largest coefficient share "
              f"{(ba['var_coef'] / ba['var_total']).max():.2%},",
              f"stays between {min(width):.2f} and {max(width):.2f} rentals all day",
              f"cover {night * 100:.1f}–100% of overnight hours (00:00–05:00) but only {hour(9):.2%} at 09:00 and {hour(17):.2%} at 17:00, and {n80} test hours",
              f"the residual variance is {var[0]:,.2f}, {var[0] / SIGMA2:.2f} times σ² ({var[1]:,.2f}, {var[1] / SIGMA2:.2f} times, on test), and the 80% and "
              f"95% intervals cover {cover[0]:.2%} and {cover[1]:.2%} of validation hours",
              f"({n80} test hours at 80%, {n95:,} at 95%)",
              f"Pearson statistic is {disp[0]:.2f} on validation and {disp[1]:.2f} on test, and test coverage is {P[0]:.2%} / {P[1]:.2%}",
              f"(training σ² {SIGMA2:,.2f} against a test residual variance of {var[1]:,.2f})",
              f"current Poisson (validation MAE {val_mae('poisson'):.2f})", f"current Bayesian model (validation MAE {val_mae('bayesian'):.2f})",
              f"frozen Ridge (validation MAE {val_mae('ridge'):.2f})")
    assert max(hour(k) for k in range(6)) == 1.0


def test_revision_diagnostics_tables_match_report():
    """Verify Table 2.5b (original vs revised Bayesian run) and Table 4.2 (Poisson log(1+count) validation check)."""
    spec = importlib.util.spec_from_file_location("revision_diagnostics", ROOT / "scripts" / "revision_diagnostics.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    res = script.run_diagnostics()

    orig, rev = res["bayesian"]
    assert table("2b", "Bayesian 95% intervals (test, 3,632 h)") == [
        ["Original rule (alpha=0.001, σ² = 0.5 × base)", f"{orig['covered_95']:,} / {orig['n']:,}",
         f"{orig['coverage_95']:.2%}", f"{orig['width_95']:.2f}", "Original test run"],
        ["Revised rule (alpha=0.0001, σ² = base)", f"{rev['covered_95']:,} / {rev['n']:,}",
         f"{rev['coverage_95']:.2%}", f"{rev['width_95']:.2f}", "Exploratory (revised run)"],
    ]

    p_orig, p_log = res["poisson_log"]
    assert table("4", "Validation comparison (2,208 h, α = 10⁻⁵)") == [
        ["Original counts", f"{p_orig['mae']:.2f} rentals", f"{p_orig['pearson']:.2f}", f"{p_orig['coverage_95']:.2%}"],
        ["log(1 + count) on 1 h, 24 h, 168 h lags", f"{p_log['mae']:.2f} rentals",
         f"{p_log['pearson']:.2f}", f"{p_log['coverage_95']:.2%}"],
    ]

    w = res["poisson_w18"]
    assert_in("3", f"across the {w['n']} validation hours, Poisson predicts an average of {w['pred_mean']:,.2f} rentals "
              f"against an actual mean of {w['actual_mean']:.2f}")
    assert_in("4", f"working-day 18:00 validation mean forecast {w['pred_mean']:,.2f} vs actual {w['actual_mean']:.2f}")
    pm = {r["model"]: r for r in res["point_mae"]}
    assert_in("2b",
              f"Ridge (α = 0.1 → 0.01) moved from {pm['ridge']['orig_test_mae']:.4f} to {pm['ridge']['rev_test_mae']:.4f}",
              f"Lasso (0.01 → 0.001) from {pm['lasso']['orig_test_mae']:.4f} to {pm['lasso']['rev_test_mae']:.4f}",
              f"Poisson (10⁻⁴ → 10⁻⁵, exact Newton solver) from {pm['poisson']['orig_test_mae']:.4f} to {pm['poisson']['rev_test_mae']:.4f}",
              f"Bayesian (0.001, 0.5σ² → 0.0001, σ²) from {pm['bayesian']['orig_test_mae']:.4f} to {pm['bayesian']['rev_test_mae']:.4f}")
