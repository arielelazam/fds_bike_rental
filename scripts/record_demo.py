"""Record the screen recording of PDF p.25 §3: the submitted app, running with its saved models and results.

The script starts `streamlit run app.py`, operates the real app in Chrome (real mouse and clicks, real time, no cuts
inside the app) and records what Chrome draws. It adds a visible cursor, and captions in a bar BELOW the app picture,
so nothing of the app is covered. It adds three cards: opening, the downloaded CSV file as text, closing.

Every number in a caption comes from `artifacts/` (CSV read with float_precision="round_trip"), and the script checks
that the app shows the same value before it continues. A missing value, a warning or an error on screen stops the
recording, so a finished video means that every check passed. The checks are listed in `<out>/record_log.json`.

Not part of the app or the pipeline. It needs Chrome, ffmpeg and a separate environment:

    py -3.13 -m venv .venv_record
    .venv_record\\Scripts\\python -m pip install playwright==1.65.2 pandas==2.2.3 numpy==2.1.3
    .venv_record\\Scripts\\python scripts/record_demo.py --out recording_out

`.venv` (README) must exist and data/raw/hour.csv must be there: the app itself runs in `.venv`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import html
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from playwright.async_api import async_playwright

VIDEO_W, VIDEO_H, APP_H = 1920, 1080, 960   # the app picture is 1920x960, the caption bar below it 1920x120
SCALE = 1.1                                 # browser zoom 110%, so the text is readable in a 1080p video
T = pd.Timestamp("2012-08-01 08:00")        # the worked replay of PDF p.15
WEEK = ("2012-08-01", "2012-08-07")

CURSOR_JS = """
addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none';
  c.innerHTML = '<svg width="30" height="30" viewBox="0 0 24 24"><path d="M3 2l7 19 2.6-7.4L20 11z" fill="#111" ' +
                'stroke="#fff" stroke-width="1.6"/></svg>';
  document.documentElement.appendChild(c);
  addEventListener('mousemove', e => { c.style.transform = `translate(${e.clientX - 3}px,${e.clientY - 2}px)`; }, true);
  addEventListener('mousedown', e => {
    const r = document.createElement('div');
    r.style.cssText = `position:fixed;left:${e.clientX - 22}px;top:${e.clientY - 22}px;width:44px;height:44px;` +
      'border-radius:50%;border:4px solid #ff8c00;z-index:2147483646;pointer-events:none;';
    document.documentElement.appendChild(r);
    r.animate([{transform:'scale(.3)',opacity:1},{transform:'scale(1.1)',opacity:0}], {duration:600}).onfinish =
      () => r.remove();
  }, true);
});
"""

# The visible cells of an st.dataframe: the grid keeps them as an accessibility table inside its canvas.
GRID_JS = """
el => [...el.querySelectorAll('canvas table tr')].map(r => [...r.children].map(c => c.textContent.trim()))
"""


class Mismatch(AssertionError):
    """The screen does not show the saved value, or shows a warning or an error."""


def expected_values(repo: Path) -> dict:
    """All numbers of the captions, from the saved files."""
    art = repo / "artifacts"

    def read(name, **kw):
        return pd.read_csv(art / name, float_precision="round_trip", **kw)

    pred = read("predictions.csv", parse_dates=["timestamp"])
    test = pred[pred["period"] == "test"]
    at = test[test["timestamp"] == T].set_index("model")
    config = json.loads((art / "config.json").read_text(encoding="utf-8"))
    ridge = test[test["model"] == config["default_model"]].copy()
    ridge["abs"] = ridge["signed_error"].abs()
    worst = ridge.sort_values(["abs", "timestamp"], ascending=[False, True]).iloc[0]
    inputs = read("inputs.csv", parse_dates=["timestamp"]).set_index("timestamp")
    val = read("validation_results.csv")
    val = val[(val["experiment"] == "model_selection") & val["selected"].astype(bool)].set_index("model")["val_mae"]
    cov = read("metrics_coverage.csv")
    cov = cov[(cov["group_type"] == "all")].set_index(["model", "level"])
    week = ridge[(ridge["timestamp"] >= WEEK[0]) & (ridge["timestamp"] < pd.Timestamp(WEEK[1]) + pd.Timedelta(days=1))]
    return {"at": at, "worst": worst, "inputs": inputs, "val": val, "cov": cov, "week": week, "config": config,
            "metrics": read("metrics.csv").set_index("model"), "pred_columns": list(pred.columns)}


def ass_time(s: float) -> str:
    cs = round(s * 100)
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


class Recorder:
    def __init__(self, page, cdp, out: Path, card_page):
        self.page, self.cdp, self.out, self.card_page = page, cdp, out, card_page
        self.frames: list[tuple[float, Path]] = []
        self.captions: list[list] = []      # [start, end, tag, text]
        self.log: list[dict] = []
        self.console_errors: list[str] = []
        self.in_card = False
        self.last_app_frame: Path | None = None
        self.mouse = (900.0, 500.0)
        self.tag = ""

    # -- frames -------------------------------------------------------------------------------------------
    async def start(self):
        self.t0 = time.time()
        self.cdp.on("Page.screencastFrame", lambda ev: asyncio.ensure_future(self._frame(ev)))
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95})

    async def _frame(self, ev):
        path = self.out / "frames" / f"{len(self.frames):06d}_{int(ev['sessionId'])}.jpg"
        path.write_bytes(base64.b64decode(ev["data"]))
        self.last_app_frame = path
        if not self.in_card:
            self.frames.append((ev["metadata"]["timestamp"], path))
        await self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

    async def card(self, name: str, body: str, seconds: float):
        path = self.out / "frames" / f"card_{name}.jpg"
        await self.card_page.set_content(
            "<style>body{margin:0;width:1920px;height:960px;box-sizing:border-box;padding:80px 110px;background:#f4f6fa;"
            "font-family:'Segoe UI',Arial;color:#1c2333}h1{font-size:60px;margin:0 0 26px}p,li{font-size:32px;"
            "line-height:1.5;margin:10px 0}code,pre{font-family:Consolas,monospace}pre{font-size:17.5px;background:#fff;"
            "border:1px solid #ccd3e0;padding:22px;line-height:1.75}small{font-size:25px;color:#55607a}</style>" + body)
        await self.card_page.screenshot(path=path, type="jpeg", quality=95)
        self.in_card = True
        self.frames.append((time.time(), path))
        await asyncio.sleep(seconds)

    async def end_card(self):
        self.in_card = False
        if self.last_app_frame is not None:
            self.frames.append((time.time(), self.last_app_frame))

    # -- captions and pace --------------------------------------------------------------------------------
    def say(self, text: str):
        now = time.time()
        if self.captions:
            self.captions[-1][1] = now
        # a number stays on the line of the word before it
        text = re.sub(r" (?=[−+\[]?\d)", " ", text).replace("−log ", "−log ")
        self.captions.append([now, now, self.tag, text])

    async def hold(self, seconds: float):
        await asyncio.sleep(seconds)

    # -- mouse --------------------------------------------------------------------------------------------
    async def move(self, x: float, y: float, seconds: float = 0.7):
        x0, y0 = self.mouse
        start = time.time()
        while (k := min((time.time() - start) / seconds, 1)) < 1:
            e = k * k * (3 - 2 * k)
            await self.page.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e)
            await asyncio.sleep(0.015)
        await self.page.mouse.move(x, y)
        self.mouse = (x, y)

    async def point_at(self, locator, dx: float | None = None, dy: float | None = None):
        box = await locator.bounding_box()
        await self.move(box["x"] + (box["width"] / 2 if dx is None else dx),
                        box["y"] + (box["height"] / 2 if dy is None else dy))

    async def click(self, locator, dx: float | None = None, dy: float | None = None):
        await self.point_at(locator, dx, dy)
        await self.hold(0.25)
        hit = await locator.evaluate("(el, p) => el.contains(document.elementFromPoint(p[0], p[1]))", list(self.mouse))
        if not hit:
            raise Mismatch(f"the click at {self.mouse} would miss {locator}")
        await self.page.mouse.down()
        await self.page.mouse.up()

    async def scroll_to(self, locator, top: float):
        """Scroll the app smoothly until `locator` is `top` CSS pixels below the top of the window."""
        await locator.evaluate(
            """async (el, top) => {
                const m = document.querySelector('[data-testid=stMain]');
                const from = m.scrollTop;
                const to = Math.max(0, Math.min(from + el.getBoundingClientRect().top - top,
                                                m.scrollHeight - m.clientHeight));
                const t0 = performance.now(), ms = 1100;
                await new Promise(done => { const step = now => {
                    const k = Math.min((now - t0) / ms, 1), e = k * k * (3 - 2 * k);
                    m.scrollTop = from + (to - from) * e;
                    k < 1 ? requestAnimationFrame(step) : done(); }; requestAnimationFrame(step); });
            }""", top)

    async def scroll_grid(self, locator, top: float = 0, left: float = 0):
        await locator.evaluate("""(el, p) => el.querySelector('.dvn-scroller').scrollTo(
            {top: p.top, left: p.left, behavior: 'smooth'})""", {"top": top, "left": left})
        await self.hold(1.0)

    # -- checks -------------------------------------------------------------------------------------------
    def check(self, what: str, shown, expected):
        self.log.append({"check": what, "shown": shown, "expected": expected, "t": round(time.time() - self.t0, 1)})
        if shown != expected:
            raise Mismatch(f"{what}: the screen shows {shown!r}, the saved value is {expected!r}")

    async def settled(self):
        """Wait until Streamlit finished its run, then require a screen without errors or warnings."""
        await self.hold(0.3)
        await self.page.wait_for_function("!document.querySelector('[data-testid=stStatusWidget]')", timeout=60000)
        await self.hold(0.3)
        self.check("exceptions on screen", await self.page.locator("[data-testid=stException]").count(), 0)
        alerts = [a.strip() for a in await self.page.locator("[data-testid=stAlert]").all_inner_texts()]
        allowed = "Prediction intervals: Unavailable. This model has no predictive distribution."
        self.check("alerts on screen other than 'intervals unavailable'", [a for a in alerts if a != allowed], [])

    async def metric(self, label: str) -> str:
        box = self.page.locator("[data-testid=stMetric]").filter(has_text=label).filter(visible=True)
        return (await box.locator("[data-testid=stMetricValue]").inner_text()).strip()

    async def check_metric(self, label: str, expected: str):
        self.check(f"metric '{label}'", await self.metric(label), expected)

    async def grid(self, locator) -> list[list[str]]:
        return await locator.evaluate(GRID_JS)

    async def check_row(self, locator, expected: list):
        """A row of the grid must contain these cells, in this order (other cells may stand between them).
        The grid keeps unrounded numbers, so a number is compared with the saved value itself (1e-9)."""
        def same(cell: str, want) -> bool:
            if isinstance(want, str):
                return cell == want
            try:
                return abs(float(cell) - float(want)) <= 1e-9
            except ValueError:
                return False

        rows = await self.grid(locator)
        for row in rows:
            it = iter(row)
            if all(any(same(c, w) for c in it) for w in expected):
                self.check("table row", row, row)
                return
        raise Mismatch(f"no row with {expected} in {rows}")


def grid_after(page, heading: str):
    """The first visible table below a heading."""
    return page.locator(f"xpath=//*[contains(text(), '{heading}')]/following::div[@data-testid='stDataFrame'][1]").first


async def run_demo(r: Recorder, v: dict, commit: str, downloads: Path):
    page = r.page
    side = page.locator("[data-testid=stSidebar]")
    at, worst, inp, week = v["at"], v["worst"], v["inputs"], v["week"]
    ridge, bayes = at.loc["ridge"], at.loc["bayesian"]
    if v["config"]["default_model"] != "ridge":
        raise Mismatch("the captions are written for Ridge as the default model")

    # -- opening ------------------------------------------------------------------------------------------
    r.tag = "Opening"
    r.say("The submitted Streamlit app, running with its saved models and results. It never retrains.")
    await r.card("opening", f"""<h1>Bike-Rental Forecast Dashboard</h1>
        <p>Started with <code>streamlit run app.py</code> from commit <code>{commit}</code></p>
        <p>The recording shows, in this order (assignment p. 25 §3):</p>
        <ol><li>a forecast and the revealed count</li><li>the input / source-time table</li><li>the model comparison</li>
        <li>a CSV download</li><li>one error inspection</li></ol>
        <p><small>A script operates the real app in a browser, in real time: scripts/record_demo.py. The app picture is
        not edited; the cursor, the captions and three cards were added. There is no sound.</small></p>""", 7)
    await r.end_card()
    await r.settled()
    r.say("Four screens. The sidebar lists the saved files that the app found.")
    expander = side.locator("[data-testid=stExpander] summary")
    await r.click(expander)
    await r.hold(1.0)
    status = await side.inner_text()
    r.check("saved files all found", ("❌" in status, "frozen (written by the pipeline)" in status), (False, True))
    await r.hold(3.0)
    await r.click(expander)

    # -- 1: forecast --------------------------------------------------------------------------------------
    r.tag = "1 · Forecast"
    r.say("Forecast one hour: choose 1 August 2012, 08:00–08:59, and the default model, Ridge regression.")
    await r.click(side.locator("label", has_text="Forecast one hour"))
    await page.get_by_role("button", name="Forecast", exact=True).wait_for()
    await r.settled()
    day = page.locator("[data-testid=stDateInput]")
    await r.click(day.locator("input"))
    await r.hold(1.2)
    await r.click(page.locator("[data-baseweb=calendar] [role=gridcell][aria-label*='August 1st 2012']"))
    await r.settled()
    selects = page.locator("[data-testid=stSelectbox]")
    await r.click(selects.filter(has_text="Hour").locator("[data-baseweb=select]"))
    await r.hold(1.2)
    await r.point_at(page.get_by_role("option", name="04:00–04:59"))
    await page.mouse.wheel(0, 160)       # 08:00 is below the visible part of the list
    await r.hold(0.8)
    await r.click(page.get_by_role("option", name="08:00–08:59"))
    await r.settled()
    await r.point_at(selects.filter(has_text="Model").locator("[data-baseweb=select]"))
    r.check("date, hour, model chosen",
            [await day.locator("input").input_value(),
             *[(await selects.filter(has_text=n).locator("[data-baseweb=select]").inner_text()).strip()
               for n in ("Hour", "Model")]],
            ["2012/08/01", "08:00–08:59", "Ridge regression"])
    r.check("nothing shown before Forecast", await page.locator("[data-testid=stMetric]").count(), 0)
    await r.hold(1.0)
    await r.click(page.get_by_role("button", name="Forecast", exact=True))
    point = page.locator("[data-testid=stMetric]").first
    await point.wait_for()
    await r.settled()
    r.say(f"Ridge forecasts {ridge['point']:.2f} rentals. It has no predictive distribution, so its prediction "
          "intervals are marked Unavailable.")
    await r.check_metric("Point forecast", f"{ridge['point']:.2f}")
    await r.check_metric("Raw model mean", f"{ridge['raw_mean']:.4f}")
    r.check("recorded count not shown yet", await page.get_by_text("Recorded count").count(), 0)
    await r.point_at(point, dx=170)
    await r.hold(4.0)
    await r.point_at(page.locator("[data-testid=stAlert]"), dx=250)
    await r.hold(3.0)

    # -- 2: inputs and source times -----------------------------------------------------------------------
    r.tag = "2 · Inputs and source times"
    r.say("Every input is listed with its source. Calendar inputs describe the target hour and are known in advance.")
    table = grid_after(page, "Inputs used")
    await r.scroll_to(page.get_by_text("Inputs used", exact=True), 90)
    await r.settled()
    await r.check_row(table, ["Hour of day", "hour", "08", "calendar of the target hour", "No"])
    await r.point_at(table, dx=860, dy=90)
    await r.hold(4.5)
    i = inp.loc[T]
    r.say(f"Counts: {i['previous_hour_count']:.0f} one hour earlier (07:00), {i['previous_day_count']:.0f} a day earlier, "
          f"{i['previous_week_count']:.0f} a week earlier. The weather is that of 07:00. The count and weather of 08:00 "
          "itself are not read.")
    await r.scroll_grid(table, top=400)
    for name in ("previous_hour_count", "previous_day_count", "previous_week_count", "previous_hour_temp",
                 "previous_hour_hum", "previous_hour_windspeed"):
        shown = f"{float(i[name]):.4f}".rstrip("0").rstrip(".")
        await r.check_row(table, [name, shown, str(i[f"{name}__source"]), "No"])
    box = await table.bounding_box()
    for y in (200, 235, 270, 340):
        await r.move(box["x"] + 860, box["y"] + y, 0.6)
        await r.hold(1.7)
    agree = page.get_by_text("Agrees with the saved forecast in")
    r.say("The forecast computed now agrees with the saved one in predictions.csv "
          f"(tolerance {v['config']['prediction_tolerance']:g}).")
    r.check("runtime forecast agrees with predictions.csv", await agree.count(), 1)
    await r.point_at(agree, dx=420)
    await r.hold(5.0)

    # -- reveal -------------------------------------------------------------------------------------------
    r.tag = "1 · Revealed count"
    r.say("Until now the recorded count was not shown. Reveal actual count:")
    await r.scroll_to(page.get_by_role("heading", name="Forecast one hour"), 120)
    await r.click(page.get_by_role("button", name="Reveal actual count"))
    revealed = page.locator("[data-testid=stMetric]").filter(has_text="Recorded count")
    await revealed.wait_for()
    await r.settled()
    await r.scroll_to(revealed, 500)
    r.say(f"Recorded count: {ridge['actual']:.0f}. Signed error (actual − forecast): {ridge['signed_error']:+.2f}, so Ridge "
          "under-forecast this hour.")
    await r.check_metric("Recorded count", f"{ridge['actual']:,.0f}")
    await r.check_metric("Signed error", f"{ridge['signed_error']:+.2f}")
    await r.check_metric("Absolute error", f"{ridge['abs_error']:.2f}")
    await r.point_at(revealed, dx=170)
    await r.hold(6.0)

    # -- model switch -------------------------------------------------------------------------------------
    r.tag = "1 · Change the model"
    r.say("Changing the model clears the previous forecast and the revealed count.")
    await r.scroll_to(page.get_by_role("heading", name="Forecast one hour"), 120)
    await r.click(selects.filter(has_text="Model").locator("[data-baseweb=select]"))
    await r.hold(1.0)
    await r.click(page.get_by_role("option", name="Bayesian linear regression"))
    await r.hold(0.6)
    await r.settled()
    r.check("cleared: metrics on screen", await page.locator("[data-testid=stMetric]").count(), 0)
    r.check("cleared: Reveal disabled", await page.get_by_role("button", name="Reveal actual count").is_disabled(), True)
    await r.point_at(page.get_by_role("button", name="Reveal actual count"))
    await r.hold(3.0)
    await r.click(page.get_by_role("button", name="Forecast", exact=True))
    await point.wait_for()
    await r.settled()
    r.say(f"Bayesian linear regression: {bayes['point']:.2f}, with central intervals 80% [{bayes['lower80']:.2f}, "
          f"{bayes['upper80']:.2f}] and 95% [{bayes['lower95']:.2f}, {bayes['upper95']:.2f}].")
    await r.check_metric("Point forecast", f"{bayes['point']:.2f}")
    intervals = page.locator("[data-testid=stDataFrame]").first
    await r.check_row(intervals, ["80%", bayes["lower80"], bayes["upper80"]])
    await r.check_row(intervals, ["95%", bayes["lower95"], bayes["upper95"]])
    await r.point_at(intervals, dx=240, dy=55)
    await r.hold(6.5)
    r.say(f"Predictive variance: noise {bayes['var_noise']:.2f} + coefficient uncertainty {bayes['var_coef']:.2f} = total "
          f"{bayes['var_total']:.2f}.")
    await r.check_metric("Observation-noise variance", f"{bayes['var_noise']:.2f}")
    await r.check_metric("Coefficient-uncertainty variance", f"{bayes['var_coef']:.2f}")
    await r.check_metric("Total predictive variance", f"{bayes['var_total']:.2f}")
    await r.point_at(page.locator("[data-testid=stMetric]").filter(has_text="Total predictive"), dx=170)
    await r.hold(4.5)

    # -- 3: model comparison ------------------------------------------------------------------------------
    r.tag = "3 · Compare models"
    val, m = v["val"], v["metrics"]
    short = {"baseline": "baseline", "ridge": "Ridge", "lasso": "Lasso", "poisson": "Poisson", "bayesian": "Bayesian"}
    ranked = ", ".join(f"{short[k]} {val[k]:.4f}" for k in val.sort_values(kind="stable").index)   # the Rank column's order
    r.say(f"The default was chosen on validation only. Validation MAE, lowest first: {ranked}.")
    await r.scroll_to(page.get_by_role("heading", name="Forecast one hour"), 120)
    await r.click(side.locator("label", has_text="Compare models"))
    await page.get_by_role("heading", name="Compare models").wait_for()
    await r.settled()
    await r.scroll_to(page.get_by_role("heading", name="Compare models"), 130)
    await r.hold(0.8)
    left, right = page.locator("[data-testid=stDataFrame]").nth(0), page.locator("[data-testid=stDataFrame]").nth(1)
    labels = {"baseline": "Seasonal baseline", "ridge": "Ridge regression", "lasso": "Lasso regression",
              "poisson": "Poisson count forecast", "bayesian": "Bayesian linear regression"}
    for model, label in labels.items():
        await r.check_row(left, [label, val[model]])
        await r.check_row(right, [label, m.loc[model, "mae"], m.loc[model, "rmse"], m.loc[model, "n_hours"]])
    box = await left.bounding_box()
    await r.point_at(left, dx=box["width"] - 40, dy=90)    # the empty end of Ridge's Default cell, beside "★ default"
    await r.hold(3.5)
    await r.check_row(left, [1, "★ default"])
    await r.hold(2.5)
    maes = {f"{m.loc[k, 'mae']:.2f}" for k in ("ridge", "lasso", "bayesian")}
    if len(maes) != 1:
        raise Mismatch(f"the caption says Ridge, Lasso and Bayesian have one rounded test MAE, saved: {maes}")
    r.say(f"Full test period, the same {m.loc['ridge', 'n_hours']:,} hours for every model. MAE: baseline "
          f"{m.loc['baseline', 'mae']:.2f}; Ridge, Lasso and Bayesian {maes.pop()} each; Poisson {m.loc['poisson', 'mae']:.2f}.")
    await r.scroll_to(right, 220)
    await r.point_at(right, dx=350, dy=110)
    await r.hold(7.5)
    r.say(f"Poisson probability score on the test period: mean −log P(Y = y | μ) = {m.loc['poisson', 'poisson_nll']:.4f}. "
          "It is shown for the Poisson model only.")
    nll = page.locator("[data-testid=stMetric]").filter(has_text="log P")
    await r.scroll_to(page.get_by_role("heading", name="2 · Poisson probability score"), 120)
    await r.check_metric("log P", f"{m.loc['poisson', 'poisson_nll']:.4f}")
    await r.point_at(nll, dx=170)
    await r.hold(6.0)
    r.say("Actual vs predicted: recorded counts and Ridge forecasts in the first test week, 1–7 August 2012.")
    await r.scroll_to(page.get_by_role("heading", name="3 · Actual vs predicted"), 80)
    await page.locator(".js-plotly-plot .gtitle").first.wait_for()
    await r.settled()
    title = (await page.locator(".js-plotly-plot .gtitle").first.text_content()).strip()
    r.check("plot title", title, f"Ridge regression · test period, {WEEK[0]} – {WEEK[1]}")
    plot = page.locator(".js-plotly-plot").first
    box = await plot.bounding_box()
    await r.move(box["x"] + box["width"] * 0.2, box["y"] + box["height"] * 0.5)
    await r.move(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.5, 2.5)
    await r.hold(1.5)

    # -- 4: CSV download ----------------------------------------------------------------------------------
    r.tag = "4 · CSV download"
    r.say(f"Download displayed forecasts (CSV): the file holds the {len(week)} displayed rows.")
    button = page.get_by_role("button", name="Download displayed forecasts (CSV)")
    await r.scroll_to(button, 560)
    r.check("rows displayed", await page.get_by_text(f"{len(week)} forecast hours shown; 0 hour(s)").count(), 1)
    async with page.expect_download() as info:
        await r.click(button)
    download = await info.value
    path = downloads / download.suggested_filename
    await download.save_as(path)
    got = pd.read_csv(path, float_precision="round_trip", parse_dates=["timestamp"])
    want = week[v["pred_columns"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want, check_exact=True, check_dtype=False)
    r.check("downloaded file", (path.name, len(got)), (f"forecasts_test_ridge_{WEEK[0]}_{WEEK[1]}.csv", len(week)))
    await r.hold(2.0)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    r.say(f"The downloaded file, as text: a header and {len(lines) - 1} rows, equal to the saved rows of predictions.csv.")
    preview = "\n".join(html.escape(x) for x in [*lines[:11], "…", *lines[-3:]])
    await r.card("csv", f"<h1 style='font-size:40px'>{html.escape(path.name)}</h1>"
                        f"<p><small>First 10 and last 3 of {len(lines) - 1} rows, as downloaded</small></p>"
                        f"<pre>{preview}</pre>", 7)
    await r.end_card()

    # -- 5: error inspection ------------------------------------------------------------------------------
    r.tag = "5 · Inspect an error"
    cov = v["cov"].loc[("bayesian", 0.8)]
    r.say("Inspect model behaviour: interval coverage on the test period. Choose the Bayesian model.")
    await r.scroll_to(page.get_by_role("heading", name="Compare models"), 130)
    await r.click(side.locator("label", has_text="Inspect model behaviour"))
    await page.get_by_role("tab", name="Interval coverage").wait_for()
    await r.settled()
    await r.scroll_to(page.get_by_role("heading", name="Inspect model behaviour"), 130)
    panel = page.locator("[data-testid=stSelectbox]").filter(visible=True).filter(has_text="Model").first
    await r.click(panel.locator("[data-baseweb=select]"))
    await r.hold(0.8)
    await r.click(page.get_by_role("option", name="Bayesian linear regression"))
    await r.hold(0.6)
    await r.settled()
    r.say(f"The Bayesian 80% intervals contain {cov['coverage'] * 100:.1f}% of the {cov['n']:,.0f} test outcomes, "
          "below the nominal 80%.")
    await r.check_metric("Observed coverage", f"{cov['coverage'] * 100:.1f}%")
    await r.check_metric("Nominal level", "80%")
    await r.check_metric("Test hours", f"{cov['n']:,.0f}")
    await r.point_at(page.locator("[data-testid=stMetric]").filter(has_text="Observed coverage"), dx=170)
    await r.hold(4.0)
    await r.click(page.get_by_role("tab", name="Largest errors"))
    await r.hold(0.6)
    await r.settled()
    errors = page.locator("[data-testid=stDataFrame]").filter(visible=True).first
    shown = f"{worst['point']:.2f}"
    r.say(f"Largest test error of the default model: 2 October 2012, 08:00. Recorded {worst['actual']:.0f}, Ridge forecast "
          f"{shown}, signed residual {worst['signed_error']:.2f}.".replace("-", "−"))
    r.check("largest error is the hour in the caption", f"{worst['timestamp']:%Y-%m-%d %H:%M}", "2012-10-02 08:00")
    await r.check_row(errors, [1, "2012-10-02 08:00", "Ridge regression", worst["actual"], worst["point"],
                               worst["signed_error"], worst["abs_error"]])
    await r.click(errors, dx=16, dy=52)
    await r.hold(0.6)
    await r.settled()
    heading = page.get_by_role("heading", name="Selected hour: 2012-10-02 08:00")
    r.check("selected hour", await heading.count(), 1)
    await r.check_metric("Actual count", f"{worst['actual']:,.0f}")
    await r.check_metric("Point forecast", shown)
    await r.check_metric("Signed residual", f"{worst['signed_error']:+.2f}")
    await r.scroll_to(heading, 620)
    await r.point_at(page.locator("[data-testid=stMetric]").filter(has_text="Signed residual").filter(visible=True), dx=170)
    await r.hold(5.5)
    w = inp.loc[worst["timestamp"]]
    r.say(f"What the model received: {w['previous_hour_count']:.0f} rentals at 07:00, {w['previous_day_count']:.0f} at 08:00 "
          f"a day earlier, {w['previous_week_count']:.0f} a week earlier.")
    await r.scroll_to(heading, 60)
    detail = page.locator("[data-testid=stDataFrame]").filter(visible=True).nth(1)
    await r.scroll_grid(detail, top=400)
    for name in ("previous_hour_count", "previous_day_count", "previous_week_count"):
        await r.check_row(detail, [name, f"{w[name]:.0f}", str(w[f"{name}__source"]), "No"])
    box = await detail.bounding_box()
    for y in (200, 235, 270):
        await r.move(box["x"] + 860, box["y"] + y, 0.6)
        await r.hold(1.2)
    await r.hold(1.0)
    r.say("The screen shows the inputs, not a cause. We claim none here; chapter 4 of the report separates observed facts "
          "from hypotheses.")
    await r.hold(8.0)

    # -- closing ------------------------------------------------------------------------------------------
    r.tag = "Closing"
    r.say("The methods and these results are explained in reports/report.pdf.")
    await r.card("closing", """<h1>Bike-Rental Forecast Dashboard</h1>
        <p>The forecasts use the saved models, and the scores are the saved results: both in <code>artifacts/</code>.<br>
        The inputs are looked up in <code>data/raw/hour.csv</code>.</p>
        <p>Report: <code>reports/report.pdf</code> &nbsp;·&nbsp; How to run: <code>README.md</code></p>
        <p>Checks: <code>docs/checks_record.md</code> &nbsp;·&nbsp; AI-use records: <code>ai_log.md</code></p>""", 5)
    r.captions[-1][1] = r.end = time.time()


def build_video(r: Recorder, out: Path) -> Path:
    frames = sorted(r.frames, key=lambda f: f[0])
    t0 = frames[0][0]
    lines = ["ffconcat version 1.0"]
    for (t, path), nxt in zip(frames, [*[f[0] for f in frames[1:]], r.end]):
        lines += [f"file '{path.as_posix()}'", f"duration {max(nxt - t, 0.001):.4f}"]
    lines.append(f"file '{frames[-1][1].as_posix()}'")
    (out / "frames.ffconcat").write_text("\n".join(lines), encoding="utf-8")

    head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {VIDEO_W}\nPlayResY: {VIDEO_H}\nWrapStyle: 0\n\n[V4+ Styles]\n"
            "Format: Name,Fontname,Fontsize,PrimaryColour,OutlineColour,BackColour,Bold,BorderStyle,Outline,Shadow,Alignment,"
            "MarginL,MarginR,MarginV,Encoding\n"
            "Style: Text,Segoe UI,38,&H00FFFFFF,&H00000000,&H00000000,0,1,0,0,4,420,40,0,1\n"
            "Style: Tag,Segoe UI,30,&H0033B5FF,&H00000000,&H00000000,1,1,0,0,4,36,1520,0,1\n\n[Events]\n"
            "Format: Layer,Start,End,Style,MarginL,MarginR,MarginV,Text\n")
    y = APP_H + (VIDEO_H - APP_H) // 2
    events, srt = [], []
    for k, (a, b, tag, text) in enumerate(r.captions, 1):
        a, b = max(a - t0, 0), b - t0
        events.append(f"Dialogue: 0,{ass_time(a)},{ass_time(b)},Text,,,,{{\\pos(420,{y})}}{text}")
        events.append(f"Dialogue: 0,{ass_time(a)},{ass_time(b)},Tag,,,,{{\\pos(36,{y})}}{tag}")
        srt.append(f"{k}\n0{ass_time(a).replace('.', ',')}0 --> 0{ass_time(b).replace('.', ',')}0\n{text}\n")
    (out / "captions.ass").write_text(head + "\n".join(events) + "\n", encoding="utf-8-sig")
    (out / "captions.srt").write_text("\n".join(srt), encoding="utf-8")

    vf = (f"crop={VIDEO_W}:{APP_H}:0:0,setsar=1,fps=30,"
          f"pad={VIDEO_W}:{VIDEO_H}:0:0:color=0x1c2333,ass=captions.ass,format=yuv420p")
    length = f"{r.end - t0:.3f}"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "frames.ffconcat", "-vf", vf,
                    "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-tune", "animation", "-movflags", "+faststart",
                    "-map_metadata", "-1", "-t", length, "demo.mp4"], cwd=out, check=True)
    return out / "demo.mp4"


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")     # the caption summary holds "−" and "μ", which a Windows code page cannot print
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--app-python", type=Path, help="Python that runs the app (default: <repo>/.venv)")
    ap.add_argument("--out", type=Path, required=True, help="new folder for the video, the captions and the log")
    args = ap.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    app_python = args.app_python or repo / ".venv" / "Scripts" / "python.exe"
    out.mkdir(parents=True)
    (out / "frames").mkdir()

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout.strip()

    dirty = git("status", "--porcelain", "--", "app.py", "artifacts", "models.py", "features.py", "data.py",
                "train_evaluate.py", "config.json")
    if dirty:
        raise SystemExit(f"record from a clean checkout, these files differ from the commit:\n{dirty}")
    commit = git("rev-parse", "--short", "HEAD")
    v = expected_values(repo)

    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    # `--server.address localhost`: Streamlit then prints no network or external address.
    server = subprocess.Popen([str(app_python), "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                               "--server.address", "localhost", "--server.port", str(port),
                               "--browser.gatherUsageStats", "false"], cwd=repo,
                              stdout=(out / "streamlit.log").open("w"), stderr=subprocess.STDOUT)
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(channel="chrome", headless=True,
                                              args=[f"--force-device-scale-factor={SCALE}"])
            context = await browser.new_context(no_viewport=True, accept_downloads=True)
            await context.add_init_script(CURSOR_JS)
            page = await context.new_page()
            cdp = await context.new_cdp_session(page)
            win = (await cdp.send("Browser.getWindowForTarget"))["windowId"]
            extra = await page.evaluate("[outerWidth - innerWidth, outerHeight - innerHeight]")
            await cdp.send("Browser.setWindowBounds", {"windowId": win, "bounds": {
                "width": round(VIDEO_W / SCALE) + extra[0], "height": round(APP_H / SCALE) + extra[1]}})
            cards = await p.chromium.launch(channel="chrome", headless=True)
            for _ in range(60):
                try:
                    await page.goto(f"http://localhost:{port}")
                    break
                except Exception:  # the server is still starting
                    await asyncio.sleep(0.5)
            await page.get_by_role("heading", name="Data overview").wait_for(timeout=60000)
            await asyncio.sleep(4)
            size = await page.evaluate("[innerWidth, innerHeight, devicePixelRatio]")
            frame = {"width": round(size[0] * size[2]), "height": round(size[1] * size[2])}
            if not (0 <= frame["width"] - VIDEO_W < 8 and 0 <= frame["height"] - APP_H < 8):
                raise SystemExit(f"unexpected frame size {frame}")
            card_page = await cards.new_page(viewport=frame)
            r = Recorder(page, cdp, out, card_page)
            page.on("console", lambda m: r.console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: r.console_errors.append(str(e)))
            await page.mouse.move(*r.mouse)
            await r.start()
            (out / "downloads").mkdir()
            try:
                await run_demo(r, v, commit, out / "downloads")
            except BaseException:
                await page.screenshot(path=out / "failed.png")
                raise
            finally:
                (out / "record_log.json").write_text(json.dumps(
                    {"commit": commit, "console_errors": r.console_errors, "checks": r.log}, indent=1,
                    ensure_ascii=False, default=str), encoding="utf-8")
            await cdp.send("Page.stopScreencast")
            await cards.close()
            await browser.close()
    finally:
        server.terminate()
    if changed := git("status", "--porcelain", "--", "artifacts"):
        raise Mismatch(f"the recording changed saved files:\n{changed}")
    video = build_video(r, out)
    print(f"{video}  {video.stat().st_size / 1e6:.2f} MB, {len(r.frames)} frames, {len(r.log)} checks passed, "
          f"console errors: {r.console_errors}")
    t0 = min(f[0] for f in r.frames)
    for a, b, tag, text in r.captions:
        print(f"{int(a - t0) // 60}:{int(a - t0) % 60:02d}  {b - a:4.1f}s  {len(text) / max(b - a, .1):4.1f} ch/s  "
              f"[{tag}] {text}")


if __name__ == "__main__":
    asyncio.run(main())
