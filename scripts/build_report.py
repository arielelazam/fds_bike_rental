"""Assemble reports/report.pdf from the chapter files (PDF p.25 §2: report.pdf with four clear parts).

    python scripts/make_figures.py      # the figures the chapters embed (reports/figures/, git-ignored)
    python scripts/build_report.py      # -> reports/report.html and reports/report.pdf

The chapters stay the source: this script only joins them in order, drops the draft comments and the
pointer between the two chapter 2 files, renders Markdown with markdown-it-py (installed with streamlit), and
prints the page with headless Chrome or Edge. Formulas are typeset in the browser with KaTeX, which is loaded
from a CDN, so building the PDF needs a network connection; nothing else does.
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

CHAPTERS = (
    "chapter1_application_and_design.md",
    "chapter2_data_and_modelling.md",
    "chapter2_models.md",
    "chapter3_results.md",
    "chapter4_limitations.md",
)
TITLE = "Bike-Rental Forecast Dashboard"
SUBTITLE = "Foundations of Data Science, final project, option B: technical report"
AUTHORS = "Ariel Elazam, Doron Klein, Or Matsliah"
REPOSITORY = "https://github.com/arielelazam/fds_bike_rental"

KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
BROWSERS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "msedge",
)

COMMENT = re.compile(r"<!--.*?-->\s*", re.S)
# The italic note at the end of chapter2_data_and_modelling.md that points readers to the second file.
CHAPTER2_POINTER = re.compile(r"^\*Sections 2\.4.2\.6 .*?continue in `reports/chapter2_models\.md`\.\*\s*$", re.S | re.M)
# Code first, so a "$" inside `code` or a fenced block is never read as a formula.
TOKENS = re.compile(r"(?P<fence>```.*?```)|(?P<code>`[^`\n]*`)|(?P<display>\$\$.+?\$\$)|(?P<inline>\$[^$\n]+?\$)", re.S)
PLACEHOLDER = "KATEXMATH{:05d}X"

CSS = """
@page { size: A4; margin: 15mm 16mm 16mm 16mm;
        @bottom-center { content: counter(page); font: 9pt "Segoe UI", Arial, sans-serif; color: #555; } }
@page :first { @bottom-center { content: none; } }
body { font: 10pt/1.42 "Segoe UI", Arial, sans-serif; color: #111; }
h1 { font-size: 18pt; margin: 0 0 8pt; break-before: page; border-bottom: 1px solid #999; padding-bottom: 3pt; }
h2 { font-size: 13.5pt; margin: 12pt 0 5pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 9pt 0 3pt; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
p:has(+ ul), p:has(+ ol), p:has(+ table) { break-after: avoid; }  /* no lead-in line left alone above a break */
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.6pt; break-inside: avoid; }
table.long { break-inside: auto; }            /* the table of checks is close to a page long: it may break between rows */
table.long { font-size: 8.2pt; }
table.long code { font-size: 7.9pt; }
table.long th:nth-child(1) { width: 16%; }
table.long th:nth-child(2) { width: 41%; }
.table-box { break-inside: avoid; }           /* a table and its caption stay together */
th, td { border: 1px solid #bbb; padding: 2.2pt 5pt; vertical-align: top; }
th { background: #eee; }
tr { break-inside: avoid; }
code { font: 8.4pt Consolas, "Courier New", monospace; background: #f3f3f3; padding: 0 2px; word-break: break-word; }
pre code { display: block; padding: 6pt; white-space: pre-wrap; }
img { max-width: 100%; max-height: 105mm; display: block; margin: 6pt auto; }
p:has(> img) { break-inside: avoid; break-after: avoid; }
p:has(> img) + p { break-before: avoid; }     /* keep a figure and its caption on one page */
td:first-child code { white-space: nowrap; }  /* file and feature names in a first column stay whole */
.math-display { display: block; margin: 6pt 0; text-align: center; }
.math-display .katex { font-size: 1.08em; }   /* the widest formula (2.6) must stay inside the margins */
.nowrap, th .math-inline { white-space: nowrap; }
.title-page { break-after: page; padding-top: 70mm; text-align: center; }
.title-page h1 { border: none; font-size: 26pt; break-before: avoid; }
.title-page p { font-size: 12pt; margin: 6pt 0; }
nav.contents { break-after: page; }
nav.contents h1 { break-before: avoid; }
nav.contents ul { list-style: none; padding-left: 0; }
nav.contents ul ul { padding-left: 14pt; }
"""


def chapter_text(name: str) -> str:
    """One chapter's Markdown without draft comments (and, for 2.1-2.3, without the pointer to 2.4-2.6)."""
    text = COMMENT.sub("", (REPORTS / name).read_text(encoding="utf-8"))
    if name == "chapter2_data_and_modelling.md":
        text, found = CHAPTER2_POINTER.subn("", text)
        if found != 1:
            raise SystemExit("the pointer from chapter 2.3 to chapter2_models.md was not found; update CHAPTER2_POINTER")
    return text.strip() + "\n"


def protect_math(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace each formula by a placeholder Markdown leaves alone; return the text and [(kind, tex)]."""
    found: list[tuple[str, str]] = []

    def swap(match: re.Match) -> str:
        kind = match.lastgroup
        if kind in ("fence", "code"):
            return match.group(0)
        tex = match.group(0)[2:-2] if kind == "display" else match.group(0)[1:-1]
        found.append((kind, tex.strip()))
        return PLACEHOLDER.format(len(found) - 1)

    return TOKENS.sub(swap, markdown), found


def restore_math(rendered: str, found: list[tuple[str, str]]) -> str:
    for i, (kind, tex) in enumerate(found):
        if kind == "display":
            node = f'<span class="math-display">\\[{html.escape(tex)}\\]</span>'
        else:
            node = f'<span class="math-inline">\\({html.escape(tex)}\\)</span>'
        key = PLACEHOLDER.format(i)
        if rendered.count(key) != 1:
            raise SystemExit(f"formula {i} ({tex[:40]!r}) was lost or duplicated while rendering")
        rendered = rendered.replace(key, node)
    return rendered


def tidy_tables(body: str) -> str:
    """Line breaks in tables: check names break after "_" or "::", not inside a word; "(formula)" and timestamps stay whole."""

    def one(match: re.Match) -> str:
        table = re.sub(r'\((<span class="math-inline">.*?</span>)\)', r'<span class="nowrap">(\1)</span>', match.group(0))
        table = re.sub(r"<code>(\d{4}-\d\d-\d\d \d\d:\d\d)</code>", r'<code class="nowrap">\1</code>', table)
        if "::test_" not in table:
            return table
        table = re.sub(r"<code>(.*?)</code>", lambda m: "<code>" + re.sub(r"(_|::)", r"\1<wbr>", m.group(1)) + "</code>", table)
        return table.replace("<table>", '<table class="long">', 1)

    body = re.sub(r"<table>.*?</table>", one, body, flags=re.S)
    return re.sub(r"(<table>(?:(?!</table>).)*</table>\s*<p><em>Table .*?</p>)",
                  r'<div class="table-box">\1</div>', body, flags=re.S)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-")


def add_anchors_and_contents(body: str) -> tuple[str, str]:
    """Give every h1/h2 an id and return (body, contents list)."""
    entries: list[tuple[int, str, str]] = []

    def anchor(match: re.Match) -> str:
        level, inner = int(match.group(1)), match.group(2)
        ident = slug(inner)
        entries.append((level, ident, inner))
        return f'<h{level} id="{ident}">{inner}</h{level}>'

    body = re.sub(r"<h([12])>(.*?)</h\1>", anchor, body)
    items, open_sub = [], False
    for level, ident, inner in entries:
        if level == 1:
            if open_sub:
                items.append("</ul></li>")
                open_sub = False
            items.append(f'<li><a href="#{ident}">{inner}</a>')
            items.append("<ul>")
            open_sub = True
        else:
            items.append(f'<li><a href="#{ident}">{inner}</a></li>')
    if open_sub:
        items.append("</ul></li>")
    return body, f'<nav class="contents"><h1>Contents</h1><ul>{"".join(items)}</ul></nav>'


def build_html(version: str) -> str:
    markdown = "\n\n".join(chapter_text(name) for name in CHAPTERS)
    protected, formulas = protect_math(markdown)
    body = restore_math(MarkdownIt("commonmark").enable("table").render(protected), formulas)
    body = tidy_tables(body)
    body, contents = add_anchors_and_contents(body)
    title = (f'<section class="title-page"><h1>{TITLE}</h1><p>{SUBTITLE}</p><p>{html.escape(AUTHORS)}</p>'
             f'<p>Repository: {REPOSITORY}<br>Version: {html.escape(version)}</p></section>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{TITLE}: report</title>
<link rel="stylesheet" href="{KATEX}/katex.min.css">
<script defer src="{KATEX}/katex.min.js"></script>
<script defer src="{KATEX}/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {{delimiters: [{{left: '\\\\[', right: '\\\\]', display: true}},
  {{left: '\\\\(', right: '\\\\)', display: false}}], throwOnError: true}}); document.body.dataset.math = 'done';"></script>
<style>{CSS}</style></head>
<body>{title}{contents}{body}</body></html>
"""


def find_browser() -> str:
    for candidate in BROWSERS:
        if Path(candidate).is_file() or shutil.which(candidate):
            return candidate
    raise SystemExit("Chrome or Edge was not found; open reports/report.html in a browser and print it to PDF")


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", "--virtual-time-budget=20000",
                        f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                       check=True, capture_output=True, timeout=180)
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise SystemExit(f"the browser did not write {pdf_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default="draft", help="text for the title page, e.g. the git tag")
    parser.add_argument("--html-only", action="store_true", help="write reports/report.html and stop")
    args = parser.parse_args()
    page = build_html(args.version)
    missing = sorted({src for src in re.findall(r'<img src="([^"]+)"', page) if not (REPORTS / src).is_file()})
    if missing:
        raise SystemExit(f"missing figures {missing}: run python scripts/make_figures.py first")
    html_path = REPORTS / "report.html"
    html_path.write_text(page, encoding="utf-8")
    print(f"Wrote {html_path.relative_to(ROOT)}")
    if not args.html_only:
        pdf_path = REPORTS / "report.pdf"
        print_pdf(html_path, pdf_path)
        print(f"Wrote {pdf_path.relative_to(ROOT)} ({pdf_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
