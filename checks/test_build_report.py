"""scripts/build_report.py: report.pdf is the chapters joined in order, with every formula kept (PDF p.25 §2).

The checks cover the Markdown-to-HTML step only. Printing to PDF needs a browser, and typesetting the
formulas needs the KaTeX files from the network, so that step is checked by running the script.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("build_report", ROOT / "scripts" / "build_report.py")
br = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(br)


@pytest.fixture(scope="module")
def page() -> str:
    return br.build_html("check")


def test_chapters_appear_once_in_order_with_their_sections(page):
    assert re.findall(r'<h1 id="[^"]+">(.*?)</h1>', page) == [
        "1. Application and design", "2. Data and modelling", "3. Results", "4. Limitations and improvements"]
    sections = re.findall(r'<h2 id="[^"]+">(\d\.\d) ', page)
    assert sections == sorted(sections, key=lambda s: tuple(map(int, s.split("."))))
    for expected in ("1.1", "1.7", "2.1", "2.3", "2.4", "2.6", "3.1", "3.6", "4.1", "4.4"):
        assert sections.count(expected) == 1, expected


def test_contents_lists_every_chapter_and_section(page):
    contents = page.split('<nav class="contents">', 1)[1].split("</nav>", 1)[0]
    headings = re.findall(r'<h[12] id="([^"]+)">', page.split("</nav>", 1)[1])
    assert [f"#{h}" for h in headings] == re.findall(r'href="(#[^"]+)"', contents)


def test_draft_comments_and_the_chapter2_pointer_are_removed(page):
    assert "<!--" not in page and "DRAFT of report" not in page
    assert "continue in `reports/chapter2_models.md`" not in page
    assert "continue in <code>reports/chapter2_models.md</code>" not in page


def test_every_formula_is_kept_and_none_is_left_for_markdown(page):
    sources = "\n".join(br.chapter_text(name) for name in br.CHAPTERS)
    _, formulas = br.protect_math(sources)
    assert page.count('<span class="math-inline">') == sum(kind == "inline" for kind, _ in formulas) > 0
    assert page.count('<span class="math-display">') == sum(kind == "display" for kind, _ in formulas) > 0
    outside_code = re.sub(r"<code>.*?</code>", "", page.split("<body>", 1)[1], flags=re.S)
    assert "$" not in outside_code
    assert not re.search(br.PLACEHOLDER.replace("{:05d}", r"\d{5}"), page)


def test_dollar_signs_in_code_are_not_formulas():
    text, formulas = br.protect_math("cost `$x$` and $a|b|$ and\n\n$$\\frac{1}{2}$$\n\n```\n$y$\n```")
    assert [kind for kind, _ in formulas] == ["inline", "display"]
    assert "`$x$`" in text and "```\n$y$\n```" in text
    rendered = br.restore_math(text, formulas)
    assert r'<span class="math-inline">\(a|b|\)</span>' in rendered
    assert r'<span class="math-display">\[\frac{1}{2}\]</span>' in rendered


def test_figures_are_the_ones_make_figures_writes(page):
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    source = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")
    written = set(re.findall(r'out / "([a-z_]+\.png)"', source))
    embedded = re.findall(r'<img src="figures/([^"]+)"', page)
    assert embedded and set(embedded) <= written and len(mf.FIGURES) == len(written)


def test_table_line_breaks_change_no_text(page):
    """tidy_tables only adds break opportunities and classes; the words of every table stay as they were."""
    raw = (r'<table><tr><td><code>2012-10-02 08:00</code> n (<span class="math-inline">\(n\)</span>)</td></tr></table>'
           '<table><tr><td><code>test_a.py::test_b_c</code></td></tr></table><p><code>test_x::test_y</code></p>')
    out = br.tidy_tables(raw)
    assert re.sub(r"<[^>]+>", "", out) == re.sub(r"<[^>]+>", "", raw)
    assert '<code class="nowrap">2012-10-02 08:00</code>' in out
    assert r'<span class="nowrap">(<span class="math-inline">\(n\)</span>)</span>' in out
    assert '<table class="long"><tr><td><code>test_<wbr>a.py::<wbr>test_<wbr>b_<wbr>c</code>' in out
    assert out.count('class="long"') == 1 and out.endswith("<p><code>test_x::test_y</code></p>")
    assert page.count('<table class="long">') == 1                       # only the table of checks in 4.4
    captions = len(re.findall(r"<p><em>Table \d", page))
    assert page.count('<div class="table-box"><table>') == captions > 0    # every captioned table is kept with its caption
