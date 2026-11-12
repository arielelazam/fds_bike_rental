"""Dashboard shell (task 5.1): the app must start and every screen must render
even when artifacts are missing, and a malformed predictions.csv must be reported, not crash.

Owner: Ariel (C)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
PAGES = ("Data overview", "Forecast one hour", "Compare models", "Inspect model behaviour")


def run_all_pages(monkeypatch, artifacts_dir: Path) -> list[AppTest]:
    monkeypatch.setenv("FDS_ARTIFACTS_DIR", str(artifacts_dir))
    results = []
    for page in PAGES:
        at = AppTest.from_file(APP, default_timeout=30)
        at.run()
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {at.exception}"
        assert at.title[0].value == page
        results.append(at)
    return results


def test_app_renders_every_screen_without_artifacts(tmp_path, monkeypatch):
    for at in run_all_pages(monkeypatch, tmp_path / "does_not_exist"):
        # Every screen needs at least one artifact, so each must show the friendly message.
        assert any("not there yet" in w.value for w in at.warning)


def test_malformed_predictions_is_reported_not_crashing(tmp_path, monkeypatch):
    (tmp_path / "predictions.csv").write_text("timestamp,model\n2012-08-01 08:00:00,ridge\n", encoding="utf-8")
    at = run_all_pages(monkeypatch, tmp_path)[0]
    assert any("does not match the agreed schema" in e.value for e in at.error)


def test_dummy_artifacts_load_with_banner(tmp_path, monkeypatch):
    out = tmp_path / "dummy"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py"), "--out", str(out)],
        check=True, capture_output=True,
    )
    for at in run_all_pages(monkeypatch, out):
        assert any("DUMMY DATA" in e.value for e in at.error)
        assert not any("does not match" in e.value for e in at.error)


def test_dummy_generator_refuses_real_artifacts_dir():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py"), "--out", str(ROOT / "artifacts")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Refusing" in (result.stderr + result.stdout)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-v"]))
