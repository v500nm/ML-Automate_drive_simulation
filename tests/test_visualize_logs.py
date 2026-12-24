"""Tests for ai.visualize_logs."""

from pathlib import Path

from ai.visualize_logs import build_dashboard, run_smoke


def test_visualize_logs_smoke(tmp_path: Path) -> None:
    out = run_smoke(tmp_path)
    assert out.is_file()
    html_text = out.read_text(encoding="utf-8")
    assert "detector_metrics.csv" in html_text
    assert "ppo_progress.csv" in html_text
    assert "<canvas id='nn-canvas'" in html_text
    assert "<polyline" in html_text


def test_visualize_empty_dir(tmp_path: Path) -> None:
    out = tmp_path / "empty.html"
    stats = build_dashboard(tmp_path, out)
    assert stats == {"files": 0, "charts": 0}
    assert out.is_file()
