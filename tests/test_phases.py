"""Tests for phase isolation and on-demand phase calling (Phases 1-6)."""

from phases import PHASES, run_phase


def test_all_six_phases_registered() -> None:
    assert list(PHASES.keys()) == [1, 2, 3, 4, 5, 6]


def test_phase1_runs_on_demand_headless() -> None:
    rc = run_phase(1, headless=True, steps=15)
    assert rc == 0
