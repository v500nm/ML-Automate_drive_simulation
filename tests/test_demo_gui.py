"""Tests for Phase 1 2-lane auto-return and off-road reset in apps.demo_gui."""

from apps.demo_gui import LEFT_LANE_Y, available_phases, cast_road_rays, init_car, run_demo, step_gui_logic
from sim.config import CarConfig


def test_auto_return_to_left_lane_from_right_lane() -> None:
    cfg = CarConfig()
    state = init_car(x=20.0, y=-2.5, psi=0.0)
    state.v = 18.0
    for _ in range(160):  # 8 seconds
        state, went_offroad, _ = step_gui_logic(state, cfg, manual_steer=None)
        assert not went_offroad
    assert abs(state.y - LEFT_LANE_Y) < 0.3


def test_offroad_resets_to_zero() -> None:
    cfg = CarConfig()
    state = init_car(x=150.0, y=-4.95, psi=-0.3)
    state.v = 18.0
    went_offroad_any = False
    for _ in range(10):
        state, went_offroad, _ = step_gui_logic(state, cfg, manual_steer=-cfg.max_steer)
        if went_offroad:
            went_offroad_any = True
            assert state.x == 0.0
            assert state.y == LEFT_LANE_Y
            break
    assert went_offroad_any


def test_stops_at_finish_line() -> None:
    cfg = CarConfig()
    state = init_car(x=499.5, y=LEFT_LANE_Y, psi=0.0)
    state.v = 18.0
    state, went_offroad, finished = step_gui_logic(state, cfg, manual_steer=None)
    assert not went_offroad
    assert finished is True
    assert state.x == 500.0
    assert state.v == 0.0


def test_cast_road_rays_hits_boundaries() -> None:
    state = init_car(x=10.0, y=0.0, psi=0.0)
    hits = cast_road_rays(state)
    assert len(hits) == 7
    assert all(dist > 0.0 for _, _, dist in hits)


def test_available_phases_dropdown() -> None:
    phases = available_phases(".")
    assert len(phases) == 6
    assert phases[0]["ready"] is True


def test_demo_gui_headless() -> None:
    run_demo(headless=True, steps=60)
