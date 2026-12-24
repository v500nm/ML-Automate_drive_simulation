"""Tests for Phase 1 demo_p1: auto-return, off-road reset, finish line, rays, headless."""

from apps.demo_p1 import (
    LEFT_LANE_Y,
    ROAD_HALF_WIDTH_M,
    TRACK_LENGTH_M,
    cast_road_rays,
    init_car,
    run_demo,
    step_gui_logic,
)
from sim.config import CarConfig


def test_auto_return_to_left_lane_from_right_lane() -> None:
    """From y=-2.5 (right lane), AI should return to LEFT_LANE_Y within 8 s."""
    cfg = CarConfig()
    state = init_car(x=20.0, y=-2.5, psi=0.0)
    state.v = 18.0
    for _ in range(160):  # 8 seconds
        state, went_offroad, _ = step_gui_logic(state, cfg, manual_steer=None)
        assert not went_offroad
    assert abs(state.y - LEFT_LANE_Y) < 0.3


def test_auto_return_from_left_of_center() -> None:
    """From y=4.5 (left of centre), AI should return to LEFT_LANE_Y within 8 s."""
    cfg = CarConfig()
    state = init_car(x=20.0, y=4.5, psi=0.0)
    state.v = 18.0
    for _ in range(160):  # 8 seconds
        state, went_offroad, _ = step_gui_logic(state, cfg, manual_steer=None)
        assert not went_offroad
    assert abs(state.y - LEFT_LANE_Y) < 0.3


def test_offroad_resets_to_center() -> None:
    """Driving off-road should reset car to LEFT_LANE_Y at x=0."""
    cfg = CarConfig()
    state = init_car(x=150.0, y=ROAD_HALF_WIDTH_M + 1.0, psi=-0.3)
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
    """One step past the finish line should set v=0 and x=TRACK_LENGTH_M."""
    cfg = CarConfig()
    state = init_car(x=TRACK_LENGTH_M - 0.5, y=LEFT_LANE_Y, psi=0.0)
    state.v = 18.0
    state, went_offroad, finished = step_gui_logic(state, cfg, manual_steer=None)
    assert not went_offroad
    assert finished
    assert state.x == TRACK_LENGTH_M
    assert state.v == 0.0


def test_cast_road_rays_hits_boundaries() -> None:
    """cast_road_rays returns 7 rays with positive distances."""
    state = init_car(x=10.0, y=0.0, psi=0.0)
    hits = cast_road_rays(state)
    assert len(hits) == 7
    assert all(dist > 0.0 for _, dist, _ in hits)


def test_init_car_defaults() -> None:
    """init_car with no args should return a stationary car at origin."""
    state = init_car()
    assert state.x == 0.0
    assert state.y == 0.0
    assert state.psi == 0.0
    assert state.v == 0.0
    assert state.steer == 0.0


def test_headless_run_demo_exits_cleanly() -> None:
    """Headless run_demo should print a final line and exit 0."""
    run_demo(headless=True, steps=60)


def test_manual_steer_bypasses_ai() -> None:
    """When manual_steer is not None, AI should not correct lateral error."""
    cfg = CarConfig()
    state = init_car(x=20.0, y=-2.5, psi=0.0)
    state.v = 18.0
    went_offroad_any = False
    # Apply constant manual steer; car should NOT return to centre
    for _ in range(100):
        state, went_offroad, _ = step_gui_logic(state, cfg, manual_steer=0.15)
        if went_offroad:
            went_offroad_any = True
            break
    # With manual steer, y should NOT converge to LEFT_LANE_Y
    assert abs(state.y - LEFT_LANE_Y) > 0.5 or went_offroad_any
