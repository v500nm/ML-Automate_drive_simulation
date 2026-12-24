"""
Phase 1 demo application with keyboard controls (T5).

Controls:
  Left / Right  – human override steering
  A             – toggle AI auto-centre assist
  Esc / q       – quit

While Left/Right is held the human steers. On release the AI takes over
(if assist is enabled). A toggles assist on/off.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from sim.config import CarConfig, CarState, step
from sim.track import Track
from ai.controller import compute_steering

# ── constants ────────────────────────────────────────────────────────
TRACK_LENGTH_M = 500.0
ROAD_HALF_WIDTH_M = 5.0
LEFT_LANE_Y = 2.5
DT = 0.05
PX_PER_M = 15.0


def init_car(x: float = 0.0, y: float = 0.0, psi: float = 0.0) -> CarState:
    return CarState(
        x=x, y=y, psi=psi, v=0.0, steer=0.0, gear=1, rpm=0.0, skid=False, rolled=False
    )


def cast_road_rays(state: CarState) -> list[tuple[float, float, float]]:
    """Cast 7 rays from car forward; return (angle_deg, dist_m, on_road)."""
    hits: list[tuple[float, float, float]] = []
    for i in range(7):
        angle = (i - 3) * 15.0
        rad = state.psi + math.radians(angle)
        for d in np.arange(0.5, 40.0, 0.5):
            px = state.x + d * math.cos(rad)
            py = state.y + d * math.sin(rad)
            if ROAD_HALF_WIDTH_M - 0.1 < abs(py) < ROAD_HALF_WIDTH_M + 0.1:
                hits.append((angle, d, 1.0))
                break
            if abs(py) >= ROAD_HALF_WIDTH_M + 0.5:
                hits.append((angle, d, 0.0))
                break
        else:
            hits.append((angle, 40.0, 0.0))
    return hits


def step_gui_logic(
    state: CarState, cfg: CarConfig, manual_steer: float | None
) -> tuple[CarState, bool, bool]:
    """One simulation step with GUI logic."""
    if manual_steer is None:
        lane_center = LEFT_LANE_Y
        e_y = state.y - lane_center
        e_psi = state.psi
        ai_steer = compute_steering(e_y, e_psi, state.v)
        steer_cmd = ai_steer
    else:
        steer_cmd = manual_steer

    target_v = 20.0
    if state.v < target_v:
        pedal = 1.0
    elif state.v > target_v + 1.0:
        pedal = -0.5
    else:
        pedal = 0.0

    new_state = step(state, (steer_cmd, pedal), cfg, DT)

    went_offroad = abs(new_state.y) > ROAD_HALF_WIDTH_M + 0.5
    if went_offroad:
        new_state = init_car(x=0.0, y=LEFT_LANE_Y, psi=0.0)
        new_state.v = 18.0

    finished = new_state.x >= TRACK_LENGTH_M
    if finished:
        new_state.v = 0.0
        new_state.x = TRACK_LENGTH_M

    return new_state, went_offroad, finished


def _draw_car(pygame, screen, cx: int, cy: int, state: CarState,
              px_per_m: float, manual: bool) -> None:
    """Draw a simple top-down car."""
    surf = pygame.Surface((int(5 * px_per_m), int(2.5 * px_per_m)), pygame.SRCALPHA)
    mx, my = surf.get_width() // 2, surf.get_height() // 2
    L, W = 4.0 * px_per_m, 1.8 * px_per_m
    col = (245, 158, 11) if manual else (14, 165, 233)
    pygame.draw.rect(surf, col, (mx - L / 2, my - W / 2, L, W), border_radius=5)
    pygame.draw.rect(surf, (15, 23, 42),
                     (mx - L * 0.2, my - W * 0.35, L * 0.35, W * 0.7), border_radius=3)
    rotated = pygame.transform.rotozoom(surf, math.degrees(state.psi), 1.0)
    screen.blit(rotated, rotated.get_rect(center=(cx, cy)))


def run_demo(headless: bool = False, steps: int = 600) -> None:
    """Run the demo with pygame keyboard controls or headless text loop."""
    if not headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame
        pygame.init()
        w, h = 1040, 700
        screen = pygame.display.set_mode((w, h))
        if not headless:
            pygame.display.set_caption("Self-Driving Car — Phase 1 (T5)")
        font = pygame.font.SysFont("monospace", 16, bold=True)
        small_font = pygame.font.SysFont("monospace", 13)
        clock = pygame.time.Clock()

    cfg = CarConfig()
    state = init_car(x=0.0, y=LEFT_LANE_Y, psi=0.0)
    state.v = 18.0

    human_steer = 0.0
    assist_enabled = True
    finished = False
    offroad_ticks = 0
    step_idx = 0

    while not finished:
        manual_steer: float | None = None
        keys_pressed = False

        if not headless:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        return
                    elif event.key == pygame.K_a:
                        assist_enabled = not assist_enabled
                    elif event.key == pygame.K_LEFT:
                        keys_pressed = True
                    elif event.key == pygame.K_RIGHT:
                        keys_pressed = True

            keys = pygame.key.get_pressed()
            if keys[pygame.K_LEFT]:
                human_steer = cfg.max_steer
            elif keys[pygame.K_RIGHT]:
                human_steer = -cfg.max_steer
            else:
                human_steer = 0.0

        if assist_enabled:
            manual_steer = None
        elif keys_pressed:
            manual_steer = human_steer

        state, went_offroad, finished = step_gui_logic(state, cfg, manual_steer)

        if went_offroad:
            offroad_ticks = 45
        if finished:
            state.v = 0.0
            state.x = TRACK_LENGTH_M

        # ── render ───────────────────────────────────────────────────
        if not headless:
            screen.fill((22, 68, 32))
            cx, cy = w // 2, h // 2
            road_top = int(cy - (ROAD_HALF_WIDTH_M - state.y) * PX_PER_M)
            road_h = int(2 * ROAD_HALF_WIDTH_M * PX_PER_M)
            pygame.draw.rect(screen, (48, 52, 60), (0, road_top, w, road_h))
            pygame.draw.rect(screen, (226, 232, 240),
                             (0, road_top - 3, w, 4))
            pygame.draw.rect(screen, (226, 232, 240),
                             (0, road_top + road_h - 1, w, 4))
            left_lane_y = int(cy - (LEFT_LANE_Y - state.y) * PX_PER_M)
            pygame.draw.line(screen, (34, 197, 94), (0, left_lane_y),
                             (w, left_lane_y), 2)

            _draw_car(pygame, screen, cx, cy, state, PX_PER_M,
                      manual_steer is not None)

            hud_w = w - 300
            hud = pygame.Surface((hud_w, 56), pygame.SRCALPHA)
            hud.fill((15, 23, 42, 220))
            screen.blit(hud, (12, 12))
            pygame.draw.rect(screen, (51, 65, 85), (12, 12, hud_w, 56),
                             1, border_radius=8)
            assist_txt = "AI ON" if assist_enabled else "AI OFF"
            mode = "MANUAL" if manual_steer is not None else "AUTO"
            e_y = state.y - LEFT_LANE_Y
            line1 = f"{mode:8s} {assist_txt:6s} | y={e_y:+.2f}m  " \
                    f"psi={math.degrees(state.psi):+.1f}°  " \
                    f"v={state.v * 3.6:.1f} km/h"
            screen.blit(font.render(line1, True, (248, 250, 252)), (22, 18))
            steer_deg = math.degrees(state.steer)
            line2 = f"steer={steer_deg:+.1f}°  x={state.x:.1f}m  " \
                    f"step={step_idx}"
            screen.blit(small_font.render(line2, True, (74, 222, 128)),
                        (22, 42))

            if offroad_ticks > 0:
                offroad_ticks -= 1
                warn = font.render(" OFF-ROAD -> RESET ", True,
                                   (255, 255, 255), (220, 38, 38))
                screen.blit(warn, (12, 76))

            if finished:
                done = font.render(" FINISH REACHED — Press Esc/q to quit ",
                                   True, (255, 255, 255), (22, 163, 74))
                screen.blit(done, (12, 76))

            pygame.display.flip()
            clock.tick(30)

        step_idx += 1
        if steps > 0 and step_idx >= steps:
            break

    if headless:
        print(f"Final: x={state.x:.1f}  y={state.y:.2f}  v={state.v:.1f}")

    if not headless:
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 1 demo with keyboard controls")
    parser.add_argument("--headless", action="store_true", help="Run headless")
    parser.add_argument("--steps", type=int, default=600,
                        help="Number of steps")
    args = parser.parse_args()
    run_demo(headless=args.headless, steps=args.steps)


if __name__ == "__main__":
    main()
