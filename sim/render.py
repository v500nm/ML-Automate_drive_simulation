"""Top-down pygame renderer following the car with HUD."""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

from .config import CarState
from .track import Track


class Renderer:
    """Pygame top-down camera centered on the car."""

    def __init__(
        self,
        track: Track,
        *,
        width: int = 1000,
        height: int = 700,
        px_per_m: float = 10.0,
        headless: bool = False,
    ) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        self.pygame = pygame
        pygame.init()
        self.width = width
        self.height = height
        self.px_per_m = px_per_m
        self.headless = headless
        self.screen = pygame.display.set_mode((width, height))
        if not headless:
            pygame.display.set_caption("Self-Driving Car Sim")
        self.font = pygame.font.SysFont("monospace", 18)
        self.clock = pygame.time.Clock()
        self.start_btn_rect = pygame.Rect(width - 150, 12, 136, 36)
        self._road_surf: Optional[object] = None
        self._build_road_surface(track)

    def _build_road_surface(self, track: Track) -> None:
        pygame = self.pygame
        # Render mask as dark-grey road on green grass
        h, w = track.mask.shape
        rgb = np.zeros((w, h, 3), dtype=np.uint8)
        rgb[:, :] = (34, 85, 34)
        mask_t = track.mask.T
        rgb[mask_t] = (60, 64, 72)
        surf = pygame.surfarray.make_surface(rgb)
        scaled = pygame.transform.scale(
            surf, (int(w * self.px_per_m), int(h * self.px_per_m))
        )
        self._road_surf = scaled
        self._origin = track.origin

    def render(self, track: Track, state: CarState, *, fps: int = 30, autorun: bool = False) -> None:
        pygame = self.pygame
        self.screen.fill((25, 65, 25))
        cx, cy = self.width // 2, self.height // 2

        # Blit road surface relative to car position (world y-up -> screen y-down)
        ox = cx - (state.x - self._origin[0]) * self.px_per_m
        oy = cy - (self._origin[1] + track.height - state.y) * self.px_per_m
        road_flipped = pygame.transform.flip(self._road_surf, False, True)
        self.screen.blit(road_flipped, (int(ox), int(oy)))

        # Draw centerline
        pts = [
            (
                int(cx + (p[0] - state.x) * self.px_per_m),
                int(cy - (p[1] - state.y) * self.px_per_m),
            )
            for p in track.centerline
        ]
        if len(pts) >= 2:
            pygame.draw.lines(self.screen, (235, 200, 50), False, pts, 2)

        # Draw car polygon at screen center
        car_l, car_w = 4.2, 2.0
        c, s = math.cos(state.psi), math.sin(state.psi)
        corners = [
            (car_l / 2, car_w / 2),
            (car_l / 2, -car_w / 2),
            (-car_l / 2, -car_w / 2),
            (-car_l / 2, car_w / 2),
        ]
        poly = [
            (
                int(cx + (lx * c - ly * s) * self.px_per_m),
                int(cy - (lx * s + ly * c) * self.px_per_m),
            )
            for lx, ly in corners
        ]
        pygame.draw.polygon(self.screen, (56, 189, 248), poly)

        # HUD
        _, e_y, e_psi = track.frenet(state.x, state.y, state.psi)
        mode_lbl = "AUTORUN (Left/Right to steer)" if autorun else "PAUSED (Click START)"
        hud = f"v={state.v:5.1f} m/s ({state.v*3.6:5.1f} km/h) | e_y={e_y:+5.2f} m | e_psi={math.degrees(e_psi):+5.1f} deg | {mode_lbl}"
        txt = self.font.render(hud, True, (248, 250, 252), (15, 23, 42))
        self.screen.blit(txt, (12, 12))

        # Start / Pause button
        btn_color = (217, 119, 6) if autorun else (22, 163, 74)
        btn_label = "PAUSE" if autorun else "START"
        pygame.draw.rect(self.screen, btn_color, self.start_btn_rect, border_radius=6)
        pygame.draw.rect(self.screen, (248, 250, 252), self.start_btn_rect, 2, border_radius=6)
        lbl_surf = self.font.render(btn_label, True, (255, 255, 255))
        lbl_rect = lbl_surf.get_rect(center=self.start_btn_rect.center)
        self.screen.blit(lbl_surf, lbl_rect)

        pygame.display.flip()
        if not self.headless:
            self.clock.tick(fps)

    def close(self) -> None:
        self.pygame.quit()
