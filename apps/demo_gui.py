"""Phase 1 GUI demo: 2-lane highway, detailed car sprite, assigned left lane (+2.5 m), auto-return, off-road reset."""

from __future__ import annotations

import argparse
import math
import os

from sim.config import CarConfig, CarState, step


def init_car(x: float = 0.0, y: float = 0.0, psi: float = 0.0) -> CarState:
    return CarState(x=x, y=y, psi=psi, v=0.0, steer=0.0, gear=1, rpm=0.0, skid=False, rolled=False)

TRACK_LENGTH_M = 500.0
ROAD_HALF_WIDTH_M = 5.0
LEFT_LANE_Y = 2.5  # +y is left of center in SPEC.md
PHASE_MODELS = [
    ("Phase 1: Straight + CNN", "models/detector.pt"),
    ("Phase 2: Oval PPO", "models/p2_smoke.zip"),
    ("Phase 3: Monza Race", "models/p3_final.zip"),
    ("Phase 4: Multi-Racers", "models/p4_racers.zip"),
    ("Phase 5: Signals & Traffic", "models/p5_traffic.zip"),
    ("Phase 6: A->B City + Hazards", "models/p6_city.zip"),
]


def available_phases(root: str = ".") -> list[dict[str, object]]:
    """Return phase entries with whether their model checkpoint exists on disk."""
    from pathlib import Path
    base = Path(root)
    return [{"label": lbl, "model": mod, "ready": (base / mod).is_file()} for lbl, mod in PHASE_MODELS]


RAY_ANGLES_DEG = (-60, -35, -15, 0, 15, 35, 60)
MAX_RAY_M = 45.0


def cast_road_rays(state: CarState) -> list[tuple[float, float, float]]:
    """Cast rays from car front to road edges (±5m); return [(hit_x, hit_y, dist_m)]."""
    hits: list[tuple[float, float, float]] = []
    for deg in RAY_ANGLES_DEG:
        ang = state.psi + math.radians(deg)
        dx, dy = math.cos(ang), math.sin(ang)
        best_t = MAX_RAY_M
        if abs(dy) > 1e-6:
            for boundary_y in (ROAD_HALF_WIDTH_M, -ROAD_HALF_WIDTH_M):
                t = (boundary_y - state.y) / dy
                if 0.0 < t < best_t:
                    best_t = t
        hits.append((state.x + best_t * dx, state.y + best_t * dy, best_t))
    return hits


def compute_lane_keep_steer(state: CarState, cfg: CarConfig, target_y: float = LEFT_LANE_Y) -> float:
    """Stanley controller steering the car back to the assigned lane (target_y)."""
    e_y = state.y - target_y
    e_psi = state.psi
    raw = -e_psi - math.atan2(1.8 * e_y, state.v + 1.0)
    return max(-cfg.max_steer, min(cfg.max_steer, raw))


def step_gui_logic(
    state: CarState,
    cfg: CarConfig,
    *,
    manual_steer: float | None,
    target_speed: float = 18.0,
) -> tuple[CarState, bool, bool]:
    """Advance one step: apply manual or auto-return steer, reset on off-road, stop at finish."""
    steer_cmd = manual_steer if manual_steer is not None else compute_lane_keep_steer(state, cfg)
    pedal = 0.6 if state.v < target_speed else 0.0
    next_state = step(state, [steer_cmd, pedal], cfg, getattr(cfg, "dt", 0.05))

    if abs(next_state.y) > ROAD_HALF_WIDTH_M:
        return init_car(x=0.0, y=LEFT_LANE_Y, psi=0.0), True, False
    if next_state.x >= TRACK_LENGTH_M:
        stopped = CarState(
            x=TRACK_LENGTH_M, y=next_state.y, psi=next_state.psi, v=0.0,
            steer=0.0, gear=next_state.gear, rpm=0.0,
            skid=False, rolled=False,
        )
        return stopped, False, True
    return next_state, False, False


def _load_cnn_runtime():
    """Load trained RoadDetector (models/detector.pt) for live per-frame inference in car-demo."""
    try:
        from pathlib import Path
        import torch
        import torch.nn.functional as F
        from ai.detector import RoadDetector
        from sim.sensors import ego_patch
        from sim.track import Track
        pt = Path("models/detector.pt")
        if not pt.is_file():
            return None
        model = RoadDetector()
        model.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
        model.eval()
        total_params = sum(p.numel() for p in model.parameters())
        return {"model": model, "track": Track(), "ego_patch": ego_patch, "torch": torch, "F": F, "total": total_params}
    except Exception:
        return None


def _run_cnn_frame(cnn_rt, state: CarState) -> dict | None:
    """Run one real forward pass on state and return layer activations + active param count."""
    if not cnn_rt:
        return None
    torch, F, m = cnn_rt["torch"], cnn_rt["F"], cnn_rt["model"]
    with torch.no_grad():
        patch = cnn_rt["ego_patch"](cnn_rt["track"], state)
        x0 = torch.tensor(patch, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        c1 = F.relu(m.conv1(x0))
        c2 = F.relu(m.conv2(F.max_pool2d(c1, 2)))
        c3 = F.relu(m.conv3(F.max_pool2d(c2, 2)))
        p3 = F.max_pool2d(c3, 2).view(1, -1)
        f1 = F.relu(m.fc1(p3))
        f2 = F.relu(m.fc2(f1))
        out = m.fc3(f2)
        active = (
            int((c1[0].sum(dim=(1, 2)) > 0).sum().item()) * (m.conv1.weight.numel() // 8)
            + int((c2[0].sum(dim=(1, 2)) > 0).sum().item()) * (m.conv2.weight.numel() // 16)
            + int((c3[0].sum(dim=(1, 2)) > 0).sum().item()) * (m.conv3.weight.numel() // 32)
            + int((f1[0] > 0).sum().item()) * (m.fc1.weight.numel() // 16)
            + int((f2[0] > 0).sum().item()) * (m.fc2.weight.numel() // 8)
            + m.fc3.weight.numel()
        )
        return {
            "in": [float(x0[0, 0, :, k * 16].mean()) for k in range(4)],
            "c1": [float(v) for v in c1[0].mean(dim=(1, 2))[:4]],
            "fc": [float(v) for v in f2[0][:4]],
            "out": [float(out[0, 0]), float(out[0, 1])],
            "active": active,
            "total": cnn_rt["total"],
        }


def _draw_decision_graph(
    pygame, screen, small_font, x0: int, y0: int, state: CarState, auto_steer: float,
    manual_steer: float | None, rays: list[tuple[float, float, float]], cfg: CarConfig,
    cnn_out: dict | None = None,
) -> None:
    """Draw a live Neural Decision Graph + CNN Active Params inside car-demo."""
    pw, ph = 342, 198
    panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    panel.fill((15, 23, 42, 228))
    screen.blit(panel, (x0, y0))
    pygame.draw.rect(screen, (51, 65, 85), (x0, y0, pw, ph), 1, border_radius=8)

    if cnn_out:
        hdr = f"Live CNN (Active {cnn_out['active']:,}/{cnn_out['total']:,}) -> AutoSteer"
        sub = f"CNN Pred: e_y={cnn_out['out'][0]:+.2f}m  e_psi={cnn_out['out'][1]:+.2f}rad"
    else:
        hdr = "Live Decision Graph (Inputs -> AutoSteer)"
        sub = f"State: e_y={state.y - LEFT_LANE_Y:+.2f}m  e_psi={math.degrees(state.psi):+.1f}deg"
    screen.blit(small_font.render(hdr, True, (226, 232, 240)), (x0 + 10, y0 + 6))
    screen.blit(small_font.render(sub, True, (56, 189, 248)), (x0 + 10, y0 + 23))

    e_y_norm = max(-1.0, min(1.0, (state.y - LEFT_LANE_Y) / 1.5))
    psi_norm = max(-1.0, min(1.0, state.psi / 0.25))
    min_ray = min(d for _, _, d in rays) if rays else MAX_RAY_M
    edge_risk = max(0.0, min(1.0, (12.0 - min_ray) / 12.0))
    steer_norm = max(-1.0, min(1.0, auto_steer / cfg.max_steer))
    spd_norm = max(0.0, min(1.0, state.v / 20.0))

    if cnn_out:
        c1_max = max(0.01, max(abs(x) for x in cnn_out["c1"]))
        fc_max = max(0.01, max(abs(x) for x in cnn_out["fc"]))
        in_vals = [("P0", cnn_out["in"][0]), ("P1", cnn_out["in"][1]), ("e_y", e_y_norm), ("Edge", edge_risk)]
        hid_vals = [(f"C{i}", cnn_out["c1"][i] / c1_max) for i in range(2)] + [(f"F{i}", cnn_out["fc"][i] / fc_max) for i in range(2)]
    else:
        in_vals = [("e_y", e_y_norm), ("e_psi", psi_norm), ("Edge", edge_risk), ("Speed", spd_norm)]
        hid_vals = [("Lane", abs(e_y_norm)), ("Head", abs(psi_norm)), ("Safe", edge_risk), ("Vel", spd_norm)]
    out_vals = [("AutoL", max(0.0, steer_norm)), ("AutoR", max(0.0, -steer_norm)), ("Gas", max(0.15, 1.0 - spd_norm * 0.4))]

    cols = [
        [(x0 + 48, y0 + 56 + i * 34, lbl, v) for i, (lbl, v) in enumerate(in_vals)],
        [(x0 + 165, y0 + 56 + i * 34, lbl, v) for i, (lbl, v) in enumerate(hid_vals)],
        [(x0 + 280, y0 + 70 + i * 40, lbl, v) for i, (lbl, v) in enumerate(out_vals)],
    ]
    for l_idx in range(2):
        for nx, ny, _, sv in cols[l_idx]:
            for dx, dy, _, dv in cols[l_idx + 1]:
                strength = min(1.0, (abs(sv) + abs(dv)) * 0.5)
                col = (244, 63, 94) if sv < -0.08 else (56, 189, 248)
                pygame.draw.line(screen, col, (nx, ny), (dx, dy), 1 + int(strength * 2.5))
    for layer in cols:
        for nx, ny, lbl, v in layer:
            act = min(1.0, abs(v))
            col = (250, 204, 21) if manual_steer is not None and lbl.startswith("Auto") else (34, 197, 94) if act > 0.12 else (71, 85, 105)
            pygame.draw.circle(screen, col, (nx, ny), 6 + int(act * 4))
            pygame.draw.circle(screen, (226, 232, 240), (nx, ny), 6 + int(act * 4), 1)
            screen.blit(small_font.render(lbl, True, (203, 213, 225)), (nx - 36 if nx < x0 + 100 else nx + 12, ny - 7))


def _draw_car(pygame, screen, cx: int, cy: int, state: CarState, px_per_m: float, manual: bool, autorun: bool) -> None:
    """Draw a detailed top-down car with turning front wheels, glass, headlights, and taillights."""
    surf_w, surf_h = int(7.5 * px_per_m), int(4.5 * px_per_m)
    car = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)
    mx, my = surf_w // 2, surf_h // 2
    L, W = 4.3 * px_per_m, 2.05 * px_per_m

    # Soft shadow + subtle headlight cones when running
    pygame.draw.rect(car, (0, 0, 0, 85), (mx - L * 0.48, my - W * 0.46 + 3, L * 0.98, W * 0.96), border_radius=9)
    if autorun:
        beam = [(mx + L * 0.45, my - W * 0.32), (mx + L * 1.45, my - W * 0.75), (mx + L * 1.45, my + W * 0.75), (mx + L * 0.45, my + W * 0.32)]
        pygame.draw.polygon(car, (254, 240, 138, 42), beam)

    # 4 wheels (front pair rotates with state.steer)
    wl, ww = 0.82 * px_per_m, 0.34 * px_per_m
    for wx, wy, ang in [
        (-L * 0.30, -W * 0.48, 0.0), (-L * 0.30, W * 0.48, 0.0),
        (L * 0.30, -W * 0.48, -state.steer), (L * 0.30, W * 0.48, -state.steer),
    ]:
        wheel = pygame.Surface((int(wl + 4), int(ww + 4)), pygame.SRCALPHA)
        pygame.draw.rect(wheel, (15, 23, 42), (2, 2, int(wl), int(ww)), border_radius=3)
        rot_w = pygame.transform.rotate(wheel, math.degrees(ang))
        car.blit(rot_w, rot_w.get_rect(center=(int(mx + wx), int(my + wy))))

    # Main body, cabin glass, hood stripe, spoiler & lights
    body_col = (245, 158, 11) if manual else (14, 165, 233)
    trim_col = (180, 83, 9) if manual else (3, 105, 161)
    pygame.draw.rect(car, body_col, (mx - L / 2, my - W / 2, L, W), border_radius=10)
    pygame.draw.rect(car, trim_col, (mx - L / 2, my - W / 2, L, W), 2, border_radius=10)
    pygame.draw.rect(car, (15, 23, 42), (mx - L * 0.24, my - W * 0.36, L * 0.46, W * 0.72), border_radius=6)
    pygame.draw.rect(car, (56, 189, 248, 120), (mx + L * 0.05, my - W * 0.32, L * 0.16, W * 0.64), border_radius=3)
    pygame.draw.rect(car, (30, 41, 59), (mx - L * 0.50, my - W * 0.44, L * 0.09, W * 0.88), border_radius=2)

    # Headlights (front) and taillights (rear)
    for sy in (-W * 0.32, W * 0.32):
        pygame.draw.circle(car, (254, 249, 195), (int(mx + L * 0.46), int(my + sy)), 3)
        tail_col = (239, 68, 68) if not autorun else (185, 28, 28)
        pygame.draw.circle(car, tail_col, (int(mx - L * 0.47), int(my + sy)), 3)

    rotated = pygame.transform.rotozoom(car, math.degrees(state.psi), 1.0)
    screen.blit(rotated, rotated.get_rect(center=(cx, cy)))


def run_demo(*, headless: bool = False, steps: int = 0) -> None:
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    pygame.init()
    w, h, px_per_m = 1040, 700, 15.0
    screen = pygame.display.set_mode((w, h))
    if not headless:
        pygame.display.set_caption("Self-Driving Car — 2-Lane Auto-Center")
    font = pygame.font.SysFont("monospace", 16, bold=True)
    small_font = pygame.font.SysFont("monospace", 13)
    clock = pygame.time.Clock()
    start_btn = pygame.Rect(w - 156, 14, 140, 40)
    phase_btn = pygame.Rect(w - 416, 14, 248, 40)
    phases = available_phases(".")
    selected_phase, dropdown_open = 0, False

    cfg = CarConfig()
    cnn_rt = _load_cnn_runtime()
    state = init_car(x=0.0, y=LEFT_LANE_Y, psi=0.0)
    autorun, running, finished = headless, True, False
    step_idx, resets, offroad_ticks = 0, 0, 0

    try:
        while running:
            manual_steer: float | None = None
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if dropdown_open:
                        for i in range(len(phases)):
                            item_rect = pygame.Rect(phase_btn.x, phase_btn.bottom + 4 + i * 32, phase_btn.width, 30)
                            if item_rect.collidepoint(event.pos):
                                selected_phase = i
                                break
                        dropdown_open = False
                    elif phase_btn.collidepoint(event.pos):
                        dropdown_open = True
                    elif start_btn.collidepoint(event.pos):
                        if finished:
                            state = init_car(x=0.0, y=LEFT_LANE_Y, psi=0.0)
                            finished = False
                            autorun = True
                        else:
                            autorun = not autorun
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        if finished:
                            state = init_car(x=0.0, y=LEFT_LANE_Y, psi=0.0)
                            finished = False
                            autorun = True
                        else:
                            autorun = not autorun
                    elif event.key == pygame.K_r:
                        state = init_car(x=0.0, y=LEFT_LANE_Y, psi=0.0)
                        finished = False
                        autorun = headless

            if autorun and not finished:
                keys = pygame.key.get_pressed()
                if keys[pygame.K_LEFT]:
                    manual_steer = cfg.max_steer
                elif keys[pygame.K_RIGHT]:
                    manual_steer = -cfg.max_steer
                state, went_offroad, lap_done = step_gui_logic(state, cfg, manual_steer=manual_steer)
                if went_offroad:
                    resets += 1
                    offroad_ticks = 45
                if lap_done:
                    finished = True
                    autorun = False

            # Grass + subtle scrolling grass bands for motion feel
            screen.fill((22, 68, 32))
            cx, cy = w // 2, h // 2
            grass_shift = int((state.x * px_per_m) % 90)
            for gx in range(-grass_shift, w, 90):
                pygame.draw.rect(screen, (26, 78, 38), (gx, 0, 45, h))

            # 2-lane asphalt road + shoulders + kerbs + distance markers
            road_top = int(cy - (ROAD_HALF_WIDTH_M - state.y) * px_per_m)
            road_px_h = int(2 * ROAD_HALF_WIDTH_M * px_per_m)
            pygame.draw.rect(screen, (48, 52, 60), (0, road_top, w, road_px_h))
            pygame.draw.rect(screen, (226, 232, 240), (0, road_top - 3, w, 4))
            pygame.draw.rect(screen, (226, 232, 240), (0, road_top + road_px_h - 1, w, 4))

            # Assigned left-lane guide (+2.5 m) & dashed yellow center divider
            left_lane_sy = int(cy - (LEFT_LANE_Y - state.y) * px_per_m)
            center_sy = int(cy + state.y * px_per_m)
            pygame.draw.line(screen, (34, 197, 94), (0, left_lane_sy), (w, left_lane_sy), 2)
            dash_offset = int((state.x * px_per_m) % 52)
            for dx in range(-dash_offset, w, 52):
                pygame.draw.line(screen, (250, 204, 21), (dx, center_sy), (dx + 26, center_sy), 3)

            # 50 m distance posts + visible START (0m) & checkered FINISH (500m) lines
            start_x = int(cx + (0.0 - state.x) * px_per_m)
            if -40 <= start_x <= w + 40:
                pygame.draw.line(screen, (34, 197, 94), (start_x, road_top), (start_x, road_top + road_px_h), 5)
                screen.blit(small_font.render("START (0m)", True, (34, 197, 94)), (start_x + 6, road_top + road_px_h + 6))

            end_x = int(cx + (TRACK_LENGTH_M - state.x) * px_per_m)
            if -40 <= end_x <= w + 40:
                sq = 12
                for row in range(0, road_px_h, sq):
                    col = (248, 250, 252) if ((row // sq) % 2 == 0) else (15, 23, 42)
                    pygame.draw.rect(screen, col, (end_x - 6, road_top + row, 12, min(sq, road_px_h - row)))
                screen.blit(small_font.render("FINISH (500m)", True, (250, 204, 21)), (end_x - 44, road_top + road_px_h + 6))

            first_m = int(max(0, (state.x - (cx / px_per_m)) // 50) * 50)
            for m in range(first_m, min(int(TRACK_LENGTH_M) + 1, first_m + 150), 50):
                mx_px = int(cx + (m - state.x) * px_per_m)
                if 0 <= mx_px <= w:
                    pygame.draw.line(screen, (148, 163, 184), (mx_px, road_top - 14), (mx_px, road_top), 2)
                    screen.blit(small_font.render(f"{m}m", True, (226, 232, 240)), (mx_px + 4, road_top - 20))

            # Always compute autosteer + draw reference node lines & road-edge sensor rays
            auto_steer = compute_lane_keep_steer(state, cfg)
            rays = cast_road_rays(state)
            for hx, hy, dist_m in rays:
                h_px = (int(cx + (hx - state.x) * px_per_m), int(cy - (hy - state.y) * px_per_m))
                ray_col = (239, 68, 68) if dist_m < 8.0 else (56, 189, 248)
                pygame.draw.line(screen, ray_col, (cx, cy), h_px, 1)
                pygame.draw.circle(screen, ray_col, h_px, 4)

            # Cross-track error node line (car -> nearest point on assigned left lane) + lookahead target node
            ref_y_px = int(cy - (LEFT_LANE_Y - state.y) * px_per_m)
            lookahead_x = min(TRACK_LENGTH_M, state.x + 16.0)
            look_px = (int(cx + (lookahead_x - state.x) * px_per_m), ref_y_px)
            pygame.draw.line(screen, (250, 204, 21), (cx, cy), (cx, ref_y_px), 2)
            pygame.draw.circle(screen, (250, 204, 21), (cx, ref_y_px), 5)
            pygame.draw.line(screen, (34, 197, 94), (cx, cy), look_px, 2)
            pygame.draw.circle(screen, (34, 197, 94), look_px, 6)

            # Predicted autosteer heading vector (cyan/green arrow showing where AI wants to steer)
            ai_ang = state.psi + auto_steer
            ai_px = (int(cx + math.cos(ai_ang) * 9.0 * px_per_m), int(cy - math.sin(ai_ang) * 9.0 * px_per_m))
            pygame.draw.line(screen, (74, 222, 128), (cx, cy), ai_px, 3)
            pygame.draw.circle(screen, (74, 222, 128), ai_px, 4)

            cnn_out = _run_cnn_frame(cnn_rt, state)
            _draw_car(pygame, screen, cx, cy, state, px_per_m, manual_steer is not None, autorun)
            _draw_decision_graph(pygame, screen, small_font, w - 356, h - 246, state, auto_steer, manual_steer, rays, cfg, cnn_out)

            # Translucent top HUD card with live autosteer vs manual decision
            hud_w = w - 442
            hud_box = pygame.Surface((hud_w, 72), pygame.SRCALPHA)
            hud_box.fill((15, 23, 42, 220))
            screen.blit(hud_box, (12, 12))
            pygame.draw.rect(screen, (51, 65, 85), (12, 12, hud_w, 72), 1, border_radius=8)

            mode = "FINISHED" if finished else ("PAUSED" if not autorun else ("MANUAL OVERRIDE" if manual_steer is not None else "AUTO -> STABILIZING"))
            lane_lbl = "LEFT" if state.y >= 0 else "RIGHT"
            e_y = state.y - LEFT_LANE_Y
            line1 = f"{mode:18s} | {lane_lbl:5s} ({e_y:+.2f}m, {math.degrees(state.psi):+.1f}°) | {state.v*3.6:4.1f} km/h"
            man_txt = f"{math.degrees(manual_steer):+.1f}°" if manual_steer is not None else "none"
            line2 = f"AutoSteer: {math.degrees(auto_steer):+.1f}° | Manual: {man_txt} | Resets: {resets}"
            screen.blit(font.render(line1, True, (248, 250, 252)), (22, 18))
            screen.blit(small_font.render(line2, True, (74, 222, 128) if manual_steer is None else (250, 204, 21)), (22, 42))

            # Mini steering decision bar inside HUD (center=0, green=autosteer, amber=manual)
            bar_cx, bar_y, bar_hw = 140, 68, 100
            pygame.draw.rect(screen, (30, 41, 59), (bar_cx - bar_hw, bar_y - 4, bar_hw * 2, 8), border_radius=4)
            pygame.draw.line(screen, (148, 163, 184), (bar_cx, bar_y - 6), (bar_cx, bar_y + 6), 1)
            ai_nx = int(bar_cx - (auto_steer / cfg.max_steer) * bar_hw)
            pygame.draw.circle(screen, (74, 222, 128), (ai_nx, bar_y), 5)
            if manual_steer is not None:
                man_nx = int(bar_cx - (manual_steer / cfg.max_steer) * bar_hw)
                pygame.draw.circle(screen, (250, 204, 21), (man_nx, bar_y), 5)
            screen.blit(small_font.render("L|R (Green=AI, Yellow=You)", True, (148, 163, 184)), (bar_cx + bar_hw + 10, bar_y - 7))

            # Phase / Model Dropdown selector
            cur_p = phases[selected_phase]
            pygame.draw.rect(screen, (30, 41, 59), phase_btn, border_radius=8)
            pygame.draw.rect(screen, (100, 116, 139), phase_btn, 1, border_radius=8)
            p_tag = "READY" if cur_p["ready"] else "SIM"
            screen.blit(small_font.render(f"{cur_p['label']} [{p_tag}] ▼", True, (248, 250, 252)), (phase_btn.x + 10, phase_btn.y + 12))
            if dropdown_open:
                for i, p_item in enumerate(phases):
                    ir = pygame.Rect(phase_btn.x, phase_btn.bottom + 4 + i * 32, phase_btn.width, 30)
                    pygame.draw.rect(screen, (15, 23, 42) if i != selected_phase else (37, 99, 235), ir, border_radius=6)
                    pygame.draw.rect(screen, (71, 85, 105), ir, 1, border_radius=6)
                    st_col = (74, 222, 128) if p_item["ready"] else (148, 163, 184)
                    screen.blit(small_font.render(f"{p_item['label']} ({'MODEL' if p_item['ready'] else 'WIP'})", True, st_col), (ir.x + 8, ir.y + 7))

            if finished:
                done_lbl = font.render(" FINISH REACHED (500m) — Click START or press R to run again ", True, (255, 255, 255), (22, 163, 74))
                screen.blit(done_lbl, (12, 92))
            elif offroad_ticks > 0:
                offroad_ticks -= 1
                warn = font.render(" OFF-ROAD DETECTED -> RESET TO 0m ", True, (255, 255, 255), (220, 38, 38))
                screen.blit(warn, (12, 92))

            # Start / Pause button
            btn_col = (217, 119, 6) if autorun else (22, 163, 74)
            pygame.draw.rect(screen, btn_col, start_btn, border_radius=8)
            pygame.draw.rect(screen, (248, 250, 252), start_btn, 2, border_radius=8)
            lbl = font.render("PAUSE" if autorun else "START", True, (255, 255, 255))
            screen.blit(lbl, lbl.get_rect(center=start_btn.center))

            # Bottom track completion progress bar
            pct = min(100.0, max(0.0, (state.x / TRACK_LENGTH_M) * 100.0))
            bar = pygame.Rect(16, h - 38, w - 32, 24)
            pygame.draw.rect(screen, (15, 23, 42), bar, border_radius=6)
            fill_w = int((bar.width - 4) * (pct / 100.0))
            if fill_w > 0:
                pygame.draw.rect(screen, (34, 197, 94), (bar.x + 2, bar.y + 2, fill_w, bar.height - 4), border_radius=5)
            pygame.draw.rect(screen, (100, 116, 139), bar, 1, border_radius=6)
            ptxt = font.render(f"Track Completion: {pct:5.1f}%  ({state.x:5.1f} / {TRACK_LENGTH_M:.0f} m)", True, (248, 250, 252))
            screen.blit(ptxt, ptxt.get_rect(center=bar.center))

            pygame.display.flip()
            if not headless:
                clock.tick(30)
            step_idx += 1
            if steps > 0 and step_idx >= steps:
                break
    finally:
        pygame.quit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified Phase 1-6 GUI launcher.")
    parser.add_argument("--phase", type=int, default=1, choices=range(1, 7), help="Phase to run (1-6)")
    parser.add_argument("--headless", action="store_true", help="Run with dummy SDL video driver")
    parser.add_argument("--steps", type=int, default=0, help="Number of steps before exiting (0 = interactive)")
    args = parser.parse_args(argv)
    if args.phase != 1:
        from phases import run_phase
        return run_phase(args.phase, headless=args.headless, steps=args.steps)
    run_demo(headless=args.headless, steps=args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
