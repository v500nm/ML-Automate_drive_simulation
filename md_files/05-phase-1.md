# Phase 1 Documentation — Straight Road

## Summary
Teach a CNN to perceive lateral offset and heading error from a top-down road view, then use it for auto-centre assist on a straight road.

---

## Task Cards

### T0. Scaffold

**Goal:** Set up project structure and dependencies.

**Files:**
- `sim/__init__.py` — empty
- `ai/__init__.py` — empty
- `apps/__init__.py` — empty
- `requirements.txt` — list of dependencies
- `.gitignore` — models/, data/, __pycache__/, etc.
- `docs/SPEC.md` — copy of sections 0–2 from plan.md

**Build Steps:**
1. Create directory structure per section 1 of plan
2. Write `requirements.txt` with: numpy, scipy, torch, gymnasium, stable-baselines3, pygame, pytest
3. Write `.gitignore` excluding models/, data/, __pycache__/, .pytest_cache/, *.pt, *.zip
4. Copy sections 0–2 of plan to `docs/SPEC.md`
5. Create empty `__init__.py` files in sim/, ai/, apps/

**Check:** `pytest -q` collects tests without import errors.

---

### T1. Config and Basic Car

**Goal:** Implement kinematic bicycle model with configurable parameters.

**Files:**
- `sim/config.py`
- `sim/car.py`

**Build Steps:**
1. **config.py:** Define dataclass Config with:
   - `wheelbase = 2.8`
   - `max_steer = 0.35`
   - `steer_rate = 1.5`
   - `car_width = 2.0`
   - `dt = 0.05`
   - `max_speed = 30.0` (Phase 1)
   - `pedal_accel = 8.0` (Phase 1)
2. **car.py:** Implement `step(state, action, cfg, dt)` function:
   - Input: `CarState`, action `[steer, pedal]`, config, dt
   - Apply steer rate limiting
   - Bicycle model: `psi += v * tan(steer) / wheelbase * dt`
   - `x += v * cos(psi) * dt`
   - `y += v * sin(psi) * dt`
   - Speed: `v = clip(v + pedal * pedal_accel * dt, 0, max_speed)`
   - Output: updated `CarState`

**Check:**
- Zero steer keeps `y` constant for 100 steps
- Constant steer 0.1 at 10 m/s gives radius 2.8/tan(0.1) within 2%

---

### T2. Straight Track

**Goal:** Create a straight road track with mask and Frenet coordinate support.

**Files:**
- `sim/track.py`

**Build Steps:**
1. Define `StraightTrack` class:
   - `centerline`: 500 points along (0, 0) → (500, 0)
   - `width = 10.0`
   - `mask`: bool array where road pixels are True
2. Implement `is_road(xy)` — checks if points are within road width
3. Implement `frenet(x, y, psi)`:
   - `s` = projection onto centreline (x coordinate for straight)
   - `e_y` = y - centreline_y
   - `e_psi` = psi - centreline_heading (0 for straight)

**Check:**
- Points at y = 0 and y = 4.9 are on road
- y = 5.1 is not on road
- `frenet` returns known offsets within 0.05

---

### T3. Renderer and Manual Driving

**Goal:** Interactive Pygame demo for manual driving.

**Files:**
- `sim/render.py`
- `apps/demo_p1.py`

**Build Steps:**
1. **render.py:** Top-down rendering:
   - Draw track mask as background
   - Draw car as rectangle (rotated by psi)
   - Camera follows car
   - Optional: draw road edges, centreline
2. **demo_p1.py:** Main loop:
   - Arrow keys: steer and throttle
   - R: reset car to centre
   - Esc: quit
   - HUD: speed, e_y, e_psi
   - Support `--headless --steps N` flags

**Check:**
- `python -m apps.demo_p1 --headless --steps 100` exits 0

---

### T4. Road Detector (First ML Model)

**Goal:** Train a CNN to predict lateral offset and heading error from road images.

**Files:**
- `sim/sensors.py`
- `ai/detector.py`

**Build Steps:**
1. **sensors.py:** `ego_patch(track, state)`:
   - Extract 64×64 crop of track mask centred on car
   - Region: 0–32 m ahead, ±16 m sideways
2. **detector.py:**
   - Dataset generator: 20,000 samples
     - e_y ∈ [-4, 4], e_psi ∈ [-20°, 20°]
     - Pixel noise + brightness jitter
     - Seeded 90/10 train/val split
   - CNN model: 3 conv layers, < 100k params, output [e_y, e_psi]
   - CLI: `--train` (full training), `--smoke` (quick validation)
   - Save model to `models/detector.pt`

**Check:**
- Validation MAE < 0.15 m for e_y
- Validation MAE < 1.5° for e_psi
- Model saved to `models/detector.pt`

---

### T5. Auto-Centre Assist

**Goal:** Combine detector output with steering controller for autonomous lane keeping.

**Files:**
- `ai/controller.py`
- `apps/demo_p1.py` (updated)

**Build Steps:**
1. **controller.py:** `auto_centre(state, detector, v)`:
   - Get detector prediction: `[e_y, e_psi]`
   - Compute: `steer = clip((-e_psi - atan(k*e_y/(v+1))) / 0.35, -1, 1)`
   - k = 1.0
2. **demo_p1.py** (updated):
   - Left/Right arrow: human steer (takes priority)
   - On release: AI takes over
   - A key: toggle AI assist
   - HUD shows AI vs manual status

**Check:**
- From e_y = 3, e_psi = 15°, v = 20 m/s: |e_y| < 0.3 within 5 s
- Stays within 0.3 for 10 s
- Mirrored start (e_y = -3, e_psi = -15°) gives same behaviour

---

## Phase 1 Gate

**Manual verification:**
- Push the car left and right several times during auto-centre
- Car should return to centre without growing oscillation

## Phase 1 Dependencies

```
T0 → T1 → T2 → T3
           ↓      ↓
         T4 → T5
```
