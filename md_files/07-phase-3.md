# Phase 3 Documentation — Monza-Style Circuit

## Summary
Full racing simulation with circuit generation, race line optimisation, 8-speed gearbox, realistic dynamics, and curriculum-trained PPO.

---

## Task Cards

### T11. Circuit Generator

**Goal:** Build a Monza-style circuit from a segment list.

**Files:**
- `sim/track.py` (append `CircuitTrack` class)

**Build Steps:**
1. Define segment types:
   - `("S", length)` — straight segment
   - `("A", length, radius_degrees)` — arc (+ left, - right)
2. Define MONZA segment list:
```python
MONZA = [
    ("S", 762.9), ("A", 25, -80), ("A", 30, 80),    # first chicane
    ("S", 242.9), ("A", 300, -80),                   # Curva Grande
    ("S", 442.5), ("A", 35, 55), ("A", 35, -55),    # Roggia
    ("S", 272.5), ("A", 75, -75),                    # Lesmo 1
    ("S", 221.3), ("A", 45, -70),                    # Lesmo 2
    ("S", 277.8), ("A", 600, 15),
    ("S", 613.9), ("A", 60, 55), ("A", 90, -75), ("A", 150, 30),  # Ascari
    ("S", 856.1), ("A", 130, -160),                  # Parabolica
    ("S", 612.9),
]
```
3. Generate centreline:
   - Start at (0, 0), heading 0
   - Iterate through segments, spacing 2 m
   - Straights: advance in current heading
   - Arcs: advance along circle arc of given radius
4. Generate mask from centreline and width (12 m)
5. Implement `is_road(xy)` and `frenet(x, y, psi)`
6. Handle closure: verify start ≈ end within tolerance

**Check:**
- Length = 5793 ± 5 m
- Closure error < 1 m
- Net heading change = -360° (or +360°)
- No non-adjacent road sections overlap

---

### T12. Race Line and Speed Profile

**Goal:** Compute optimal racing line and target speed profile.

**Files:**
- `sim/raceline.py`

**Build Steps:**
1. **Line optimisation:**
   - Resample centreline every 5 m
   - For each point, compute normal direction
   - Offset each point by `a_i` along normal, `|a_i| ≤ 5`
   - Optimise: minimise squared second differences of `a_i`
   - Constraint: offset stays on road (use BoundedVariableLSQ)
   - Solver: `scipy.optimize.lsq_linear(..., method="bvls", max_iter=5000)`
2. **Speed limit from curvature:**
```
v² = μ_eff × m × g / (m × |κ| - μ_eff × 0.5 × ρ × Cl_A)
if denominator ≤ 0: v = 95 m/s
μ_eff = min(μ, track_w / (2 × h_cg))
```
3. **Speed profile (two passes):**
   - Forward pass: integrate acceleration limits (power-limited)
   - Backward pass: integrate braking limits (grip-limited)
   - Apply friction circle: `a_lat² + a_long² ≤ G²`
   - Repeat 2 laps to settle
4. **Output:**
   - Race line points
   - Curvature at each point
   - Target speed at each point
   - Reference lap time T_ref

**Check:**
- Race line stays on road
- Race line max curvature < centreline max curvature
- Race line lap time < centreline lap time
- Expected: ~81 s race line vs ~90 s centreline

---

### T13. 8-Speed Gearbox

**Goal:** Simulate realistic 8-speed sequential gearbox.

**Files:**
- `sim/gearbox.py`

**Build Steps:**
1. Define gear ratios (speed at 12,000 rpm in km/h):
```python
GEAR_SPEEDS = [95, 125, 160, 195, 230, 265, 300, 340]  # gears 1-8
```
2. RPM calculation:
```python
rpm = max(4000, 12000 * v / v_gear)
```
3. Power curve (piecewise linear interpolation):
```python
rpm_points = [4000, 7000, 9000, 10500, 12000]
power_fractions = [0.45, 0.70, 0.90, 1.00, 0.93]
```
4. Shift logic:
   - Upshift: rpm > 11,500
   - Downshift: rpm < 7,800 AND lower gear rpm < 11,000
   - Prevent downshift exceeding 12,000 rpm
5. Shift delay: 0.2 s (one step at dt=0.05)
   - During shift: zero drive
6. Manual mode: Q = downshift, E = upshift
   - Refuse any shift exceeding 12,000 rpm

**Check:**
- Full throttle from rest: gears 1→8 in order, no downshift

---

### T14. Dynamics: Speed, Skid, Rollover

**Goal:** Upgrade car dynamics to full racing model with force coupling.

**Files:**
- `sim/car.py` (add racing mode)
- `sim/config.py` (add racing parameters)

**Build Steps:**
1. **New physics parameters:**
```
m = 800 kg
P = 560,000 W (750 hp)
μ = 1.6
ρ = 1.225 kg/m³
Cl_A = 3.0
Cd_A = 1.2
g = 9.81 m/s²
track_w = 1.6 m (half-track width)
h_cg = 0.3 m (default), 0.6 m (demo rollover)
```
2. **Normal load (aerodynamic downforce):**
```python
N_m = g + 0.5 * ρ * Cl_A * v² / m
```
3. **Grip limit:**
```python
G = μ * N_m
```
4. **Longitudinal force:**
```python
if pedal > 0:
    drive = pedal * P * p(rpm) / (m * max(v, 10))
else:
    drive = pedal * G
a_tyre = clip(drive, -G, G)
a_long = a_tyre - 0.5 * ρ * Cd_A * v² / m
```
5. **Lateral force with friction circle:**
```python
a_req = v² * tan(steer) / wheelbase
a_max = sqrt(max(G² - a_tyre², 0))
a_lat = clip(a_req, -a_max, a_max)  # skid if clipped
```
6. **Yaw rate:**
```python
yaw = a_lat / v if v >= 1 else v * tan(steer) / wheelbase
```
7. **Rollover check:**
```python
roll_threshold = N_m * track_w / (2 * h_cg)
if |a_lat| > roll_threshold for 4 consecutive steps:
    rolled = True
```
8. Flag: keep Phase 1–2 mode behind `cfg.arcade=True`

**Check:**
- Full-throttle top speed: 310–335 km/h
- At 60 m/s, full steer → skid = True
- At 40 m/s, full steer: h_cg=0.6 rolls within 1 s
- At 40 m/s, full steer: h_cg=0.3 never rolls

---

### T15. Scripted Baseline Driver (No ML)

**Goal:** Create a non-ML baseline to validate the simulator.

**Files:**
- `ai/controller.py` (add `BaselineDriver` class)

**Build Steps:**
1. **Pure pursuit steering:**
   - Look ahead on race line at distance d
   - Compute steering angle from car position to look-ahead point
   - Steer toward optimal racing line
2. **Pedal tracking:**
   - Target speed from race line speed profile
   - Pedal = 0.9 × (target_speed / max_speed)
3. **Lane-hold modes:**
   - Key 1: offset +3 m from centre (right side)
   - Key 2: offset 0 m (centre)
   - Key 3: offset -3 m (left side)
4. **Output:** `[steer, pedal]` action

**Check:**
- One Monza lap: no off-road, no rollover
- Lap time < 1.3 × T_ref
- **Critical:** If this fails, fix simulator before any ML training

---

### T16. Racing Environment

**Goal:** Gymnasium environment for Phase 3 PPO training.

**Files:**
- `ai/env.py` (add `RacingEnv` class)

**Build Steps:**
1. **Observation space:**
```
13 ray distances
1 speed (normalised)
1 RPM (normalised)
1 gear
1 steer (normalised)
1 yaw rate
1 skid flag
1 race line offset
1 race line heading error
1 race line curvature
6 future target speeds (at 10, 25, 50, 100, 150, 200 m ahead)
```
2. **Race line as "memorised map":**
   - Car finds nearest point on race line centreline
   - Retrieves curvature, target speed at offset positions
3. **Reward:**
```python
reward = 0.1 * progress_m
        - 0.02 * |race_line_offset|
        - 0.01 * max(0, v - v_target)
        - 0.2 * skid
```
4. **Termination:**
   - Off road: reward = -20, done = True
   - Rollover: reward = -50, done = True
   - Standard truncation

**Check:**
- `check_env(env)` passes
- Baseline driver earns more reward than random policy

---

### T17. Curriculum Training

**Goal:** Train PPO with progressive difficulty.

**Files:**
- `ai/train_ppo.py` (add curriculum support)

**Build Steps:**
1. **CLI argument:** `--stage a|b|c`
2. **Stage a — Random ovals:**
   - Track: random oval parameters (different radii, lengths)
   - Gentle curves only
   - Resume to stage b
3. **Stage b — Monza, speed capped:**
   - Track: Monza circuit
   - Random start positions
   - Speed capped at 150 km/h
   - Resume to stage c
4. **Stage c — Full racing:**
   - Track: Monza circuit
   - Full speed
   - Friction coefficient μ randomised: 1.4–1.7
5. **Network:** MLP [128, 128]
6. **Total steps:** 3,000,000 – 5,000,000
7. **Fallback:** If stage c stalls:
```python
action = baseline_driver_action + 0.3 × PPO_policy_action
```

**Check:**
- Smoke run of each stage completes
- Stages resume correctly from checkpoints

---

### T18. Final Evaluation and Demo

**Goal:** Comprehensive evaluation and full-featured racing demo.

**Files:**
- `ai/evaluate.py` (add racing evaluation)
- `apps/demo_p3.py`

**Build Steps:**
1. **evaluate.py (racing):**
   - Load final PPO model
   - Run 10 seeds (5 per direction)
   - Record: lap times, off-road events, rollovers, mean speed
   - Write to JSON: `evaluations/p3_results.json`
2. **demo_p3.py:**
   - Full HUD: speed, gear, RPM, SKID, ROLLOVER, lap time
   - Draw race line on track
   - Draw ray lines from car
   - Key bindings:
     - A: toggle AI / manual
     - B: toggle baseline / PPO
     - H: toggle h_cg (0.3 / 0.6 for rollover demo)
     - R: reset
     - Esc: quit

**Check (after human trains):**
- At least 8/10 seeds finish a clean lap
- Median lap time ≤ 1.15 × T_ref
- Report actual numbers even if targets are missed

---

## Phase 3 Dependencies

```
T11 → T12 → T13 → T14 → T15 → T16 → T17 → T18
```

## Phase 3 Key Parameters

| Parameter          | Value                        |
| ------------------ | ---------------------------- |
| Track width        | 12 m                         |
| Segment spacing    | 2 m                          |
| Race line offset   | ±5 m from centre             |
| Race line sample   | Every 5 m                    |
| Gear speeds (km/h) | 95, 125, 160, 195, 230, 265, 300, 340 |
| Upshift RPM        | > 11,500                     |
| Downshift RPM      | < 7,800                      |
| Shift delay        | 0.2 s                        |
| Car mass           | 800 kg                       |
| Power              | 560,000 W                    |
| h_cg default       | 0.3 m                        |
| h_cg demo          | 0.6 m                        |

## Phase 3 Common Failure Modes

1. **Circuit doesn't close** — check arc radius sign and cumulative heading
2. **Race line goes off road** — tighten BLSQ constraints or reduce max offset
3. **Top speed too low** — check power curve or drag coefficient
4. **PPO doesn't converge in stage c** — try residual fallback or reduce μ range
5. **Baseline driver hits walls** — reduce look-ahead distance or smooth steering
