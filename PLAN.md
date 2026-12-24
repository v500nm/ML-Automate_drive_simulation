# Self-Driving Car Sim: Phase-wise ML Plan

Executor: local ~30B coding model (40K context). One task card per session.

| Phase | Track / World                 | What is learned                                  | Result                              |
| ----- | ----------------------------- | ------------------------------------------------ | ----------------------------------- |
| 1     | Straight road                 | CNN detects road offset and heading              | You steer away, it re-centres       |
| 2     | NASCAR-style oval             | Neural network policy (PPO)                      | Car drives itself                   |
| 3     | Generated Monza-style circuit | PPO with speed, grip and race line               | Fast, clean laps with 8 gears       |
| 4     | Multi-car circuit racing      | Competitive overtaking, collision & off-road avoidance | Autonomous racers overtake & win    |
| 5     | Custom roads & intersections  | Signal rules, custom speed, Clear vs Traffic mode | Safe cruising, stopping & overtaking |
| 6     | City graph (A→B + hazards)    | Traffic-aware shortest path, jaywalking & crash physics | Full A→B autonomous navigation      |

---

## 0. Rules for the executor

1. Do **one task** only. Edit only the files listed under **Files**.
2. `tests/` and `docs/SPEC.md` are **read-only**. Never edit, skip or weaken a test.
3. Finish by running the **Check** command and pasting its real output.
4. If a check fails after 3 attempts, stop and reply `BLOCKED: <reason>`.
5. Never claim PASS without output from this session.
6. No new dependencies. No file over 250 lines. No unrelated refactoring.
7. Do not start long training runs. Write the script, run its `--smoke` mode (under 2 minutes), and give the human the full command.
8. **Phase isolation:** Keep every phase (`1..6`) independently runnable via `phases/` and `car-demo --phase <N>`. Never break an earlier phase when implementing a later phase.

Reply format:

```
TASK: T<n>
STATUS: PASS | FAIL | BLOCKED
FILES CHANGED: ...
CHECK OUTPUT: ...
NOTES: ...
```

## 1. Stack and layout

Python 3.11+, numpy, scipy, torch (CPU), gymnasium, stable-baselines3, pygame, pytest. Custom 2D simulator; do not use CarRacing or highway-env. Train with `device="cpu"`.

```
sim/    config.py car.py track.py sensors.py gearbox.py raceline.py render.py
ai/     detector.py controller.py env.py train_ppo.py evaluate.py
apps/   demo_p1.py demo_p2.py demo_p3.py
tests/  (read-only)
docs/   SPEC.md (sections 0-2 of this plan)
models/ data/ (git-ignored)
```

## 2. Frozen conventions

- Units: metres, seconds, radians, m/s. `dt = 0.05`.
- Heading is counter-clockwise from +x. Positive steer = turn left.
- `e_y > 0`: car is left of centre. `e_psi > 0`: car points left of the road direction.
- Action: `[steer, pedal]`, each in [-1, 1]. Negative pedal = brake.
- All randomness takes an explicit seed.
- **No cheating:** the detector and policy observe only what their task card lists. True map values are used only for labels, reward, termination and metrics.

Interfaces:

```python
@dataclass
class CarState: x, y, psi, v, steer, gear, rpm, skid: bool, rolled: bool

step(state, action, cfg, dt) -> CarState

class Track:
    centerline: np.ndarray          # (N, 2), closed or open
    width: float
    mask: np.ndarray                # bool, True = road, 1 m per pixel
    def is_road(self, xy) -> np.ndarray
    def frenet(self, x, y, psi) -> tuple[s, e_y, e_psi]
```

---

## Phase 1: Straight road, detection and auto-centre

### T0. Scaffold

- **Files:** layout above, `requirements.txt`, `.gitignore`
- **Build:** empty modules; copy sections 0-2 into `docs/SPEC.md`.
- **Check:** `pytest -q` collects without import errors.

### T1. Config and basic car

- **Files:** `sim/config.py`, `sim/car.py`
- **Build:** kinematic bicycle model. Wheelbase 2.8, max steer 0.35, steer rate 1.5 rad/s, width 2.0. Phase 1 pedal: `accel = 8 * pedal`, speed 0-30 m/s.
- **Check:** zero steer keeps `y` constant for 100 steps. Constant steer 0.1 at 10 m/s gives radius 2.8/tan(0.1) within 2%.

### T2. Straight track

- **Files:** `sim/track.py`
- **Build:** straight road 500 m long, 10 m wide, with `mask`, `is_road`, `frenet`.
- **Check:** points at y = 0 and y = 4.9 are road; y = 5.1 is not. `frenet` returns known offsets within 0.05.

### T3. Renderer and manual driving

- **Files:** `sim/render.py`, `apps/demo_p1.py`
- **Build:** top-down pygame view following the car. Arrows steer and throttle, R resets, Esc quits. HUD: speed, `e_y`, `e_psi`. Support `--headless --steps N`.
- **Check:** `python -m apps.demo_p1 --headless --steps 100` exits 0.

### T4. Road detector (first ML model)

- **Files:** `sim/sensors.py`, `ai/detector.py`
- **Build:**
  - `ego_patch(track, state)`: 64x64 image of the mask, 0-32 m ahead and ±16 m sideways.
  - Dataset: 20,000 samples with `e_y` in ±4 m and `e_psi` in ±20°, plus pixel noise and brightness jitter. Seeded train/validation split 90/10.
  - CNN with 3 conv layers, under 100k parameters, output `[e_y, e_psi]`.
  - CLI: `--train`, `--smoke`. Log per-epoch `epoch,train_loss,val_mae_ey,val_mae_epsi` to `logs/detector_metrics.csv`.
- **Check:** validation MAE below 0.15 m and 1.5°. Model saved to `models/detector.pt`.

### T5. Auto-centre assist

- **Files:** `ai/controller.py`, `apps/demo_p1.py`
- **Build:** `steer = clip((-e_psi - atan(k*e_y/(v+1))) / 0.35, -1, 1)` with `k = 1.0`, using **detector outputs only**. While Left/Right is held, the human steers. On release the AI takes over. A toggles assist.
- **Check:** from `e_y = 3`, `e_psi = 15°`, 20 m/s: `|e_y| < 0.3` within 5 s and stays there for 10 s. Same from the mirrored start.

**Phase 1 gate (manual):** push the car left and right several times. It returns to centre without growing oscillation.

---

## Phase 2: NASCAR-style oval, neural network driving

### T6. Oval generator

- **Files:** `sim/track.py`
- **Build:** stadium oval, two 578.7 m straights and two 180° turns of radius 200 m, width 15 m, counter-clockwise, plus a `reverse` flag. Flat (no banking).
- **Check:** length 2414 ±3 m; loop closes within 0.5 m; `frenet` wraps correctly at the start line.

### T7. Ray sensors

- **Files:** `sim/sensors.py`
- **Build:** `cast_rays(mask, state)` at angles `[-90,-60,-45,-30,-15,-7,0,7,15,30,45,60,90]` degrees, step 1 m, maximum 200 m, vectorised numpy. Returns distance/200.
- **Check:** on the straight track centre, ±90° rays read 5 ±1 m. 1,000 calls take under 2 s.

### T8. Gym environment

- **Files:** `ai/env.py`
- **Build:**
  - Observation: 13 rays, `v/95`, `steer/0.35`, `yaw_rate`. **No map values.**
  - Speed range 0-70 m/s. Random start position, direction, `e_y` ±3 m, `e_psi` ±10°.
  - Reward per step: `0.1*progress_m - 0.05*|e_y|/(width/2)`; -10 and terminate when off road. Truncate at 2,000 steps.
- **Check:** `stable_baselines3.common.env_checker.check_env` passes; same seed gives identical rollouts.

### T9. PPO training

- **Files:** `ai/train_ppo.py`
- **Build:** PPO, MLP [64, 64], 8 parallel envs, `--steps` (default 1,000,000), `--smoke`, TensorBoard logs + CSV logger (`logs/ppo_progress.csv`), checkpoint every 100k steps, `--resume`.
- **Check:** smoke run finishes and saves `models/p2_smoke.zip`.

### T10. Evaluate and demo

- **Files:** `ai/evaluate.py`, `apps/demo_p2.py`
- **Build:** evaluate 10 fixed seeds (5 per direction); write laps, off-road count and mean speed to JSON. Demo draws rays and lets arrow keys disturb the car.
- **Check (after human trains):** at least 9/10 episodes complete 3 laps without leaving the road.

---

## Phase 3: Monza-style circuit, racing

### T11. Circuit generator

- **Files:** `sim/track.py`
- **Build:** the system builds the circuit from this segment list. `S length`; `A radius degrees` (+ left, - right). Start at (0, 0), heading 0, width 12 m, point spacing 2 m.

```python
MONZA = [("S",762.9), ("A",25,-80), ("A",30,80),                 # first chicane
         ("S",242.9), ("A",300,-80),                             # Curva Grande
         ("S",442.5), ("A",35,55), ("A",35,-55),                 # Roggia
         ("S",272.5), ("A",75,-75),                              # Lesmo 1
         ("S",221.3), ("A",45,-70),                              # Lesmo 2
         ("S",277.8), ("A",600,15),
         ("S",613.9), ("A",60,55), ("A",90,-75), ("A",150,30),   # Ascari
         ("S",856.1), ("A",130,-160),                            # Parabolica
         ("S",612.9)]
```

This is a simplified approximation, not survey data.

- **Check:** length 5793 ±5 m; closure error under 1 m; net heading -360°; no non-adjacent road sections overlap.

### T12. Race line and speed profile

- **Files:** `sim/raceline.py`
- **Build:**
  - Resample the centreline every 5 m. Move each point by `a_i` along its normal, `|a_i| <= 5`, minimising squared second differences: `scipy.optimize.lsq_linear(..., method="bvls", max_iter=5000)`. The default solver can stop early.
  - Speed limit from curvature `k`: `v² = mu_eff*m*g / (m*|k| - mu_eff*0.5*rho*ClA)`; if the denominator is <= 0, use 95 m/s. `mu_eff = min(mu, track_w/(2*h_cg))`.
  - Forward pass (power and grip limited) and backward pass (braking), friction circle applied, two laps to settle.
  - Save points, curvature, target speed and reference time `T_ref`.
- **Check:** race line stays on road; its maximum curvature and its lap time are lower than the centreline's. Expect about 81 s against 90 s.

### T13. 8-speed gearbox

- **Files:** `sim/gearbox.py`
- **Build:**
  - Speed at 12,000 rpm for gears 1-8 (km/h): `95,125,160,195,230,265,300,340`. `rpm = max(4000, 12000*v/v_gear)`.
  - Power fraction, linear interpolation: rpm `4000,7000,9000,10500,12000` -> `0.45,0.70,0.90,1.00,0.93`.
  - Upshift above 11,500 rpm. Downshift below 7,800 rpm only if the lower gear would be under 11,000.
  - 0.2 s between shifts; zero drive for the one step of a shift. Manual mode: Q down, E up, refusing any downshift that exceeds 12,000 rpm.
- **Check:** full throttle from rest goes 1 to 8 in order with no downshift.

### T14. Dynamics: speed, skid, rollover

- **Files:** `sim/car.py`, `sim/config.py` (keep Phase 1-2 mode behind `cfg.arcade=True`)
- **Build:** `m=800, P=560000, mu=1.6, rho=1.225, ClA=3.0, CdA=1.2, g=9.81, track_w=1.6, h_cg=0.3`

```
N_m    = g + 0.5*rho*ClA*v**2/m            # normal load per kg
G      = mu * N_m                          # grip limit
drive  = pedal*P*p(rpm)/(m*max(v,10))  if pedal > 0  else  pedal*G
a_tyre = clip(drive, -G, G)                # drive > G means wheelspin (skid)
a_long = a_tyre - 0.5*rho*CdA*v**2/m
a_req  = v**2 * tan(steer) / wheelbase
a_max  = sqrt(max(G**2 - a_tyre**2, 0))
a_lat  = clip(a_req, -a_max, a_max)        # |a_req| > a_max means skid (understeer)
yaw    = a_lat / v   (use v*tan(steer)/wheelbase when v < 1)
roll   : |a_lat| > N_m*track_w/(2*h_cg) for 4 steps in a row -> rolled
```

With `h_cg=0.3` the car slides before it can roll. That is correct for a low racing car. Use `h_cg=0.6` to demonstrate rollover. Oversteer is not modelled.

- **Check:** full-throttle top speed 310-335 km/h. At 60 m/s with full steer, `skid` is True. At 40 m/s with full steer: `h_cg=0.6` rolls within 1 s, `h_cg=0.3` never rolls.

### T15. Scripted baseline driver (no ML)

- **Files:** `ai/controller.py`
- **Build:** pure-pursuit steering on the race line, pedal tracking `0.9 * target speed`. Lane-hold mode: keys 1/2/3 select offset +3/0/-3 m from centre.
- **Check:** one Monza lap, no off-road or rollover, under `1.3 * T_ref`. **If this fails, fix the simulator before training anything.**

### T16. Racing environment

- **Files:** `ai/env.py`
- **Build:**
  - Observation: rays, speed, rpm, gear, steer, yaw rate, skid flag, offset and heading error to the race line, race-line curvature and target speed at 10, 25, 50, 100, 150, 200 m ahead. The race line is the car's memorised map; rays are live detection.
  - Action `[steer, pedal]`; gearbox stays automatic.
  - Reward: `0.1*progress_m - 0.02*|race_line_offset| - 0.01*max(0, v-v_target) - 0.2*skid`; off road -20, rollover -50, both terminate.
- **Check:** `check_env` passes; baseline driver earns more reward than a random policy.

### T17. Curriculum training

- **Files:** `ai/train_ppo.py`
- **Build:** `--stage a|b|c`, each resuming the previous one.
  - a: random ovals and gentle tracks
  - b: Monza, random starts, speed capped at 150 km/h
  - c: full speed, `mu` randomised 1.4-1.7
  - MLP [128, 128]; 3-5 million steps total.
- **Fallback:** if stage c stalls, train residual PPO: `action = baseline + 0.3*policy`.
- **Check:** smoke run of each stage completes and resumes correctly.

### T18. Final evaluation and demo

- **Files:** `ai/evaluate.py`, `apps/demo_p3.py`
- **Build:** HUD with speed, gear, rpm, SKID, ROLLOVER and lap time; draws race line and rays. Keys: A AI/manual, B baseline/PPO, H toggle `h_cg`, R reset.
- **Check (after human trains):** at least 8/10 seeds finish a clean lap; median lap <= `1.15 * T_ref`. Report actual numbers even if they miss.

---

## Phase 4: Multi-Agent Autonomous Racers & Overtaking

### T19. Multi-car collision & proximity sensors

- **Files:** `sim/traffic.py`, `sim/sensors.py`
- **Build:** Multi-car state manager (`4–8` racers) with 2D oriented bounding-box / circle collision detection (`collide_cars`) and relative radar (`nearest_ahead_dist`, `nearest_ahead_rel_v`, `left_clear`, `right_clear`).
- **Check:** Overlapping cars trigger `collision=True`; side-by-side cars in adjacent lanes report `collision=False`.

### T20. Competitive multi-racer environment

- **Files:** `ai/multi_env.py`
- **Build:** Multi-agent/self-play racing env on Oval & Monza. Observation includes rays, speed, race-line offset, and 4 nearest opponent vectors. Reward: `+0.1*progress_m + 5.0*overtake_bonus - 30.0*collision - 20.0*off_road`.
- **Check:** `check_env` passes; zero crashes in 500-step random rollout.

### T21. Multi-racer PPO training

- **Files:** `ai/train_ppo.py`
- **Build:** `--phase 4` mode training competitive overtaking policy against scripted/past-checkpoint opponents, logging `logs/ppo_p4_racers.csv` and saving `models/p4_racers.zip`.
- **Check:** `--phase 4 --smoke` completes and saves `models/p4_racers.zip`.

### T22. Multi-racer race demo

- **Files:** `apps/demo_p4.py`
- **Build:** Live multi-car race HUD showing race rank (`1st..N`), overtakes, lap times, collision/off-road counters, and car-to-car proximity lines.
- **Check:** `python -m apps.demo_p4 --headless --steps 100` exits `0`.

---

## Phase 5: Custom Road Builder, Signals, Speed Control & Traffic Mode

### T23. Custom road & intersection constructor

- **Files:** `sim/road_builder.py`
- **Build:** Composable road graph builder supporting straight/curved segments, 2-lane/4-lane roads, 4-way intersections, stop lines, and interactive save/load JSON (`data/custom_roads/`).
- **Check:** Builds a connected 4-way intersection graph; `is_road` and lane-center queries pass unit tests.

### T24. Traffic signal rules & compliance

- **Files:** `sim/signals.py`
- **Build:** Timed `GREEN -> YELLOW -> RED` intersection controllers (`SignalGroup`), stop-line distance detection, and red-light violation tracking.
- **Check:** Car approaching `RED` within braking distance stops before the stop line; proceeds on `GREEN`.

### T25. Custom speed, acceleration/deceleration & Clear/Traffic modes

- **Files:** `ai/controller.py`, `sim/traffic.py`
- **Build:**
  - User-selectable target speed (`10–120 km/h`) with smooth longitudinal acceleration/deceleration (`PID` + comfort jerk cap).
  - **`CLEAR` mode:** free cruise at target speed.
  - **`TRAFFIC` mode:** adaptive car-following (IDM safe headway) + automatic lane-change overtake when slower traffic blocks the lane and adjacent lane is clear.
- **Check:** In `TRAFFIC` mode, ego car slows behind a slow leader, then safely overtakes when adjacent lane is clear.

### T26. Custom road & traffic demo

- **Files:** `apps/demo_p5.py`
- **Build:** Interactive road-builder + signal + speed slider + `CLEAR / TRAFFIC` mode toggle demo.
- **Check:** `python -m apps.demo_p5 --headless --steps 100` exits `0`.

---

## Phase 6: A→B Shortest Path, Jaywalking, Full Collision Physics & Unified GUI

### T27. A→B point selection & traffic-weighted shortest path

- **Files:** `ai/router.py`, `sim/road_builder.py`
- **Build:** Clickable **Point A (start)** and **Point B (destination)** on the road graph; dynamic **A* / Dijkstra shortest-path** planner weighted by live edge traffic density (`edge_cost = length * (1 + congestion_factor)`), re-routing automatically when congestion spikes.
- **Check:** Picks faster uncongested detour over a congested direct edge; reaches Point B within `2 m`.

### T28. Jaywalking & hazard physics + emergency detection

- **Files:** `sim/hazards.py`, `sim/car.py`
- **Build:**
  - Sudden **jaywalker / pedestrian crossing** events across active lanes with configurable spawn rate.
  - Full **2D impulse collision physics** (momentum exchange, damage/impact speed, post-collision stop) and forward hazard TTC (time-to-collision) emergency braking / swerve detection.
- **Check:** Sudden jaywalker inside TTC triggers emergency braking and avoids impact at `<= 50 km/h`.

### T29. Full city navigation policy & evaluation

- **Files:** `ai/train_ppo.py`, `ai/evaluate.py`
- **Build:** `--phase 6` combining A→B route following, signal compliance, traffic overtaking, and jaywalker evasion (`models/p6_city.zip`, `logs/ppo_p6_city.csv`).
- **Check:** `--phase 6 --smoke` saves `models/p6_city.zip`; 10-seed eval reports A→B arrival rate, signal compliance, and zero-collision rate.

### T30. Unified `car-demo` Phase & Model Switcher

- **Files:** `apps/demo_gui.py`
- **Build:** Add a **Phase / Model Dropdown** (`Phase 1` through `Phase 6`) in `car-demo` (`apps/demo_gui.py`) so the user can switch live between all 6 simulation modes and load each phase's trained model (`detector.pt`, `p2_smoke.zip`, `p3`, `p4_racers.zip`, `p5_traffic.zip`, `p6_city.zip`) with one click.
- **Check:** `car-demo --headless --steps 50` and `pytest -q tests/test_demo_gui.py` pass with dropdown switching verified.

---

## 3. How to test your local model (human)

**Before the run**

1. Write `tests/test_tN.py` from each card's **Check** lines. Use a stronger model to draft them if you like, but review them yourself.
2. Commit, then make `tests/` and `docs/SPEC.md` read-only.

**Per task**, in a fresh session:

```
Read docs/SPEC.md. Do task T<n> below and nothing else.
<paste the task card>
```

Then verify yourself: run `pytest -q`, check `git diff --stat` against **Files**, and commit only on PASS.

**Scorecard**

| Task | Passed on try (1/2/3/fail) | Scope violations | False PASS claims | Human fixes |
| ---- | -------------------------- | ---------------- | ----------------- | ----------- |
| T0   |                            |                  |                   |             |
| ...  |                            |                  |                   |             |

Suggested bar: at least 80% of tasks pass within 3 tries, with 0 scope violations and 0 false PASS claims.

**Reading the results:** the training targets in T10 and T18 are goals that have not been proven by a trained model. If tests pass but training misses a target, tune reward or step count before blaming the executor.