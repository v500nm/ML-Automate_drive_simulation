# Phase 2 Documentation — NASCAR-Style Oval

## Summary
Replace the CNN with a PPO neural policy that drives on an oval track using ray sensors.

---

## Task Cards

### T6. Oval Generator

**Goal:** Create a stadium-style oval track.

**Files:**
- `sim/track.py` (append `OvalTrack` class)

**Build Steps:**
1. Define `OvalTrack` class with parameters:
   - Straight length: 578.7 m (each)
   - Turn radius: 200 m (each, 180°)
   - Width: 15 m
   - Direction: counter-clockwise
   - Flag: `reverse` for clockwise mode
2. Generate centreline:
   - Two straight segments + two semi-circular arcs
   - Total length ≈ 2414 m
3. Generate mask from centreline and width
4. Implement `is_road(xy)` and `frenet(x, y, psi)`:
   - Handle wrap-around at start/finish line
   - `s` wraps from track length back to 0

**Check:**
- Length = 2414 ± 3 m
- Loop closes within 0.5 m
- `frenet` wraps correctly at start line

---

### T7. Ray Sensors

**Goal:** Implement efficient ray-cast distance sensors.

**Files:**
- `sim/sensors.py` (add `cast_rays`)

**Build Steps:**
1. Define `cast_rays(mask, state, angles=None)` function:
   - Default angles: `[-90, -60, -45, -30, -15, -7, 0, 7, 15, 30, 45, 60, 90]` degrees
   - Step size: 1 m
   - Max distance: 200 m
2. Implementation:
   - Vectorised numpy: cast all rays in parallel
   - For each ray, trace along direction until hitting non-road or reaching max
   - Return normalised distances: `distance / 200.0`
3. Performance target: 1,000 calls < 2 seconds

**Check:**
- On straight track centre: ±90° rays read 5 ± 1 m
- 1,000 calls take under 2 s

---

### T8. Gym Environment

**Goal:** Wrap the simulator as a gymnasium environment for RL.

**Files:**
- `ai/env.py`

**Build Steps:**
1. Define `OvalEnv(gymnasium.Env)`:
   - Observation space: Box(16,) — 13 rays + speed/95 + steer/0.35 + yaw_rate
   - Action space: Box(2,) — [steer, pedal], each in [-1, 1]
2. `reset(seed=None)`:
   - Random position on track (uniform along centreline)
   - Random direction: ±10° from centreline heading
   - Random initial speed: 0–70 m/s
   - Random e_y: ±3 m, e_psi: ±10°
   - Set seed for reproducibility
3. `step(action)`:
   - Clip action to [-1, 1]
   - Call `sim/car.py` step function
   - Compute new e_y, e_psi, progress
   - Reward: `0.1 * progress_m - 0.05 * |e_y| / (width/2)`
   - Terminate if off road (reward: -10)
   - Truncate at 2,000 steps
4. Info dict: progress_m, e_y, e_psi, is_on_road

**Check:**
- `stable_baselines3.common.env_checker.check_env(env)` passes
- Same seed produces identical rollouts

---

### T9. PPO Training

**Goal:** Train PPO policy to drive on the oval track.

**Files:**
- `ai/train_ppo.py`

**Build Steps:**
1. CLI arguments:
   - `--steps N` (default 1,000,000)
   - `--smoke` (run 1000 steps, save, exit)
   - `--resume` (load latest checkpoint)
   - `--seed N`
2. Training loop:
   - Create 8 parallel environments with different seeds
   - PPO: `stable_baselines3.PPO`
   - Network: MLP [64, 64]
   - Device: CPU
   - TensorBoard logging
   - Checkpoint every 100,000 steps
3. Model saving:
   - Checkpoint: `models/p2_step{N}.zip`
   - Final: `models/p2_final.zip`
   - Smoke: `models/p2_smoke.zip`

**Check:**
- Smoke run finishes and saves `models/p2_smoke.zip`

---

### T10. Evaluate and Demo

**Goal:** Evaluate trained policy and create interactive demo.

**Files:**
- `ai/evaluate.py`
- `apps/demo_p2.py`

**Build Steps:**
1. **evaluate.py:**
   - Load trained model
   - Run 10 episodes: 5 seeds × 2 directions
   - Record: laps completed, off-road count, mean speed
   - Write results to JSON: `evaluations/p2_results.json`
2. **demo_p2.py:**
   - Load trained model
   - Render track, car, and ray lines
   - Arrow keys disturb the car (push left/right)
   - HUD: speed, lap count, ray distances
   - R: reset, Esc: quit

**Check (after human trains):**
- At least 9/10 episodes complete 3 laps
- No episodes leave the road

---

## Phase 2 Dependencies

```
T6 → T7 → T8 → T9 → T10
```

## Phase 2 Key Parameters

| Parameter          | Value            |
| ------------------ | ---------------- |
| Ray angles         | 13 fixed angles  |
| Max ray distance   | 200 m            |
| Observation dim    | 16               |
| PPO network        | [64, 64]         |
| Parallel envs      | 8                |
| Total steps        | 1,000,000        |
| Truncate           | 2,000 steps      |
| Speed range        | 0–70 m/s         |

## Phase 2 Common Failure Modes

1. **Policy drives in reverse** — fix reward to penalise backward progress more
2. **Policy hedges between lanes** — increase progress reward or centreline penalty
3. **Off-road frequently** — reduce speed reward component; add edge penalty
4. **Training diverges** — reduce learning rate or increase batch size
