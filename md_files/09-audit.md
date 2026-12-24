# Audit Checklist

## Purpose
Systematic verification that each task meets quality, scope, and correctness standards
before marking PASS and moving to the next task.

---

## Pre-Task Audit (Before Starting)

### Scope Verification
- [ ] Only files listed in the task's **Files** section will be modified
- [ ] No changes to `tests/` or `docs/SPEC.md`
- [ ] No unrelated refactoring
- [ ] No new dependencies added
- [ ] Each new file will stay under 250 lines

### Dependency Check
- [ ] All imports in the plan are available (numpy, scipy, torch, gymnasium, stable-baselines3, pygame, pytest)
- [ ] No circular imports introduced
- [ ] All module `__init__.py` files are present

---

## Per-Task Audit

### T0. Scaffold
- [ ] Directory structure matches plan exactly
- [ ] `requirements.txt` lists all dependencies
- [ ] `.gitignore` excludes models/, data/, __pycache__/, *.pt, *.zip
- [ ] `docs/SPEC.md` contains sections 0-2 of plan
- [ ] `pytest -q` collects without errors

### T1. Config and Basic Car
- [ ] `Config` dataclass has all required fields
- [ ] `step()` function signature matches interface
- [ ] Kinematic bicycle equations correct
- [ ] Steer rate limiting implemented
- [ ] Speed clamped to [0, max_speed]
- [ ] Check 1: zero steer → constant y
- [ ] Check 2: radius = L/tan(δ) within 2%

### T2. Straight Track
- [ ] `StraightTrack` class implements Track interface
- [ ] Centreline: 500 m long, along x-axis
- [ ] Width: 10 m
- [ ] Mask generated correctly
- [ ] `is_road()` works for edge cases (y=4.9 road, y=5.1 not)
- [ ] `frenet()` returns s, e_y, e_psi within 0.05 tolerance
- [ ] Track length matches expected

### T3. Renderer and Manual Driving
- [ ] Pygame window renders track and car
- [ ] Camera follows car
- [ ] Arrow keys control steer and throttle
- [ ] R key resets, Esc quits
- [ ] HUD displays speed, e_y, e_psi
- [ ] `--headless --steps 100` exits 0

### T4. Road Detector
- [ ] Ego patch: 64×64, correct region (32 m ahead, ±16 m sideways)
- [ ] Dataset: 20,000 samples, correct ranges
- [ ] Augmentation: pixel noise + brightness jitter
- [ ] CNN: 3 conv layers, < 100k parameters
- [ ] Output: [e_y, e_psi] (continuous)
- [ ] Train/val split: 90/10, seeded
- [ ] CLI: `--train` and `--smoke` work
- [ ] Validation MAE: e_y < 0.15 m, e_psi < 1.5°
- [ ] Model saved to models/detector.pt

### T5. Auto-Centre Assist
- [ ] Controller uses detector outputs only
- [ ] Formula matches plan exactly
- [ ] k = 1.0, clip to [-1, 1]
- [ ] Human override (arrows) takes priority
- [ ] A key toggles AI assist
- [ ] Convergence: |e_y| < 0.3 within 5 s from start
- [ ] Stays within 0.3 for 10 s
- [ ] Mirrored start works symmetrically

### T6. Oval Generator
- [ ] Two straights: 578.7 m each
- [ ] Two turns: 180°, radius 200 m
- [ ] Width: 15 m
- [ ] Counter-clockwise by default
- [ ] Reverse flag works
- [ ] Length: 2414 ± 3 m
- [ ] Closure: < 0.5 m
- [ ] frenet wraps at start line

### T7. Ray Sensors
- [ ] 13 rays at specified angles
- [ ] Step 1 m, max 200 m
- [ ] Vectorised numpy implementation
- [ ] Returns distance / 200 (normalised)
- [ ] ±90° rays: 5 ± 1 m on straight centre
- [ ] 1,000 calls < 2 seconds

### T8. Gym Environment
- [ ] Observation: 13 rays + v/95 + steer/0.35 + yaw_rate = 16 dims
- [ ] No map values in observation
- [ ] Random starts: e_y ± 3 m, e_psi ± 10°
- [ ] Speed range: 0–70 m/s
- [ ] Reward formula correct
- [ ] Off-road: -10 + terminate
- [ ] Truncate at 2,000 steps
- [ ] `check_env()` passes
- [ ] Seeded determinism

### T9. PPO Training
- [ ] CLI: --steps, --smoke, --resume, --seed
- [ ] PPO with MLP [64, 64]
- [ ] 8 parallel envs
- [ ] TensorBoard logging
- [ ] Checkpoint every 100k steps
- [ ] Smoke run saves models/p2_smoke.zip
- [ ] --smoke runs < 2 minutes

### T10. Evaluate and Demo
- [ ] 10 episodes: 5 seeds × 2 directions
- [ ] JSON output: laps, off-road count, mean speed
- [ ] Demo draws rays
- [ ] Arrow keys disturb car
- [ ] (After training) ≥ 9/10 complete 3 laps

### T11. Circuit Generator
- [ ] Segment list implemented (S and A types)
- [ ] Point spacing: 2 m
- [ ] Start: (0, 0), heading 0
- [ ] Width: 12 m
- [ ] Length: 5793 ± 5 m
- [ ] Closure: < 1 m
- [ ] Net heading: ±360°
- [ ] No non-adjacent overlap

### T12. Race Line
- [ ] Resample centreline every 5 m
- [ ] Offset optimisation: BLSQ, |a_i| ≤ 5
- [ ] Speed from curvature formula
- [ ] Forward + backward passes
- [ ] Friction circle applied
- [ ] 2 laps to settle
- [ ] Race line on road
- [ ] Better curvature and time than centreline

### T13. Gearbox
- [ ] 8 gears with correct speed table
- [ ] RPM formula correct
- [ ] Power interpolation: 5-point piecewise linear
- [ ] Upshift: > 11,500 rpm
- [ ] Downshift: < 7,800 rpm (if lower ≥ 11,000)
- [ ] Shift delay: 0.2 s
- [ ] Manual mode: Q/E keys
- [ ] No shift exceeding 12,000 rpm
- [ ] Full throttle: 1→8 in order

### T14. Racing Dynamics
- [ ] Physics parameters correct (m, P, μ, ρ, ClA, CdA, etc.)
- [ ] Normal load with downforce
- [ ] Grip limit from normal load
- [ ] Longitudinal force with power curve
- [ ] Lateral force with friction circle
- [ ] Skid flag when grip exceeded
- [ ] Yaw rate with v < 1 m/s handling
- [ ] Rollover: threshold × 4 steps
- [ ] Top speed: 310–335 km/h
- [ ] Skid at 60 m/s full steer
- [ ] Rollover with h_cg=0.6 at 40 m/s
- [ ] No rollover with h_cg=0.3

### T15. Baseline Driver
- [ ] Pure pursuit on race line
- [ ] Pedal = 0.9 × target speed
- [ ] Lane hold: keys 1/2/3 for offsets ±3/0/-3
- [ ] One Monza lap: no off-road, no rollover
- [ ] Lap time < 1.3 × T_ref

### T16. Racing Environment
- [ ] Full observation: rays + state + race line info
- [ ] Future target speeds at 6 distances
- [ ] Reward formula correct
- [ ] Off-road: -20 + terminate
- [ ] Rollover: -50 + terminate
- [ ] `check_env()` passes
- [ ] Baseline earns more than random

### T17. Curriculum Training
- [ ] --stage a/b/c CLI argument
- [ ] Stage a: random ovals, gentle
- [ ] Stage b: Monza, random starts, v ≤ 150
- [ ] Stage c: full speed, μ randomised 1.4–1.7
- [ ] Network: MLP [128, 128]
- [ ] Resumes correctly between stages
- [ ] Smoke runs complete

### T18. Final Evaluation
- [ ] HUD: speed, gear, RPM, SKID, ROLLOVER, lap time
- [ ] Race line and rays drawn
- [ ] Key bindings: A, B, H, R, Esc
- [ ] 10 seeds evaluated
- [ ] ≥ 8/10 clean laps
- [ ] Median lap ≤ 1.15 × T_ref

---

## Cross-Cutting Audits

### Reproducibility
- [ ] Every random operation takes an explicit seed
- [ ] `--seed N` CLI flag available where relevant
- [ ] Same seed → identical results (verified by test)

### Performance
- [ ] Ray casting: 1,000 calls < 2 s
- [ ] Training smoke: < 2 minutes
- [ ] No unnecessary allocations in hot loops

### Code Quality
- [ ] No file over 250 lines
- [ ] Consistent naming conventions
- [ ] Docstrings on public functions
- [ ] Type hints on function signatures
- [ ] No hardcoded magic numbers (use config)

### Safety
- [ ] Actions clipped to valid ranges
- [ ] Speed clamped to maximum
- [ ] Shift logic prevents over-revving
- [ ] Rollover detection prevents infinite loops

### Documentation
- [ ] Each module has a docstring
- [ ] Complex algorithms have inline comments
- [ ] README or docs/SPEC.md updated for changes
- [ ] All TODOs from previous tasks resolved
