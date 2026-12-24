# Self-Driving Car Simulator — Project Overview

## Purpose

A phased, simulation-only self-driving car project that progressively teaches ML models
to drive, starting from a straight road and ending with a full Monza-style circuit race.
Each phase is self-contained and verified before moving to the next.

## Six-Phase Roadmap

| Phase | Track / World                 | ML Technique                                  | Outcome                                 |
| ----- | ----------------------------- | --------------------------------------------- | --------------------------------------- |
| 1     | Straight road                 | CNN detects road offset / heading             | AI re-centres after human steers away   |
| 2     | NASCAR-style oval             | PPO neural policy                             | Car drives itself autonomously          |
| 3     | Generated Monza circuit       | Curriculum PPO + gearbox + dynamics           | Fast, clean laps with 8 gears           |
| 4     | Multi-car circuit racing      | Multi-agent PPO + overtaking + collision avoid| Autonomous racers overtake & win        |
| 5     | Custom roads & intersections  | Signals, custom speed, Clear vs Traffic mode  | Safe cruising, stopping & overtaking    |
| 6     | City graph (A→B + hazards)    | Traffic-weighted A*, jaywalking & crash physics| Full A→B autonomous navigation          |

## Architecture at a Glance

```
sim/                — Simulator core: car physics, tracks, sensors, gearbox, renderer
ai/                 — ML: detector CNN, PPO training, environment wrappers, evaluation
apps/               — Interactive demos per phase (Pygame)
tests/              — Read-only test suite derived from each task's Check lines
docs/               — SPEC.md (sections 0-2 of this plan)
models/ data/       — Trained model weights and datasets (git-ignored)
```

## Technology Stack

| Component    | Library              | Notes                          |
| ------------ | -------------------- | ------------------------------ |
| Language     | Python 3.11+         | Core                           |
| Math         | numpy, scipy         | Vectorised physics / optimisation |
| Deep Learning| torch (CPU)          | Detector CNN + PPO policy      |
| RL Wrapper   | gymnasium            | Environment interface          |
| RL Training  | stable-baselines3    | PPO implementation             |
| Rendering    | pygame               | Interactive visual demos       |
| Testing      | pytest               | Per-task verification          |

## Execution Model

- One task card (T0–T30) per session.
- Each task has explicit **Files**, **Build** steps, and **Check** commands.
- PASS = check passes + git diff matches expected files.
- FAIL = check fails after 3 attempts → BLOCKED with reason.
- No file over 250 lines. No new dependencies without approval.

## Frozen Conventions

- Units: metres, seconds, radians, m/s. `dt = 0.05`.
- Heading: counter-clockwise from +x. Positive steer = left.
- `e_y > 0`: car is left of centre. `e_psi > 0`: car points left of road.
- Action: `[steer, pedal]`, each in `[-1, 1]`.
- All randomness takes an explicit seed.
- **No cheating:** models only observe what their task card permits.

## Task Summary

```
Phase 1 (Straight Road)          Phase 2 (Oval)              Phase 3 (Monza)
├─ T0: Scaffold                  ├─ T6: Oval generator      ├─ T11: Circuit generator
├─ T1: Config + car              ├─ T7: Ray sensors          ├─ T12: Race line + speed
├─ T2: Straight track            ├─ T8: Gym environment      ├─ T13: 8-speed gearbox
├─ T3: Renderer + manual         ├─ T9: PPO training         ├─ T14: Dynamics (skid/roll)
├─ T4: CNN road detector         └─ T10: Evaluate + demo    ├─ T15: Baseline driver
└─ T5: Auto-centre assist                                    ├─ T16: Racing env
                                                             ├─ T17: Curriculum PPO
                                                             └─ T18: Final eval + demo

Phase 4 (Multi-Racers)           Phase 5 (Custom + Signals)  Phase 6 (A→B City + Hazards)
├─ T19: Collision + radar        ├─ T23: Custom road builder ├─ T27: A→B traffic routing
├─ T20: Multi-racer env          ├─ T24: Traffic signal rules├─ T28: Jaywalking + TTC physics
├─ T21: Multi-racer PPO          ├─ T25: Speed + Clear/Traffic├─ T29: City PPO + eval
└─ T22: Multi-racer demo         └─ T26: Traffic/signal demo └─ T30: Unified car-demo switcher
```
