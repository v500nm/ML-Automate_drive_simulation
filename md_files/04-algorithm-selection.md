# Algorithm Selection Guide

## Overview

This document records every algorithm and data structure chosen for each module,
with the reasoning behind each choice and the key parameters.

---

## Phase 1: Straight Road

### T4 — Road Detector CNN

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Network              | CNN (3 conv layers)     | Spatial structure in ego patch; parameter efficient | RNN, MLP on flattened pixels    |
| Output               | Continuous `[e_y, e_psi]` | Regression, not classification; precision matters | Softmax bins                    |
| Loss                 | Mean Squared Error      | Direct error minimisation; smooth gradients      | Huber loss (more robust)        |
| Augmentation         | Pixel noise + brightness | Simulates sensor noise and lighting changes      | Random crops (not applicable)   |

### T5 — Auto-Centre Controller

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Steering law         | Analytical feedback: `clip((-e_psi - atan(k*e_y/(v+1))) / 0.35, -1, 1)` | Proven lane-keeping formula; no training needed | Pure PID, MPC                  |
| Human override       | Key press priority      | Simple, transparent, testable                    | Blending with weight            |

---

## Phase 2: NASCAR Oval

### T7 — Ray Sensors

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Ray casting          | Vectorised numpy scan   | Fast (1000 calls < 2s), no external libs         | Bresenham rasterisation, ROS   |
| Ray angles           | `[-90,-60,-45,-30,-15,-7,0,7,15,30,45,60,90]` deg | Dense near-forward for steering, sparse at edges | Uniform 13 rays (less precise) |
| Normalisation        | distance / 200          | Fixed range [0, 1], matches network input bounds | Softplus, tanh                  |

### T8–T9 — PPO

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Algorithm            | PPO (clipped surrogate) | Stable, well-tuned, works well for driving       | SAC, TD3, DDPG                 |
| Network              | MLP [64, 64]            | Small observation (16D), fast training           | CNN (overkill for rays)        |
| Parallel envs        | 8                       | Good sample efficiency without GPU               | 1 (too slow), 32 (no speedup)  |
| Normalisation        | Ray / 200, v / 95, steer / 0.35 | Keeps inputs in [0,1] for stable training   | Global min-max (less robust)   |

---

## Phase 3: Monza Circuit

### T11 — Circuit Generator

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Segment list         | (S length, A radius, A angle) tuples | Simple, explicit, easy to edit | Bezier curves (less intuitive) |
| Point spacing        | 2 m                     | Good resolution for track geometry               | 1 m (more data), 5 m (coarser) |
| Closure check        | End-to-end distance < 1 m | Ensures valid loop for Frenet coords            | None                            |

### T12 — Race Line Optimisation

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Line smoothing       | `scipy.optimize.lsq_linear` with `method="bvls"` | Bounded variables keep line on road; efficient least squares | Gradient descent (slower)    |
| Offset bound         | `|a_i| ≤ 5` m           | Keeps line within track width                    | Unconstrained (can go off road)|
| Speed profile        | Curvature-based + forward/backward pass | Physics-based, settles in 2 laps | Look-up table (not general)  |
| Friction circle      | `a_lat² + a_long² ≤ G²` | Proper coupling of lateral and longitudinal grip | Separate limits (too conservative) |

### T13 — Gearbox

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Gear ratios          | Fixed: 95,125,160,195,230,265,300,340 km/h at 12000 rpm | Matches racing car characteristics | Continuously variable (not realistic) |
| Power interpolation  | Piecewise linear (5 points) | Captures peak power curve shape                | Spline (more complex)          |
| Shift logic          | Up: > 11500 rpm; Down: < 7800 rpm (if lower gear ≥ 11000) | Prevents over-revving; smooth upshifts | RPM bands (less adaptive)    |
| Shift time           | 0.2 s (one step at dt=0.05) | Realistic sequential gearbox delay             | Instant (unrealistic)          |

### T14 — Racing Dynamics

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Force model          | Slip angle via steer angle (no explicit slip angle) | Simpler, matches kinematic model at low speed | Pacejka tire model (complex) |
| Wheelspin            | `a_tyre = clip(drive, -G, G)` | Simple grip saturation                        | Tire slip ratio model          |
| Understeer           | `a_lat = clip(a_req, -a_max, a_max)` | Friction circle limits lateral force        | Oversteer model (not required) |
| Rollover             | Lateral accel threshold × 4 steps | Simple, avoids instantaneous false positives | Full 3D rigid body simulation |

### T15 — Baseline Driver

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Steering             | Pure pursuit on race line | Simple, effective for known paths               | Stanley controller, MPC       |
| Pedal                | `0.9 × target_speed`    | Conservative (10% below target for safety margin) | 1.0 × (riskier)              |
| Lane hold offsets    | ±3 m from centre        | Wide enough for track variability               | ±1 m (too tight)             |

### T16–T17 — Racing PPO

| Decision             | Chosen Algorithm        | Why                                              | Alternatives Considered          |
| -------------------- | ----------------------- | ------------------------------------------------ | -------------------------------- |
| Network              | MLP [128, 128]          | Larger observation space in Phase 3              | [64, 64] (too small)           |
| Curriculum           | 3 stages: a → b → c     | Gradual difficulty prevents divergence           | Single stage (hard to converge)|
| Residual fallback    | `action = baseline + 0.3 × policy` | Stabilises training when PPO diverges | Clipped policy only            |
| Speed randomisation  | μ in [1.4, 1.7] in stage c | Teaches robustness to grip changes             | Fixed μ (less robust)          |

---

## Cross-Cutting Decisions

| Decision             | Chosen Approach           | Why                                              |
| -------------------- | ------------------------- | ------------------------------------------------ |
| All randomness       | Explicit seed parameter   | Reproducibility is critical for debugging        |
| CPU training         | `device="cpu"` everywhere | No GPU dependency; simpler deployment            |
| File size limit      | 250 lines per file        | Keeps each task focused and reviewable           |
| Dependency policy    | No new deps without check | Keeps project lightweight and reproducible       |
| Smoke testing        | `--smoke` flag, < 2 min   | Fast feedback during development                 |
| Checkpoint interval  | Every 100k steps          | Balances recovery granularity and disk usage     |
