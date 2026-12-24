# Design Theory

## 1. Vehicle Dynamics Model

### Phase 1–2: Kinematic Bicycle Model

For low-speed operation where slip angles are small, the kinematic bicycle model is sufficient.

```
        rear axle centre
              o
             /|
            / |
           /  | wheelbase (L = 2.8 m)
          o   |
     rear   front
    wheel   wheel
            ↑
         steering angle (δ)
```

Key equations:
- **Turning radius:** R = L / tan(δ), where L = wheelbase = 2.8 m
- **Max steer:** δ_max = 0.35 rad
- **Steer rate limit:** 1.5 rad/s
- **Car width:** 2.0 m

Phase 1 pedal model: `accel = 8 * pedal` (simple linear, speed 0–30 m/s)

### Phase 3: Full Racing Dynamics

The Phase 3 model accounts for longitudinal-lateral force coupling, wheelspin, understeer, and rollover.

#### Forces and Grip

```
Normal load per kg:     N_m = g + 0.5 × ρ × Cl_A × v² / m
Grip limit:             G = μ × N_m
```

Where:
- `g` = 9.81 m/s²
- `ρ` = 1.225 kg/m³ (air density)
- `Cl_A` = 3.0 (lift coefficient × area)
- `m` = 800 kg
- `μ` = 1.6 (friction coefficient, randomised 1.4–1.7 in Phase 3c)

#### Longitudinal Force

```
if pedal > 0 (throttle):
    drive = pedal × P × p(rpm) / (m × max(v, 10))
else (brake):
    drive = pedal × G
a_tyre = clip(drive, -G, G)
a_long = a_tyre - 0.5 × ρ × Cd_A × v² / m
```

Where `P = 560,000 W` and `p(rpm)` is the power curve (linearly interpolated).

#### Lateral Force

```
Required lateral accel:  a_req = v² × tan(steer) / L
Available lateral accel: a_max = sqrt(max(G² - a_tyre², 0))
Actual lateral accel:    a_lat = clip(a_req, -a_max, a_max)
```

If `|a_req| > a_max`: the car **skids** (understeer).

#### Yaw Rate

```
yaw_rate = a_lat / v          (when v ≥ 1 m/s)
yaw_rate = v × tan(steer) / L  (when v < 1 m/s, avoids division by zero)
```

#### Rollover

```
Roll threshold: |a_lat| > N_m × track_w / (2 × h_cg)
Hold for 4 consecutive steps → rolled = True
```

- With `h_cg = 0.3` (realistic racing car): slides before rolling
- With `h_cg = 0.6`: demonstrates rollover at moderate speed

## 2. Frenet-Serret Coordinate System

The Frenet frame converts global (x, y, ψ) to track-relative (s, e_y, e_psi):

- **s:** longitudinal distance along centreline (arc length)
- **e_y:** lateral offset from centreline (positive = left)
- **e_psi:** heading difference relative to road direction (positive = left of road)

This is the natural coordinate system for:
- Computing rewards (progress in `s`, penalty in `e_y`)
- Lane keeping and auto-centre control
- Measuring proximity to road edges

## 3. Control Strategies

### Phase 1: Auto-Centre (Analytical Feedback)

```
steer = clip((-e_psi - atan(k × e_y / (v + 1))) / 0.35, -1, 1)
```

- `k = 1.0` is the gain
- Combines heading error (`e_psi`) with lateral error (`e_y`)
- Speed-dependent: `atan(k × e_y / (v + 1))` dampens lateral correction at high speed
- Clipped to steer range `[-1, 1]`
- Human override: Left/Right arrows take priority; `A` key toggles AI assist

### Phase 2–3: PPO Policy (Reinforcement Learning)

Policy is a stochastic neural network that maps observations to action distribution:
- **Actor head:** outputs mean and std for steer and pedal
- **Critic head:** outputs state value for advantage computation
- **Loss:** clipped PPO surrogate + value loss + entropy bonus

### Phase 3: Baseline (Pure Pursuit)

```
Look-ahead point on race line at distance d (e.g., 10 m ahead)
Steer angle = f(car position, look-ahead point, curvature)
Pedal = 0.9 × target_speed_at_lookahead
```

Lane-hold mode (keys 1/2/3): offset ±3 m from centre line for manual tuning.

## 4. Sensor Models

### Ego Patch (Phase 1 CNN)

```
    ┌──────────────────────────────┐
    │         32 m ahead           │
    │                              │
    │    ┌──────┐                  │  ← +16 m left
    │    │  CAR │                  │
    │    └──────┘                  │
    │                              │  ← -16 m right
    │                              │
    └──────────────────────────────┘
         64 × 64 pixels (1 m/px)
```

### Ray Sensors (Phase 2–3)

```
              0° (forward)
               │
        -15° ↗ │ ↖ 15°
      -30° ↗   │   ↖ 30°
    -45° ↗     │     ↖ 45°
   -60° ↗      │      ↖ 60°
  -7° ↗        │        ↖ 7°
 -90° ↗        │         ↖ 90°
```

13 rays at fixed angles, step 1 m, max 200 m. Output: `distance / 200` (normalised to [0, 1]).

## 5. Reward Design Theory

### Phase 2 (Oval)

```
reward = 0.1 × progress_m - 0.05 × |e_y| / (width/2)
```

- **Progress:** encourages forward movement
- **Centrelining:** penalises lateral deviation proportionally to track width
- **Off-road:** -10 penalty + termination

### Phase 3 (Monza)

```
reward = 0.1 × progress_m
        - 0.02 × |race_line_offset|
        - 0.01 × max(0, v - v_target)
        - 0.2 × skid
```

- **Progress:** primary forward incentive
- **Race line following:** tighter centrelining target
- **Speed management:** penalty for exceeding target speed (smoothness)
- **Skid penalty:** discourages loss of traction
- **Off-road:** -20 + terminate
- **Rollover:** -50 + terminate

## 6. Why These Choices?

| Decision                  | Rationale                                           |
| ------------------------- | --------------------------------------------------- |
| Custom 2D sim             | No external env dependencies; full control over physics |
| Kinematic → Full dynamics | Start simple, add complexity incrementally          |
| CNN detector (Phase 1)    | Simple visual input → control mapping               |
| PPO (Phase 2–3)           | Stable RL for continuous action, sample-efficient   |
| Curriculum (Phase 3)      | Gradually increase difficulty for convergence       |
| Ray sensors               | Local perception only, no map cheating              |
| Frenet coordinates        | Natural for tracking problems                       |
| No oversteer model        | Simplifies dynamics; understeer is the dominant mode at high speed |
