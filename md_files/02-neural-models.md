# Neural Model Architecture

## Phase 1: Road Detector CNN

### Purpose
Predict lateral offset (`e_y`) and heading error (`e_psi`) from an ego-vehicle view of the road mask.

### Input
- **Shape:** (64, 64) single-channel grayscale
- **Source:** `ego_patch(track, state)` — 64×64 crop of the track mask
- **Region:** 0–32 m ahead, ±16 m sideways from car centre
- **Augmentation:** pixel noise, brightness jitter during training

### Architecture

```
Input: 64×64×1
        │
    ┌───▼──────────────┐
    │ Conv2D(1→16, 5×5) │  ReLU, BatchNorm
    │ Pool 3×3 (stride) │
    ├───────────────────┤
    │ Conv2D(16→32, 5×5)│  ReLU, BatchNorm
    │ Pool 3×3 (stride) │
    ├───────────────────┤
    │ Conv2D(32→64, 5×5)│  ReLU, BatchNorm
    │ Pool 3×3 (stride) │
    ├───────────────────┤
    │ Flatten            │
    │ Linear(1024→64)    │  ReLU, Dropout 0.3
    │ Linear(64→2)       │  Linear (no activation)
    └────────────────────┘
```

### Output
- **Shape:** (2,) — `[e_y, e_psi]`
- **e_y:** lateral offset in metres (target: ±4 m range)
- **e_psi:** heading error in radians (target: ±20° ≈ ±0.35 rad)

### Hyperparameters
| Parameter       | Value              |
| --------------- | ------------------ |
| Max parameters  | < 100,000          |
| Optimiser       | Adam               |
| Learning rate   | 1e-3, cosine decay |
| Loss            | MSE                |
| Batch size      | 128                |
| Epochs          | Until MAE plateaus |
| Dataset size    | 20,000 samples     |
| Train/val split | 90 / 10 (seeded)   |

### Validation Target
- **e_y MAE** < 0.15 m
- **e_psi MAE** < 1.5° (0.026 rad)
- Model saved to `models/detector.pt`

---

## Phase 2 & 3: PPO Policy (MLP)

### Purpose
Learn a driving policy that maps sensor observations to steering and throttle/brake actions.

### Phase 2 Network (Oval)

```
Input: 16-dimensional observation
        │
    ┌───▼─────┐
    │ Linear   │  16 → 64
    │ ReLU     │
    ├──────────┤
    │ Linear   │  64 → 64
    │ ReLU     │
    ├──────────┤
    │ ┌────────┴────────┐
    │ │    Actor Head   │  → steer (tanh)
    │ │    Critic Head  │  → value scalar
    │ └─────────────────┘
```

| Parameter    | Value     |
| ------------ | --------- |
| Architecture | [64, 64]  |
| Parallel env | 8         |
| Total steps  | 1,000,000 |

### Phase 3 Network (Monza)

```
Input: variable-dimensional observation (rays + state + race line data)
        │
    ┌───▼─────┐
    │ Linear   │  N → 128
    │ ReLU     │
    ├──────────┤
    │ Linear   │  128 → 128
    │ ReLU     │
    ├──────────┤
    │ ┌────────┴────────┐
    │ │    Actor Head   │  → [steer, pedal] (tanh)
    │ │    Critic Head  │  → value scalar
    │ └─────────────────┘
```

| Parameter     | Value              |
| ------------- | ------------------ |
| Architecture  | [128, 128]         |
| Stages        | a → b → c (curriculum) |
| Total steps   | 3,000,000 – 5,000,000 |

### Phase 3 Observation Space

| Component                | Dimension | Description                     |
| ------------------------ | --------- | ------------------------------- |
| Ray distances            | 13        | Normalised to [0, 1]            |
| Speed (v / 95)           | 1         | Normalised speed                |
| RPM                      | 1         | Normalised engine RPM           |
| Gear                     | 1         | One-hot or int (1-8)            |
| Steer (steer / 0.35)     | 1         | Normalised steering             |
| Yaw rate                 | 1         | Current yaw rate                |
| Skid flag                | 1         | Binary                          |
| Race line offset         | 1         | Lateral error to race line      |
| Race line heading error  | 1         | Heading error to race line      |
| Race line curvature      | 1         | Current race line curvature     |
| Future target speeds     | 6         | Speed targets at 10,25,50,100,150,200m ahead |

### Curriculum Stages

| Stage | Track                | Conditions                  |
| ----- | -------------------- | --------------------------- |
| a     | Random ovals, gentle | Base training               |
| b     | Monza circuit        | Random starts, v ≤ 150 km/h |
| c     | Monza circuit        | Full speed, μ randomised 1.4–1.7 |

### Fallback Strategy
If stage c stalls:
```
action = baseline_driver_action + 0.3 × PPO_policy_action
```
