# System Architecture

## Module Diagram

```
                    ┌─────────────────────────────────────┐
                    │           apps/ (Pygame)             │
                    │  demo_p1.py  demo_p2.py  demo_p3.py  │
                    └──────────┬──────────┬───────────────┘
                               │          │
              ┌────────────────┘          └────────────────┐
              ▼                                           ▼
    ┌──────────────────┐                      ┌──────────────────┐
    │    ai/detector.py │                      │    ai/env.py     │
    │    CNN road offset│                      │  Gym env wrapper  │
    └────────┬─────────┘                      └────────┬─────────┘
             │                                          │
             ▼                                          ▼
    ┌──────────────────┐                      ┌──────────────────┐
    │ ai/controller.py  │                      │ ai/train_ppo.py  │
    │ Auto-centre /     │                      │ PPO trainer      │
    │ Baseline driver   │                      └────────┬─────────┘
    └────────┬─────────┘                               │
             │                                          │
             ▼                                          ▼
    ┌─────────────────────────────────────────────────────────────┐
    │                      ai/evaluate.py                          │
    │              Evaluate trained policies                       │
    └────────────────────────────┬────────────────────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
        ┌──────────────────┐       ┌──────────────────┐
        │   sim/car.py      │       │   sim/track.py    │
        │  Kinematic bike   │       │ Straight / Oval   │
        │  + Racing dynamic │       │ + Monza circuit   │
        └────────┬─────────┘       └────────┬─────────┘
                 │                           │
    ┌────────────┴────────────┐   ┌─────────┴──────────┐
    │   sim/sensors.py        │   │   sim/gearbox.py   │
    │  Ego patch / Ray cast   │   │  8-speed auto      │
    └────────────┬────────────┘   └─────────┬──────────┘
                 │                           │
    ┌────────────┴────────────┐   ┌─────────┴──────────┐
    │   sim/render.py         │   │   sim/raceline.py  │
    │  Top-down pygame view   │   │  Optimal racing    │
    └────────────┬────────────┘   │  line + speed      │
                 │                └────────────────────┘
                 ▼
        ┌──────────────────┐
        │  sim/config.py    │
        │  Shared constants │
        └──────────────────┘
```

## Layer Responsibilities

### Simulator Layer (`sim/`)

| Module       | Responsibility                                           |
| ------------ | -------------------------------------------------------- |
| `config.py`  | Global constants: wheelbase, dt, physics params          |
| `car.py`     | Vehicle dynamics (bicycle model → full racing dynamics)  |
| `track.py`   | Track geometry: straight, oval, Monza + Frenet coords    |
| `sensors.py` | Ego patch image + ray-cast distance sensors             |
| `gearbox.py` | 8-speed automatic + manual gearbox simulation            |
| `raceline.py`| Optimal racing line + target speed computation           |
| `render.py`  | Top-down Pygame rendering engine                         |

### AI Layer (`ai/`)

| Module         | Responsibility                                    |
| -------------- | ------------------------------------------------- |
| `detector.py`  | CNN that predicts `e_y` and `e_psi` from ego patch|
| `controller.py`| Auto-centre PID + baseline pure-pursuit driver    |
| `env.py`       | Gymnasium environments for Phase 2 & 3            |
| `multi_env.py` | Multi-racer overtaking environment (Phase 4)      |
| `router.py`    | Traffic-weighted A*/Dijkstra A→B routing (Phase 6)|
| `train_ppo.py` | PPO training loop with curriculum & phase support |
| `evaluate.py`  | Evaluation harness + metrics output               |
| `visualize_logs.py` | Neural net & CSV learning curve dashboard    |

### Application Layer (`apps/`)

| File        | Purpose                                          |
| ----------- | ------------------------------------------------ |
| `demo_p1.py`| Manual + auto-centre driving on straight road     |
| `demo_gui.py`| Unified `car-demo` Pygame UI + Phase 1–6 dropdown|
| `demo_p2.py`| PPO-driven oval with ray visualisation            |
| `demo_p3.py`| Full racing demo with HUD, race line, gearbox     |
| `demo_p4.py`| Multi-racer overtaking & collision-avoidance demo |
| `demo_p5.py`| Custom road, traffic signals, Clear/Traffic demo  |

## Data Flow

```
Phase 1:  Ego Patch → CNN → [e_y, e_psi] → Auto-centre Controller → Car
Phase 2:  Ray Sensors + State → PPO Policy → [steer, pedal] → Car
Phase 3:  Rays + State + Race Line Info → Curriculum PPO → [steer, pedal] → Car
Phase 4:  Rays + Opponent Radar → Multi-Racer PPO → [steer, pedal] → Overtake & Win
Phase 5:  Road Graph + Signals + Traffic → Speed/Mode Controller → Clear / Overtake
Phase 6:  A→B Traffic Router + Jaywalker TTC → City PPO + Impulse Collision Physics
```

## Key Interfaces

### CarState

```python
@dataclass
class CarState:
    x: float          # m
    y: float          # m
    psi: float        # rad, heading from +x
    v: float          # m/s
    steer: float      # rad, in [-max_steer, max_steer]
    gear: int         # 1-8
    rpm: float        # engine RPM
    skid: bool        # wheelspin or understeer flag
    rolled: bool      # rollover flag
```

### step Function

```python
def step(state: CarState, action: np.ndarray, cfg: Config, dt: float = 0.05) -> CarState
```

### Track Interface

```python
class Track:
    centerline: np.ndarray   # (N, 2) centre points
    width: float             # road width in metres
    mask: np.ndarray         # bool, True = road, 1 m/px

    def is_road(self, xy: np.ndarray) -> np.ndarray
    def frenet(self, x: float, y: float, psi: float) -> tuple:
        # Returns (s, e_y, e_psi) in Frenet-Serret coords
```
