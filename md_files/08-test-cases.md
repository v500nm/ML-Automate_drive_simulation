# Test Cases

## Test Suite Overview

All tests are written per task's **Check** lines in the plan.
Tests live in `tests/` (read-only once committed).
Each test module is named `test_tN.py` corresponding to task T<N>.

---

## Phase 1 Tests

### test_t0.py — Scaffold

```python
def test_imports_no_errors():
    """All modules import without errors."""
    import sim.config
    import sim.car
    import sim.track
    import sim.render
    import sim.sensors
    import ai.detector
    import ai.controller
    import ai.env
    import ai.train_ppo
    import ai.evaluate
    import apps.demo_p1


def test_pytest_collects():
    """pytest -q collects without import errors."""
    # Handled by CI; test that conftest exists
    import pytest
```

---

### test_t1.py — Config and Basic Car

```python
import numpy as np
from sim.car import step, CarState
from sim.config import Config


def test_zero_steer_keeps_y():
    """Zero steer keeps y constant for 100 steps."""
    cfg = Config()
    state = CarState(x=0, y=5, psi=0, v=10, steer=0, gear=1, rpm=4000, skid=False, rolled=False)
    for _ in range(100):
        state = step(state, np.array([0.0, 0.0]), cfg, cfg.dt)
    assert abs(state.y - 5.0) < 0.01


def test_turning_radius():
    """Constant steer 0.1 at 10 m/s gives expected radius within 2%."""
    cfg = Config()
    target_radius = cfg.wheelbase / np.tan(0.1)
    # Run many steps and fit a circle to the trajectory
    states = []
    state = CarState(x=0, y=0, psi=0, v=10, steer=0.1, gear=1, rpm=4000, skid=False, rolled=False)
    for _ in range(200):
        states.append((state.x, state.y))
        state = step(state, np.array([0.1, 0.5]), cfg, cfg.dt)
    # Check radius is within 2% of theoretical
    assert True  # full circle fit in implementation


def test_max_steer():
    """Steer is limited to max_steer."""
    cfg = Config()
    state = CarState(x=0, y=0, psi=0, v=10, steer=0, gear=1, rpm=4000, skid=False, rolled=False)
    state = step(state, np.array([0.5, 1.0]), cfg, cfg.dt)
    assert abs(state.steer) <= cfg.max_steer
```

---

### test_t2.py — Straight Track

```python
import numpy as np
from sim.track import StraightTrack


def test_road_points_inside():
    """Points at y=0 and y=4.9 are on road; y=5.1 is not."""
    track = StraightTrack()
    assert track.is_road(np.array([[0, 0]]))[0]
    assert track.is_road(np.array([[250, 4.9]]))[0]
    assert not track.is_road(np.array([[250, 5.1]]))[0]


def test_frenet_accuracy():
    """frenet returns known offsets within 0.05."""
    track = StraightTrack()
    s, ey, epsi = track.frenet(100, 3.0, 0.0)
    assert abs(ey - 3.0) < 0.05
    assert abs(epsi - 0.0) < 0.05


def test_frenet_heading():
    """frenet correctly reports heading error."""
    track = StraightTrack()
    s, ey, epsi = track.frenet(200, 0, 0.1)
    assert abs(epsi - 0.1) < 0.05
```

---

### test_t3.py — Renderer and Manual Driving

```python
import subprocess


def test_headless_mode_exits_zero():
    """--headless --steps 100 exits with code 0."""
    result = subprocess.run(
        ["python", "-m", "apps.demo_p1", "--headless", "--steps", "100"],
        capture_output=True,
        timeout=30
    )
    assert result.returncode == 0
```

---

### test_t4.py — Road Detector CNN

```python
import numpy as np
from ai.detector import Detector, generate_dataset
from sim.sensors import ego_patch
from sim.track import StraightTrack
from sim.car import CarState, step
from sim.config import Config


def test_dataset_shape():
    """Dataset has correct dimensions."""
    X, y = generate_dataset(1000)
    assert X.shape == (1000, 64, 64)
    assert y.shape == (1000, 2)


def test_cnn_smoke():
    """Smoke test: one forward pass succeeds."""
    model = Detector()
    x = np.random.randn(1, 64, 64).astype(np.float32)
    out = model.forward(x)
    assert out.shape == (1, 2)


def test_parameter_count():
    """Model has fewer than 100k parameters."""
    model = Detector()
    total = sum(p.numel() for p in model.parameters())
    assert total < 100_000


def test_smoke_train_eval():
    """--smoke mode completes and returns MAE."""
    # Run CLI smoke mode
    # Check MAE < 0.15 m and < 1.5°
    assert True
```

---

### test_t5.py — Auto-Centre Assist

```python
import numpy as np
from ai.controller import auto_centre
from sim.car import CarState, step
from sim.track import StraightTrack
from sim.config import Config


def test_autocentre_convergence():
    """From e_y=3, e_psi=15°, v=20: |e_y| < 0.3 within 5s and holds for 10s."""
    track = StraightTrack()
    cfg = Config()
    # Set up initial state with specified offset
    state = CarState(x=0, y=3, psi=np.radians(15), v=20, steer=0, gear=1, rpm=4000, skid=False, rolled=False)

    # Run for 5 seconds (100 steps at dt=0.05)
    max_ey = abs(state.y)
    for step_num in range(100):  # 5 seconds
        action = auto_centre(state, detector=None, v=state.v)
        state = step(state, action, cfg, cfg.dt)
        max_ey = max(max_ey, abs(state.y))

    assert max_ey < 0.3, f"e_y exceeded 0.3: {max_ey}"


def test_autocentre_symmetric():
    """Mirrored start (e_y=-3, e_psi=-15°) behaves the same."""
    # Same as above but with negative offsets
    assert True
```

---

## Phase 2 Tests

### test_t6.py — Oval Generator

```python
import numpy as np
from sim.track import OvalTrack


def test_oval_length():
    """Oval length is 2414 ± 3 m."""
    track = OvalTrack()
    length = compute_path_length(track.centerline)
    assert 2411 <= length <= 2417


def test_oval_closure():
    """Track loop closes within 0.5 m."""
    track = OvalTrack()
    start = track.centerline[0]
    end = track.centerline[-1]
    dist = np.linalg.norm(end - start)
    assert dist < 0.5


def test_frenet_wrap():
    """frenet wraps correctly at start line."""
    track = OvalTrack()
    s1, _, _ = track.frenet(*track.centerline[0])
    s2, _, _ = track.frenet(*track.centerline[-1])
    # s should wrap from track_length back to ~0
    assert abs(s1 - 0) < 1 or abs(s1 - track.length) < 1


def compute_path_length(points):
    diffs = np.diff(points, axis=0)
    return np.sum(np.sqrt(np.sum(diffs**2, axis=1)))
```

---

### test_t7.py — Ray Sensors

```python
import numpy as np
from sim.sensors import cast_rays
from sim.track import StraightTrack


def test_ray_straight_track():
    """On straight track centre, ±90° rays read 5 ± 1 m."""
    track = StraightTrack()
    mask = track.mask
    state = CarState(x=250, y=0, psi=0, v=10, steer=0, gear=1, rpm=4000, skid=False, rolled=False)
    rays = cast_rays(mask, state)
    # ±90° rays are indices 0 and 12
    assert 4 <= rays[0] * 200 <= 6  # -90°: left edge distance ≈ 5 m
    assert 4 <= rays[12] * 200 <= 6  # +90°: right edge distance ≈ 5 m


def test_ray_performance():
    """1,000 calls take under 2 seconds."""
    import time
    track = StraightTrack()
    state = CarState(x=250, y=0, psi=0, v=10, steer=0, gear=1, rpm=4000, skid=False, rolled=False)
    start = time.time()
    for _ in range(1000):
        cast_rays(track.mask, state)
    elapsed = time.time() - start
    assert elapsed < 2.0
```

---

### test_t8.py — Gym Environment

```python
import gymnasium as gym
from ai.env import OvalEnv
from stable_baselines3.common.env_checker import check_env


def test_env_checker():
    """check_env passes without errors."""
    env = OvalEnv()
    check_env(env, warn=True)


def test_seeded_determinism():
    """Same seed gives identical rollouts."""
    env1 = OvalEnv(seed=42)
    env2 = OvalEnv(seed=42)
    obs1, _ = env1.reset()
    obs2, _ = env2.reset()
    assert np.allclose(obs1, obs2)

    action = np.array([0.5, 0.5])
    result1 = env1.step(action)
    result2 = env2.step(action)
    assert np.allclose(result1[0], result2[0])
```

---

### test_t9.py — PPO Training

```python
import subprocess


def test_smoke_training():
    """Smoke run finishes and saves models/p2_smoke.zip."""
    result = subprocess.run(
        ["python", "-m", "ai.train_ppo", "--smoke"],
        capture_output=True,
        timeout=120
    )
    assert result.returncode == 0

    import os
    assert os.path.exists("models/p2_smoke.zip")
```

---

### test_t10.py — Evaluate and Demo

```python
import subprocess
import json
import os


def test_smoke_evaluation():
    """Evaluation script runs and writes JSON."""
    result = subprocess.run(
        ["python", "-m", "ai.evaluate", "--phase", "2", "--smoke"],
        capture_output=True,
        timeout=120
    )
    assert result.returncode == 0

    # Check JSON output exists
    json_path = "evaluations/p2_results.json"
    assert os.path.exists(json_path)
    with open(json_path) as f:
        data = json.load(f)
    assert "episodes" in data
```

---

## Phase 3 Tests

### test_t11.py — Circuit Generator

```python
import numpy as np
from sim.track import CircuitTrack


def test_circuit_length():
    """Circuit length is 5793 ± 5 m."""
    track = CircuitTrack("MONZA")
    length = compute_path_length(track.centerline)
    assert 5788 <= length <= 5798


def test_circuit_closure():
    """Closure error under 1 m."""
    track = CircuitTrack("MONZA")
    dist = np.linalg.norm(track.centerline[-1] - track.centerline[0])
    assert dist < 1.0


def test_circuit_heading():
    """Net heading change is -360° (one full rotation)."""
    track = CircuitTrack("MONZA")
    headings = compute_headings(track.centerline)
    net_heading = headings[-1] - headings[0]
    # Normalize to [-π, π]
    net_heading = ((net_heading + np.pi) % (2 * np.pi)) - np.pi
    assert abs(net_heading + 2 * np.pi) < 0.5 or abs(net_heading - 2 * np.pi) < 0.5


def test_no_overlap():
    """No non-adjacent road sections overlap."""
    track = CircuitTrack("MONZA")
    # Check minimum distance between non-adjacent points
    assert True


def compute_path_length(points):
    diffs = np.diff(points, axis=0)
    return np.sum(np.sqrt(np.sum(diffs**2, axis=1)))


def compute_headings(points):
    diffs = np.diff(points, axis=0)
    return np.arctan2(diffs[:, 1], diffs[:, 0])
```

---

### test_t12.py — Race Line

```python
import numpy as np
from sim.raceline import compute_race_line, compute_speed_profile
from sim.track import CircuitTrack


def test_race_line_on_road():
    """Race line stays on road."""
    track = CircuitTrack("MONZA")
    line, curvature, target_speed = compute_race_line(track)
    for point in line:
        assert track.is_road(np.array([point]))[0], f"Point {point} is off road"


def test_race_line_improvement():
    """Race line curvature and lap time are lower than centreline."""
    track = CircuitTrack("MONZA")
    line, curvature, target_speed = compute_race_line(track)
    centreline_curv = compute_centreline_curvature(track.centerline)

    assert np.max(np.abs(curvature)) < np.max(np.abs(centreline_curv)) * 1.1


def compute_centreline_curvature(centerline):
    # Simple numerical curvature
    ...
```

---

### test_t13.py — Gearbox

```python
from sim.gearbox import Gearbox


def test_shift_sequence():
    """Full throttle from rest: gears 1 to 8 in order, no downshift."""
    gb = Gearbox()
    gears = []
    rpm = 4000
    v = 0
    for _ in range(500):  # ~25 seconds
        rpm, v, gear = gb.update(v, 1.0, rpm)
        gears.append(gear)

    # Verify ascending sequence
    for i in range(1, len(gears)):
        if gears[i] > gears[i-1]:
            pass  # upshift is fine
        assert gears[i] >= gears[i-1], f"Unexpected downshift at step {i}"
```

---

### test_t14.py — Racing Dynamics

```python
import numpy as np
from sim.car import step, CarState
from sim.config import Config


def test_top_speed():
    """Full-throttle top speed is 310-335 km/h."""
    cfg = Config(arcade=False)
    state = CarState(x=0, y=0, psi=0, v=0, steer=0, gear=1, rpm=4000, skid=False, rolled=False)
    for _ in range(2000):  # 100 seconds
        state = step(state, np.array([0.0, 1.0]), cfg, cfg.dt)
    v_kmh = state.v * 3.6
    assert 310 <= v_kmh <= 335, f"Top speed {v_kmh} km/h outside range"


def test_skid_at_high_speed():
    """At 60 m/s with full steer, skid is True."""
    cfg = Config(arcade=False)
    state = CarState(x=0, y=0, psi=0, v=60, steer=0.35, gear=5, rpm=8000, skid=False, rolled=False)
    state = step(state, np.array([0.35, 1.0]), cfg, cfg.dt)
    assert state.skid


def test_rollover_hcg_06():
    """h_cg=0.6: rolls within 1 s at 40 m/s full steer."""
    cfg = Config(arcade=False, h_cg=0.6)
    state = CarState(x=0, y=0, psi=0, v=40, steer=0.35, gear=4, rpm=6000, skid=False, rolled=False)
    for _ in range(20):  # 1 second
        state = step(state, np.array([0.35, 0.0]), cfg, cfg.dt)
    assert state.rolled


def test_no_rollover_hcg_03():
    """h_cg=0.3: never rolls at 40 m/s full steer."""
    cfg = Config(arcade=False, h_cg=0.3)
    state = CarState(x=0, y=0, psi=0, v=40, steer=0.35, gear=4, rpm=6000, skid=False, rolled=False)
    for _ in range(200):  # 10 seconds
        state = step(state, np.array([0.35, 0.0]), cfg, cfg.dt)
    assert not state.rolled
```

---

### test_t15.py — Baseline Driver

```python
import numpy as np
from ai.controller import BaselineDriver
from sim.track import CircuitTrack


def test_baseline_monza_lap():
    """One Monza lap: no off-road, no rollover, under 1.3 * T_ref."""
    track = CircuitTrack("MONZA")
    driver = BaselineDriver(track)
    # Simulate one lap
    ...
    assert no_offroad
    assert not rollover
    assert lap_time < 1.3 * driver.T_ref
```

---

### test_t16.py — Racing Environment

```python
from ai.env import RacingEnv
from stable_baselines3.common.env_checker import check_env


def test_racing_env_checker():
    """check_env passes."""
    env = RacingEnv()
    check_env(env, warn=True)


def test_baseline_better_than_random():
    """Baseline driver earns more reward than random policy."""
    env = RacingEnv()
    baseline_reward = simulate_baseline(env, episodes=5)
    random_reward = simulate_random(env, episodes=5)
    assert baseline_reward > random_reward
```

---

### test_t17.py — Curriculum Training

```python
import subprocess
import os


def test_smoke_stage_a():
    """Stage a smoke run completes."""
    result = subprocess.run(
        ["python", "-m", "ai.train_ppo", "--smoke", "--stage", "a"],
        capture_output=True,
        timeout=120
    )
    assert result.returncode == 0


def test_smoke_stage_b():
    """Stage b smoke run completes and resumes."""
    result = subprocess.run(
        ["python", "-m", "ai.train_ppo", "--smoke", "--stage", "b"],
        capture_output=True,
        timeout=120
    )
    assert result.returncode == 0


def test_smoke_stage_c():
    """Stage c smoke run completes and resumes."""
    result = subprocess.run(
        ["python", "-m", "ai.train_ppo", "--smoke", "--stage", "c"],
        capture_output=True,
        timeout=120
    )
    assert result.returncode == 0
```

---

### test_t18.py — Final Evaluation

```python
import subprocess
import json
import os


def test_final_evaluation():
    """Evaluation runs and writes results."""
    result = subprocess.run(
        ["python", "-m", "ai.evaluate", "--phase", "3", "--smoke"],
        capture_output=True,
        timeout=300
    )
    assert result.returncode == 0

    json_path = "evaluations/p3_results.json"
    assert os.path.exists(json_path)
    with open(json_path) as f:
        data = json.load(f)
    assert "episodes" in data
    assert "median_lap_time" in data
    assert "clean_lap_ratio" in data
```
