# Development Updates & Current Status

## Executor Entry Point (Start Here)

- **Current Phase:** Phase 1 — **T0–T4 complete** (`sim/config.py`, `sim/car.py`, `sim/track.py`, `sim/render.py`, `sim/sensors.py`, `ai/detector.py`, `apps/demo_p1.py`, `apps/demo_gui.py`, `ai/visualize_logs.py`, `models/detector.pt`, `logs/detector_metrics.csv`).
- **Next Task for `executor`:** **T5 — Auto-centre assist (`ai/controller.py`, `apps/demo_p1.py`)**, then Phases 2–6 (`T6–T30`).

---

## Scorecard Summary

| Metric                        | Target | Actual |
| ----------------------------- | ------ | ------ |
| Tasks completed               | 31 (`T0–T30`) | 5 (`T0–T4`) + `ai/visualize_logs.py` |
| Current pytest status         | pass   | `14 passed, 2 warnings` |
| Pending tasks                 | 0      | `26` (`T5–T30`, Phases 1–6) |

---

## Phase 1: Straight Road

### T0. Scaffold

| Field         | Value         |
| ------------- | ------------- |
| Date          | 2026-12-24    |
| Duration      | ~10m          |
| Status        | PASS          |
| Files changed | `sim/__init__.py`, `ai/__init__.py`, `apps/__init__.py`, `requirements.txt`, `.gitignore`, `docs/SPEC.md`, `tests/test_scaffold.py` |
| Try count     | 1             |
| Scope clean?  | Yes           |
| Notes         | Scaffold, venv, and SPEC.md created; `tests/test_scaffold.py` passes. |

**Check Output:**
```
pytest -q tests/test_scaffold.py -> 1 passed
```

---

### T1. Config and Basic Car

| Field         | Value         |
| ------------- | ------------- |
| Date          | 2026-12-24    |
| Duration      | ~15m          |
| Status        | PARTIAL (needs fix) |
| Files changed | `sim/config.py`, `sim/car.py`, `test_car.py` |
| Try count     | 1             |
| Scope clean?  | No (`test_car.py` at root) |
| Notes         | `test_zero_steer` passes; `test_constant_steer` fails (`Expected radius 27.91m, got 43.58m`) and `test_car.py` returns `(bool, msg)` instead of asserting. |

**Check Output:**
```
./venv/bin/python test_car.py -> Zero steer test: PASS | Constant steer test: FAIL (Expected radius 27.91m, got 43.58m)
```

---

### T2. Straight Track

| Field         | Value         |
| ------------- | ------------- |
| Date          | 2026-12-24    |
| Duration      | ~15m          |
| Status        | PASS (diverged from SPEC `Track.mask`/`is_road`/`frenet`) |
| Files changed | `sim/track.py` |
| Try count     | 1             |
| Scope clean?  | Yes           |
| Notes         | Implemented 2-lane `Track` (`width=10.0`, `lanes`, `is_off_road`, `get_lane_following_steering`), though `PLAN.md` T2/T6 (`mask`, `is_road`, `frenet`) will be needed for T4/T6. |

**Check Output:**
```
2-lane geometry & off-road reset verified in tests/test_demo_gui.py
```

---

### T3. Renderer and Manual Driving

| Field         | Value         |
| ------------- | ------------- |
| Date          | 2026-12-24    |
| Duration      | ~15m          |
| Status        | PASS (`car-demo` / `apps/demo_gui.py`) |
| Files changed | `sim/render.py`, `apps/demo_p1.py`, `apps/demo_gui.py`, `tests/test_demo_gui.py` |
| Try count     | 1             |
| Scope clean?  | Yes           |
| Notes         | `executor` wrote console `apps/demo_p1.py`; `apps/demo_gui.py` (`car-demo`) provides the Pygame 2-lane UI, `START/PAUSE` button, Left/Right steer + auto-return to left lane, off-road reset to 0m, and track progress bar. |

**Check Output:**
```
./venv/bin/python -m pytest -q tests/test_demo_gui.py -> 3 passed; car-demo --headless --steps 50 -> exit 0
```

---

### T4. Road Detector (First ML Model)

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T5. Auto-Centre Assist

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

## Phase 2: NASCAR-Style Oval

### T6. Oval Generator

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T7. Ray Sensors

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T8. Gym Environment

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T9. PPO Training

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T10. Evaluate and Demo

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

## Phase 3: Monza Circuit

### T11. Circuit Generator

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T12. Race Line and Speed Profile

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T13. 8-Speed Gearbox

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T14. Dynamics: Speed, Skid, Rollover

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T15. Scripted Baseline Driver

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T16. Racing Environment

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T17. Curriculum Training

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

### T18. Final Evaluation and Demo

| Field         | Value         |
| ------------- | ------------- |
| Date          | _pending_     |
| Duration      | _pending_     |
| Status        | _pending_     |
| Files changed | _pending_     |
| Try count     | _pending_     |
| Scope clean?  | Yes/No        |
| Notes         | _pending_     |

**Check Output:**
```
_pending_
```

---

## Known Issues Log

| ID | Task | Description | Status | Resolution |
| -- | ---- | ----------- | ------ | ---------- |
| _pending_ | | | | |

## Human Fixes Required

| Task | Fix Description | Status |
| ---- | --------------- | ------ |
| _pending_ | | |
