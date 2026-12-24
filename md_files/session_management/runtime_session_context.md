# Runtime Session Context

## Purpose
Track the state of each task session for resumption, debugging, and handoff between sessions.
This file is the single source of truth for where the project stands.

---

## Current State

| Field             | Value          |
| ----------------- | -------------- |
| Current Task      | T5             |
| Phase             | 1 (Straight)   |
| Last Completed    | T4             |
| Blocked On        | (none)         |
| Last Updated      | 2026-12-24 16:43 |
| Total Tasks       | 31 (`T0–T30`)  |
| Tasks Completed   | 5 (`T0–T4`)    |

---

## Task Execution Log

### T0. Scaffold

| Field            | Value        |
| ---------------- | ------------ |
| Status           | PASS         |
| Started          | 2026-12-24 12:37 |
| Completed        | 2026-12-24 12:46 |
| Duration         | ~9m          |
| Tries            | 1            |
| Session ID       | ses_d59c0fbe0ffekPYa96baASPSF5 |
| Files Created    | `sim/__init__.py`, `ai/__init__.py`, `apps/__init__.py`, `requirements.txt`, `.gitignore`, `docs/SPEC.md`, `tests/test_scaffold.py` |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
Scaffold, venv, and SPEC.md created; pytest passes.
```

**Blocker Details:**
```
(none)
```

---

### T1. Config and Basic Car

| Field            | Value        |
| ---------------- | ------------ |
| Status           | PASS (2 warnings in `test_car.py`) |
| Started          | 2026-12-24 12:55 |
| Completed        | 2026-12-24 16:23 |
| Duration         | ~15m active  |
| Tries            | 2            |
| Session ID       | #004–#006    |
| Files Created    | `sim/config.py`, `sim/car.py`, `test_car.py` |
| Files Modified   | `sim/config.py`, `sim/car.py` |
| Scope Violations | 0            |

**Session Notes:**
```
CarConfig, CarState, step() implemented and verified in pytest.
```

---

### T2. Straight Track

| Field            | Value        |
| ---------------- | ------------ |
| Status           | PASS         |
| Started          | 2026-12-24 15:10 |
| Completed        | 2026-12-24 16:07 |
| Duration         | ~10m         |
| Tries            | 1            |
| Session ID       | #006         |
| Files Created    | `sim/track.py` |
| Files Modified   | `sim/track.py` |
| Scope Violations | 0            |

**Session Notes:**
```
2-lane Track implemented (width=10.0, lanes, is_off_road, get_lane_following_steering).
```

---

### T3. Renderer and Manual Driving

| Field            | Value        |
| ---------------- | ------------ |
| Status           | PASS         |
| Started          | 2026-12-24 14:37 |
| Completed        | 2026-12-24 16:16 |
| Duration         | ~15m         |
| Tries            | 1            |
| Session ID       | #006         |
| Files Created    | `sim/render.py`, `apps/demo_p1.py`, `apps/demo_gui.py`, `tests/test_demo_gui.py` |
| Files Modified   | `apps/demo_gui.py` |
| Scope Violations | 0            |

**Session Notes:**
```
car-demo (apps/demo_gui.py) 2-lane Pygame UI with START/PAUSE, Left/Right steer + auto-return, off-road reset, rays & autosteer HUD.
```

---

### T4. Road Detector

| Field            | Value        |
| ---------------- | ------------ |
| Status           | PASS         |
| Started          | 2026-12-24 15:50 |
| Completed        | 2026-12-24 16:38 |
| Duration         | ~48m         |
| Tries            | 2            |
| Session ID       | #006         |
| Files Created    | `sim/sensors.py`, `ai/detector.py`, `test_detector.py`, `models/detector.pt`, `logs/detector_metrics.csv` |
| Files Modified   | `ai/detector.py` |
| Scope Violations | 0            |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T5. Auto-Centre Assist

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T6. Oval Generator

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T7. Ray Sensors

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T8. Gym Environment

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T9. PPO Training

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T10. Evaluate and Demo

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T11. Circuit Generator

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T12. Race Line

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T13. 8-Speed Gearbox

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T14. Dynamics

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T15. Baseline Driver

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T16. Racing Environment

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T17. Curriculum Training

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

### T18. Final Evaluation

| Field            | Value        |
| ---------------- | ------------ |
| Status           | _pending_    |
| Started          | (never)      |
| Completed        | (never)      |
| Duration         | (never)      |
| Tries            | 0            |
| Session ID       | (never)      |
| Files Created    | (none)       |
| Files Modified   | (none)       |
| Scope Violations | 0            |

**Session Notes:**
```
_pending_
```

---

## Session Resume Protocol

When starting a new session, read this file and:

1. Find the first `_pending_` or `BLOCKED` task
2. Read the corresponding task card from the phase-specific docs
3. Check the "Session Notes" of the previous task for any context
4. Read `docs/SPEC.md` for the full specification
5. Begin work on that task only
6. Update this file with completion info

## Blocking Resolution

If a task is BLOCKED:

1. Record the blocker reason in the task's "Blocker Details" section
2. Attempt 3 fixes (document each in Session Notes)
3. If still blocked: escalate with full context for human review
4. Do NOT proceed to the next task until resolved
