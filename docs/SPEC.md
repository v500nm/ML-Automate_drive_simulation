# Self-Driving Car Sim: Phase-wise ML Plan

Executor: local ~30B coding model (40K context). One task card per session.

| Phase | Track                         | What is learned                     | Result                        |
| ----- | ----------------------------- | ----------------------------------- | ----------------------------- |
| 1     | Straight road                 | CNN detects road offset and heading | You steer away, it re-centres |
| 2     | NASCAR-style oval             | Neural network policy (PPO)         | Car drives itself             |
| 3     | Generated Monza-style circuit | PPO with speed, grip and race line  | Fast, clean laps with 8 gears |

---

## 0. Rules for the executor

1. Do **one task** only. Edit only the files listed under **Files**.
2. `tests/` and `docs/SPEC.md` are **read-only**. Never edit, skip or weaken a test.
3. Finish by running the **Check** command and pasting its real output.
4. If a check fails after 3 attempts, stop and reply `BLOCKED: <reason>`.
5. Never claim PASS without output from this session.
6. No new dependencies. No file over 250 lines. No unrelated refactoring.
7. Do not start long training runs. Write the script, run its `--smoke` mode (under 2 minutes), and give the human the full command.

Reply format:

```
TASK: T<n>
STATUS: PASS | FAIL | BLOCKED
FILES CHANGED: ...
CHECK OUTPUT: ...
NOTES: ...
```

## 1. Stack and layout

Python 3.11+, numpy, scipy, torch (CPU), gymnasium, stable-baselines3, pygame, pytest. Custom 2D simulator; do not use CarRacing or highway-env. Train with `device="cpu"`.

```
sim/    config.py car.py track.py sensors.py gearbox.py raceline.py render.py
ai/     detector.py controller.py env.py train_ppo.py evaluate.py
apps/   demo_p1.py demo_p2.py demo_p3.py
tests/  (read-only)
docs/   SPEC.md (sections 0-2 of this plan)
models/ data/ (git-ignored)
```

## 2. Frozen conventions

- Units: metres, seconds, radians, m/s. `dt = 0.05`.
- Heading is counter-clockwise from +x. Positive steer = turn left.
- `e_y > 0`: car is left of centre. `e_psi > 0`: car points left of the road direction.
- Action: `[steer, pedal]`, each in [-1, 1]. Negative pedal = brake.
- All randomness takes an explicit seed.
- **No cheating:** the detector and policy observe only what their task card lists. True map values are used only for labels, reward, termination and metrics.

Interfaces:

```python
@dataclass
class CarState: x, y, psi, v, steer, gear, rpm, skid: bool, rolled: bool

step(state, action, cfg, dt) -> CarState

class Track:
    centerline: np.ndarray          # (N, 2), closed or open
    width: float
    mask: np.ndarray                # bool, True = road, 1 m per pixel
    def is_road(self, xy) -> np.ndarray
    def frenet(self, x, y, psi) -> tuple[s, e_y, e_psi]
```

---