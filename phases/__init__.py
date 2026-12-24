"""Phase registry so every phase (1-6) is isolated, maintainable, and callable on demand."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PhaseSpec:
    phase: int
    name: str
    entrypoint: str
    model_path: str
    description: str


PHASES: dict[int, PhaseSpec] = {
    1: PhaseSpec(1, "Phase 1: Straight + CNN", "phases.phase1", "models/detector.pt", "2-lane straight road, CNN/auto-return, start/finish"),
    2: PhaseSpec(2, "Phase 2: Oval PPO", "apps.demo_p2", "models/p2_smoke.zip", "NASCAR-style oval + 13 ray sensors + PPO"),
    3: PhaseSpec(3, "Phase 3: Monza Race", "apps.demo_p3", "models/p3_final.zip", "Monza circuit + 8-speed gearbox + curriculum PPO"),
    4: PhaseSpec(4, "Phase 4: Multi-Racers", "apps.demo_p4", "models/p4_racers.zip", "4-8 autonomous racers overtaking & avoiding collisions"),
    5: PhaseSpec(5, "Phase 5: Signals & Traffic", "apps.demo_p5", "models/p5_traffic.zip", "Custom roads, signals, speed control, Clear/Traffic mode"),
    6: PhaseSpec(6, "Phase 6: A->B City + Hazards", "apps.demo_p6", "models/p6_city.zip", "A->B shortest path, jaywalking & full collision physics"),
}


def run_phase(phase: int, *, headless: bool = False, steps: int = 0) -> int:
    """Run any phase (1-6) independently on demand."""
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase}; expected 1..6")
    spec = PHASES[phase]
    try:
        mod = importlib.import_module(spec.entrypoint)
    except ModuleNotFoundError:
        print(f"[{spec.name}] entrypoint '{spec.entrypoint}' is not implemented yet.")
        return 2
    if hasattr(mod, "run_demo"):
        mod.run_demo(headless=headless, steps=steps)
        return 0
    if hasattr(mod, "main"):
        argv = []
        if headless:
            argv.append("--headless")
        if steps > 0:
            argv.extend(["--steps", str(steps)])
        return int(mod.main(argv) or 0)
    raise RuntimeError(f"Entrypoint {spec.entrypoint} has neither run_demo nor main")
