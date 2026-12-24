# Self-Driving Car Simulation Project - Execution Guide

This document provides detailed instructions for executing the self-driving car simulation project in the correct order, referring to the documentation files created in the `md_files/` directory.

## Project Overview

This is a 3-phase self-driving car simulation project:
1. **Phase 1**: Straight road with basic car dynamics and manual driving
2. **Phase 2**: NASCAR-style oval with ML-based control and PPO training
3. **Phase 3**: Monza-style circuit with full racing dynamics, race line optimization, and PPO training

## Execution Flow

### Phase 1: Straight Road (Tasks T0-T5)

Start with Phase 1 tasks in sequential order:

1. **T0. Scaffold** - Create project structure and basic files
2. **T1. Config and Basic Car** - Implement core physics and car dynamics
3. **T2. Straight Track** - Create straight track representation
4. **T3. Renderer and Manual Driving** - Add visualization and manual controls
5. **T4. Road Detector** - Implement CNN for road detection
6. **T5. Auto-Centre Assist** - Add AI-based auto-centering functionality

### Phase 2: NASCAR-Style Oval (Tasks T6-T10)

Continue with Phase 2 tasks in sequential order:

7. **T6. Oval Generator** - Create oval track generator
8. **T7. Ray Sensors** - Add ray-casting sensor system
9. **T8. Gym Environment** - Create Gymnasium environment for RL
10. **T9. PPO Training** - Train PPO agent on oval track
11. **T10. Evaluate and Demo** - Evaluate training results and create demo

### Phase 3: Monza Circuit (Tasks T11-T18)

Complete with Phase 3 tasks in sequential order:

12. **T11. Circuit Generator** - Create Monza-style circuit generator
13. **T12. Race Line** - Compute optimal race line and speed profile
14. **T13. 8-Speed Gearbox** - Implement realistic gearbox simulation
15. **T14. Dynamics** - Upgrade to full racing dynamics (speed, skid, rollover)
16. **T15. Baseline Driver** - Create non-ML baseline driver for validation
17. **T16. Racing Environment** - Create final racing environment for PPO
18. **T17. Curriculum Training** - Implement curriculum training with progressive difficulty
19. **T18. Final Evaluation** - Run full evaluation and demo

## Documentation References

### Core Documentation Files
- `00-overview.md` - Project roadmap and architecture
- `01-architecture.md` - System module diagram and data flow
- `02-neural-models.md` - Neural network architectures and observation spaces
- `03-design-theory.md` - Physics models, control strategies, and reward design
- `04-algorithm-selection.md` - Detailed algorithm choices with alternatives

### Phase-Specific Documentation
- `05-phase-1.md` - Phase 1 task cards with build steps and checks
- `06-phase-2.md` - Phase 2 task cards with build steps and checks
- `07-phase-3.md` - Phase 3 task cards with build steps and checks

### Testing and Quality Assurance
- `08-test-cases.md` - Complete test suite for all 19 tasks
- `09-audit.md` - Audit checklists for verification

### Development Tracking
- `10-development-updates.md` - Development log template for tracking progress
- `session_management/runtime_session_context.md` - Session state tracking for resumption

## Execution Instructions

### Before Starting Any Task
1. Read the task card from the relevant phase document
2. Review the audit checklist for that task
3. Examine the test cases to understand what needs to be verified
4. Check `runtime_session_context.md` to see the current task status and any blockers

### During Task Execution
1. Follow the build steps specified in the task card
2. Verify each check item as you implement
3. Document your progress in `development_updates.md`
4. Update `runtime_session_context.md` with session information and status

### After Completing a Task
1. Run the corresponding tests to verify correctness
2. Complete the audit checklist
3. Mark the task as complete in `runtime_session_context.md`
4. Update the development scorecard

## Key Resources

### Core Modules to Implement
- `sim/config.py` - Configuration dataclass
- `sim/car.py` - Car physics and dynamics
- `sim/track.py` - Track representation
- `sim/sensors.py` - Sensor systems
- `sim/render.py` - Rendering and visualization
- `ai/detector.py` - Road detection CNN
- `ai/controller.py` - AI controllers
- `ai/env.py` - Gymnasium environment
- `ai/train_ppo.py` - PPO training script
- `ai/evaluate.py` - Evaluation scripts
- `apps/demo_p1.py`, `demo_p2.py`, `demo_p3.py` - Demo applications

### File Organization
- All new files should be under the appropriate module structure
- No modifications to `tests/` or `docs/SPEC.md` directories
- All new files must be under 250 lines
- Keep dependencies minimal and explicit

## Session Management

Use `runtime_session_context.md` to track:
- Current task status
- Session IDs for resumption
- Files created/modified
- Scope violations
- Blocker details

This ensures proper handoff between AI sessions and allows for recovery from failures.

## Testing

All implementation must pass the tests in `08-test-cases.md`:
- Run `pytest` to validate all tests
- Each task's check items must be verified by the corresponding test
- Smoke runs should be completed before moving to next task