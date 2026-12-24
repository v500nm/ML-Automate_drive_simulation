# Phases 4–6 Documentation — Multi-Racers, Custom Traffic & A→B City Navigation

## Phase 4: Multi-Agent Autonomous Racers & Overtaking (`T19–T22`)

- **Goal:** `4–8` autonomous racers compete on Oval/Monza to overtake and win while avoiding off-road exits and car-to-car collisions.
- **Modules:**
  - `sim/traffic.py`, `sim/sensors.py` (`T19`): Multi-car state manager, 2D oriented bounding-box / circle collision check (`collide_cars`), relative radar (`nearest_ahead_dist`, `nearest_ahead_rel_v`, `left_clear`, `right_clear`).
  - `ai/multi_env.py` (`T20`): Multi-racer Gymnasium environment (`+0.1*progress_m + 5.0*overtake_bonus - 30.0*collision - 20.0*off_road`).
  - `ai/train_ppo.py --phase 4` (`T21`): Saves `models/p4_racers.zip` and logs `logs/ppo_p4_racers.csv`.
  - `apps/demo_p4.py` (`T22`): Race rank (`1st..N`), overtakes, lap times, collision/off-road counters.

---

## Phase 5: Custom Road Builder, Signals, Speed Control & Traffic Mode (`T23–T26`)

- **Goal:** Composable road network with traffic lights, custom target speed + smooth accel/decel, and `CLEAR` vs `TRAFFIC` driving modes.
- **Modules:**
  - `sim/road_builder.py` (`T23`): Straight/curved segments, 2/4-lane roads, 4-way intersections, stop lines, JSON save/load under `data/custom_roads/`.
  - `sim/signals.py` (`T24`): Timed `GREEN -> YELLOW -> RED` intersection controllers (`SignalGroup`), stop-line compliance.
  - `ai/controller.py`, `sim/traffic.py` (`T25`):
    - Custom target speed (`10–120 km/h`) with jerk-capped PID accel/decel.
    - **`CLEAR` mode:** Free cruise at target speed.
    - **`TRAFFIC` mode:** Adaptive headway following + automatic safe overtake when blocked.
  - `apps/demo_p5.py` (`T26`): Interactive road-builder, signal, speed, and `CLEAR / TRAFFIC` mode demo.

---

## Phase 6: A→B Shortest Path, Jaywalking, Collision Physics & Unified GUI (`T27–T30`)

- **Goal:** Full city navigation with dynamic traffic-aware routing, sudden jaywalkers, full collision physics, and one-click phase switching in `car-demo`.
- **Modules:**
  - `ai/router.py`, `sim/road_builder.py` (`T27`): Clickable **Point A** and **Point B** with dynamic A*/Dijkstra weighted by live edge congestion (`edge_cost = length * (1 + congestion_factor)`).
  - `sim/hazards.py`, `sim/car.py` (`T28`): Sudden jaywalker crossings + 2D impulse collision physics + TTC emergency braking/swerve detection.
  - `ai/train_ppo.py --phase 6`, `ai/evaluate.py` (`T29`): Saves `models/p6_city.zip`, logs `logs/ppo_p6_city.csv`.
  - `apps/demo_gui.py` (`T30`): Unified **`car-demo` Phase 1–6 Dropdown** to switch simulations and load each phase's trained model.
