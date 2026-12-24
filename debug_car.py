#!/usr/bin/env python3
"""Debug script to understand car behavior."""

import numpy as np
from sim.config import CarConfig, CarState, step

def debug_car_behavior():
    """Debug the car behavior to understand what's happening."""
    cfg = CarConfig()
    print(f"Car config: wheelbase={cfg.wheelbase}, max_steer={cfg.max_steer}")
    
    # Start with a car at origin, heading right (psi = 0)
    state = CarState(x=0.0, y=0.0, psi=0.0, v=10.0, steer=0.1, gear=1, rpm=1000.0, skid=False, rolled=False)
    
    print(f"Initial state: x={state.x}, y={state.y}, psi={state.psi}, v={state.v}, steer={state.steer}")
    
    # Run for 5 steps to see what happens
    for i in range(5):
        print(f"\nStep {i}:")
        print(f"  Before: x={state.x:.2f}, y={state.y:.2f}, psi={state.psi:.4f}, v={state.v:.2f}")
        state = step(state, (0.1, 1.0), cfg, 0.05)
        print(f"  After:  x={state.x:.2f}, y={state.y:.2f}, psi={state.psi:.4f}, v={state.v:.2f}")
    
    # Calculate expected radius
    expected_radius = (state.v ** 2) / (np.tan(0.1) * cfg.wheelbase)
    print(f"\nExpected radius: {expected_radius:.2f}")
    
    # Calculate actual distance from origin
    distance = np.sqrt(state.x**2 + state.y**2)
    print(f"Actual distance from origin: {distance:.2f}")

if __name__ == "__main__":
    debug_car_behavior()