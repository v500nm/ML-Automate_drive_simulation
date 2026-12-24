#!/usr/bin/env python3
"""Debug script to understand the radius calculation."""

import numpy as np
from sim.config import CarConfig, CarState, step

def debug_radius():
    """Debug what radius we're getting."""
    cfg = CarConfig()
    
    # Initialize car at origin with 10 m/s speed and 0.1 rad steering
    initial_state = CarState(x=0.0, y=0.0, psi=0.0, v=10.0, steer=0.1, gear=1, rpm=0.0, skid=False, rolled=False)
    
    print(f"Config: wheelbase={cfg.wheelbase}, max_steer={cfg.max_steer}")
    print(f"Expected radius = wheelbase / tan(steer) = {cfg.wheelbase} / tan(0.1) = {cfg.wheelbase / np.tan(0.1):.2f}")
    
    # Run for a few steps to see the path
    current_state = initial_state
    x_positions = [current_state.x]
    y_positions = [current_state.y]
    
    print(f"Initial: x={current_state.x:.2f}, y={current_state.y:.2f}, psi={current_state.psi:.4f}")
    
    for i in range(10):
        action = [0.1, 0.0]  # 0.1 rad steer, no throttle
        next_state = step(current_state, action, cfg, cfg.dt)
        x_positions.append(next_state.x)
        y_positions.append(next_state.y)
        print(f"Step {i+1}: x={next_state.x:.2f}, y={next_state.y:.2f}, psi={next_state.psi:.4f}, v={next_state.v:.2f}")
        current_state = next_state
    
    # Calculate distances from origin
    distances = [np.sqrt(x**2 + y**2) for x, y in zip(x_positions, y_positions)]
    print(f"Distances from origin: {distances}")
    print(f"Max distance: {max(distances):.2f}")
    
    # Calculate the actual radius from the path
    # For circular motion, we can estimate the center and radius
    # If we have points on a circle, we can find the center
    # But for now, let's just see if the distances are consistent with expected radius
    
if __name__ == "__main__":
    debug_radius()