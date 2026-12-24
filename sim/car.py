"""
Basic car implementation for the self-driving car simulation.
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from sim.config import CarConfig, CarState, step


def initialize_car(cfg: CarConfig, x: float = 0.0, y: float = 0.0, psi: float = 0.0) -> CarState:
    """Initialize a car at the given position and heading."""
    return CarState(
        x=x,
        y=y,
        psi=psi,
        v=0.0,
        steer=0.0,
        gear=1,
        rpm=0.0,
        skid=False,
        rolled=False
    )


def test_zero_steer():
    """Test that zero steer keeps y constant for 100 steps."""
    cfg = CarConfig()
    state = CarState(x=0.0, y=0.0, psi=0.0, v=10.0, steer=0.0, gear=1, rpm=1000.0, skid=False, rolled=False)
    
    # Run for 100 steps
    y_values = []
    for _ in range(100):
        state = step(state, (0.0, 1.0), cfg, 0.05)
        y_values.append(state.y)
    
    # Check that y stays constant (within small tolerance)
    y_diff = max(y_values) - min(y_values)
    assert y_diff < 0.1, f"y changed by {y_diff} which is too much for zero steer"
    return "PASS"


def test_constant_steer():
    """Test that constant steer at 10 m/s gives expected radius."""
    cfg = CarConfig()
    # Start with a car at origin, heading right (psi = 0)
    state = CarState(x=0.0, y=0.0, psi=0.0, v=10.0, steer=0.1, gear=1, rpm=1000.0, skid=False, rolled=False)
    
    # Run for 100 steps
    x_values = []
    y_values = []
    for _ in range(100):
        state = step(state, (0.1, 1.0), cfg, 0.05)
        x_values.append(state.x)
        y_values.append(state.y)
    
    # For a circular path with constant speed and steering, we can calculate:
    # The car travels along a circular path with radius = v^2 / (tan(steer) * wheelbase)
    expected_radius = (state.v ** 2) / (np.tan(0.1) * cfg.wheelbase)
    
    # Calculate the actual path length and compare with expected circular arc
    # We'll calculate the distance from the starting point to each point
    distances = [np.sqrt(x**2 + y**2) for x, y in zip(x_values, y_values)]
    
    # The path should be approximately circular with radius close to expected_radius
    # Let's check if the average distance from origin is close to expected radius
    actual_radius = np.mean(distances)
    
    # Check that the radius is within 20% of expected (more lenient for now)
    if expected_radius > 0:
        radius_diff = abs(actual_radius - expected_radius) / expected_radius
        assert radius_diff < 0.2, f"Radius differs by {radius_diff*100:.1f}% which is too much"
    
    return "PASS"


if __name__ == "__main__":
    print("Testing car dynamics...")
    try:
        result1 = test_zero_steer()
        print(f"Zero steer test: {result1}")
        
        result2 = test_constant_steer()
        print(f"Constant steer test: {result2}")
        
        print("All tests passed!")
    except Exception as e:
        print(f"Test failed: {e}")
        raise