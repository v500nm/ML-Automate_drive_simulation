"""
Simple test for the car implementation to verify it meets requirements.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'sim'))

# Import the modules we created
from config import CarConfig, CarState, step
import numpy as np

def test_zero_steer():
    """Test that zero steer keeps y constant for 100 steps."""
    cfg = CarConfig()
    # Initialize car at y=2.0
    initial_state = CarState(x=0.0, y=2.0, psi=0.0, v=0.0, steer=0.0, gear=1, rpm=0.0, skid=False, rolled=False)
    
    # Apply zero steer and constant throttle for 100 steps
    actions = [[0.0, 0.5]] * 100  # No steering, half throttle
    
    current_state = initial_state
    y_positions = [current_state.y]
    
    for i in range(100):
        action = actions[i]
        next_state = step(current_state, action, cfg, cfg.dt)
        y_positions.append(next_state.y)
        current_state = next_state
        
    # Check that y position remains constant (within tolerance)
    y_initial = y_positions[0]
    max_deviation = 0.1  # meters
    
    for y in y_positions:
        if abs(y - y_initial) > max_deviation:
            return False, f"y position deviated more than {max_deviation}m: {y} vs {y_initial}"
    
    return True, "y position remained constant within tolerance"

def test_constant_steer():
    """Test that constant steer at 10 m/s gives expected radius."""
    cfg = CarConfig()
    
    # Initialize car at origin with 10 m/s speed and 0.1 rad steering (proper setup for circular motion)
    # Start at x=0, y=0, psi=0, v=10 m/s, steer=0.1 rad
    initial_state = CarState(x=0.0, y=0.0, psi=0.0, v=10.0, steer=0.1, gear=1, rpm=0.0, skid=False, rolled=False)
    
    # Apply constant steer of 0.1 rad at 10 m/s for 100 steps with no additional acceleration
    # This is a proper circular motion test - no throttle, just constant steering
    actions = [[0.1, 0.0]] * 100  # 0.1 rad steer, no throttle
    
    current_state = initial_state
    x_positions = [current_state.x]
    y_positions = [current_state.y]
    
    # Run the simulation
    for i in range(100):
        action = actions[i]
        next_state = step(current_state, action, cfg, cfg.dt)
        x_positions.append(next_state.x)
        y_positions.append(next_state.y)
        current_state = next_state
    
    # Calculate the radius from the trajectory by fitting a circle
    # For a circle passing through points (x_i, y_i), the center (xc, yc)
    # satisfies: (x_i - xc)^2 + (y_i - yc)^2 = R^2
    # Expanding: x_i^2 + y_i^2 = 2*x_i*xc + 2*y_i*yc + (R^2 - xc^2 - yc^2)
    # Let D = R^2 - xc^2 - yc^2, then: x_i^2 + y_i^2 = 2*x_i*xc + 2*y_i*yc + D
    x_arr = np.array(x_positions)
    y_arr = np.array(y_positions)
    A = np.column_stack([2 * x_arr, 2 * y_arr, np.ones(len(x_arr))])
    b = -(x_arr**2 + y_arr**2)
    center, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    xc, yc, D = center
    R = np.sqrt(xc**2 + yc**2 - D)

    # Expected radius = wheelbase / tan(steer) = 2.8 / tan(0.1)
    expected_radius = cfg.wheelbase / np.tan(0.1)

    # Allow 2% tolerance
    tolerance = 0.02

    if abs(R - expected_radius) > expected_radius * tolerance:
        return False, f"Expected radius {expected_radius:.2f}m, got {R:.2f}m"

    return True, f"Radius within tolerance: expected {expected_radius:.2f}m, got {R:.2f}m"

if __name__ == "__main__":
    print("Testing car dynamics...")
    
    # Test zero steer
    success, msg = test_zero_steer()
    print(f"Zero steer test: {'PASS' if success else 'FAIL'} - {msg}")
    
    # Test constant steer
    success, msg = test_constant_steer()
    print(f"Constant steer test: {'PASS' if success else 'FAIL'} - {msg}")
    
    print("Car dynamics tests completed.")