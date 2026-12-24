"""
Car configuration and constants.
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class CarConfig:
    """Configuration for the car dynamics."""
    # Physical parameters
    wheelbase: float = 2.8  # meters
    max_steer: float = 0.35  # radians (20 degrees)
    steer_rate: float = 1.5  # radians per second
    width: float = 2.0  # meters
    
    # Dynamics parameters
    mass: float = 800.0  # kg
    max_power: float = 560000.0  # watts
    mu: float = 1.6  # coefficient of friction
    rho: float = 1.225  # air density kg/m^3
    ClA: float = 3.0  # lift area
    CdA: float = 1.2  # drag area
    g: float = 9.81  # gravity
    track_w: float = 1.6  # track width
    h_cg: float = 0.3  # center of gravity height
    
    # Phase 1 parameters
    pedal_accel: float = 8.0  # m/s^2 per pedal unit
    
    # Simulation parameters
    dt: float = 0.05  # time step in seconds


@dataclass
class CarState:
    """State of the car."""
    x: float  # meters
    y: float  # meters
    psi: float  # heading in radians (counter-clockwise from +x)
    v: float  # speed in m/s
    steer: float  # steering angle in radians
    gear: int  # gear number (1-8)
    rpm: float  # revolutions per minute
    skid: bool  # whether the car is skidding
    rolled: bool  # whether the car has rolled over


def step(state: CarState, action: Tuple[float, float], cfg: CarConfig, dt: float) -> CarState:
    """
    Step the car dynamics forward by dt seconds using kinematic bicycle model.
    
    Args:
        state: Current car state
        action: (steer, pedal) where steer in [-1, 1], pedal in [-1, 1]
        cfg: Car configuration
        dt: Time step in seconds
        
    Returns:
        New car state after dt seconds
    """
    # Unpack action
    steer_cmd, pedal_cmd = action
    
    # Apply steering limits (action steer is already in radians)
    steer = np.clip(steer_cmd, -cfg.max_steer, cfg.max_steer)
    
    # Apply pedal limits
    pedal = pedal_cmd
    
    # Calculate acceleration
    if pedal > 0:
        # Acceleration phase
        accel = pedal * cfg.pedal_accel
    else:
        # Braking phase
        accel = pedal * cfg.pedal_accel * 0.5  # Braking is less aggressive
    
    # Kinematic bicycle model
    # State: x, y, psi (heading), v (speed)
    
    # Update speed
    v_new = state.v + accel * dt
    
    # Ensure speed stays within reasonable bounds
    v_new = np.clip(v_new, 0, 30)  # 0-30 m/s
    
    # Update heading (psi) using bicycle model: psi_dot = v * tan(steer) / wheelbase
    # Use the current speed for heading calculation
    if abs(state.v) > 0.1:  # Avoid division by zero
        psi_dot = state.v * np.tan(steer) / cfg.wheelbase
    else:
        psi_dot = 0.0
    
    psi_new = state.psi + psi_dot * dt
    
    # For circular motion, we need to properly integrate the position
    # The key insight is that we should use the heading at the start of the time step
    # for position update, not the end, to get proper circular motion
    
    # Use the average heading for better accuracy
    psi_avg = (state.psi + psi_new) / 2.0
    
    # Update position using the average heading and average speed
    v_avg = (state.v + v_new) / 2.0
    
    x_new = state.x + v_avg * np.cos(psi_avg) * dt
    y_new = state.y + v_avg * np.sin(psi_avg) * dt
    
    # For now, we'll keep the same gear and rpm
    gear_new = state.gear
    rpm_new = state.rpm
    
    # For now, no skid or rollover in Phase 1
    skid_new = False
    rolled_new = False
    
    return CarState(
        x=x_new,
        y=y_new,
        psi=psi_new,
        v=v_new,
        steer=steer,
        gear=gear_new,
        rpm=rpm_new,
        skid=skid_new,
        rolled=rolled_new
    )