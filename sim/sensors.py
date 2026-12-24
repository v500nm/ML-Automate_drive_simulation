"""
Sensor simulation for the self-driving car.
Contains functions for generating sensor data like road patches.
"""

import numpy as np
from .config import CarConfig, CarState
from .track import Track

def ego_patch(track: Track, state: CarState, patch_size: int = 64) -> np.ndarray:
    """
    Generate a 64x64 mask of the road ahead from the car's perspective.
    
    Args:
        track: Track object with boundaries
        state: Current car state
        patch_size: Size of the square patch (default 64)
        
    Returns:
        64x64 numpy array representing the road ahead
    """
    # Create a 64x64 patch
    patch = np.zeros((patch_size, patch_size))
    
    # Define the viewing range: 0-32m ahead, ±16m sideways
    # This is in meters
    front_range = 32.0  # meters ahead
    side_range = 16.0   # meters sideways
    
    # Convert to pixel coordinates (assuming 1 meter = 2 pixels for resolution)
    meters_per_pixel = 0.5
    front_pixels = int(front_range / meters_per_pixel)
    side_pixels = int(side_range / meters_per_pixel)
    
    # Center of the patch (car is at the bottom center)
    center_x = patch_size // 2
    center_y = patch_size - 1  # Car is at the bottom
    
    # Generate road mask
    for y in range(patch_size):
        for x in range(patch_size):
            # Calculate relative position from car
            rel_x = (x - center_x) * meters_per_pixel
            rel_y = (center_y - y) * meters_per_pixel  # Note: y increases downward
            
            # Only consider points in front of car (rel_y >= 0)
            if rel_y >= 0:
                # Check if this point is on the road
                # Convert to track coordinates
                track_x = state.x + rel_x * np.cos(state.psi) - rel_y * np.sin(state.psi)
                track_y = state.y + rel_x * np.sin(state.psi) + rel_y * np.cos(state.psi)
                
                # Check if point is within track boundaries
                if (track.left_boundary <= track_y <= track.right_boundary and
                    track_x >= state.x):  # Only consider points ahead of car
                    
                    # Calculate distance to center line
                    center_dist = abs(track_y - track.center_line)
                    
                    # Road is considered to be within the track boundaries
                    # We'll mark the road with a value of 1.0
                    if center_dist <= track.lane_width / 2:
                        patch[y, x] = 1.0  # Road
                    elif center_dist <= track.width / 2:
                        patch[y, x] = 0.5  # Lane boundary
                    else:
                        patch[y, x] = 0.0  # Off road
    
    return patch