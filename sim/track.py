"""
Track and road boundary detection for the self-driving car simulation.
Handles lane detection, boundary checking, and auto-centering.
"""

import numpy as np
from typing import Tuple
from .config import CarConfig, CarState

class Track:
    """Represents the track with boundaries and lanes."""
    
    def __init__(self, width: float = 10.0, lane_width: float = 3.0):
        """
        Initialize track parameters.
        
        Args:
            width: Total track width in meters
            lane_width: Width of each lane in meters
        """
        self.width = width
        self.lane_width = lane_width
        self.left_boundary = -width / 2
        self.right_boundary = width / 2
        self.center_line = 0.0
        self.lanes = [
            self.left_boundary + lane_width / 2,  # Left lane center
            self.center_line,                     # Center lane
            self.right_boundary - lane_width / 2  # Right lane center
        ]
    
    def get_lane_center(self, lane_index: int) -> float:
        """Get the center position of a specific lane."""
        if 0 <= lane_index < len(self.lanes):
            return self.lanes[lane_index]
        return self.center_line
    
    def get_lane_index(self, position_y: float) -> int:
        """Determine which lane the car is in based on y position."""
        # Find the closest lane center
        distances = [abs(position_y - lane_center) for lane_center in self.lanes]
        return np.argmin(distances)
    
    def is_off_road(self, state: CarState) -> bool:
        """Check if car is off the road boundaries."""
        return (state.y < self.left_boundary or 
                state.y > self.right_boundary)
    
    def is_road(self, state: CarState) -> bool:
        """Check if car is on the road (within boundaries)."""
        return not self.is_off_road(state)
    
    def get_boundary_distance(self, state: CarState) -> Tuple[float, float]:
        """
        Get distance to left and right boundaries.
        
        Returns:
            Tuple of (distance_to_left_boundary, distance_to_right_boundary)
        """
        dist_left = state.y - self.left_boundary
        dist_right = self.right_boundary - state.y
        return (dist_left, dist_right)
    
    def auto_center(self, state: CarState, cfg: CarConfig) -> float:
        """
        Calculate steering adjustment to center the car in its lane.
        
        Args:
            state: Current car state
            cfg: Car configuration
            
        Returns:
            Steering angle adjustment to center the car
        """
        # Get distance to boundaries
        dist_left, dist_right = self.get_boundary_distance(state)
        
        # Calculate center of current lane
        lane_center = (self.left_boundary + self.right_boundary) / 2
        
        # Calculate steering adjustment to center the car
        # Simple proportional control
        center_offset = state.y - lane_center
        steer_adjustment = -center_offset * 0.1  # Proportional gain
        
        # Limit the steering adjustment
        steer_adjustment = np.clip(steer_adjustment, -cfg.max_steer, cfg.max_steer)
        
        return steer_adjustment
    
    def mask(self, state: CarState, patch_size: int = 64) -> np.ndarray:
        """
        Generate a 64x64 mask of the road ahead from the car's perspective.
        
        Args:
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
                    if (self.left_boundary <= track_y <= self.right_boundary and
                        track_x >= state.x):  # Only consider points ahead of car
                        
                        # Calculate distance to center line
                        center_dist = abs(track_y - self.center_line)
                        
                        # Road is considered to be within the track boundaries
                        # We'll mark the road with a value of 1.0
                        if center_dist <= self.lane_width / 2:
                            patch[y, x] = 1.0  # Road
                        elif center_dist <= self.width / 2:
                            patch[y, x] = 0.5  # Lane boundary
                        else:
                            patch[y, x] = 0.0  # Off road
        
        return patch
    
    def frenet(self, state: CarState) -> Tuple[float, float]:
        """
        Convert car state to Frenet coordinates (along track and lateral).
        
        Args:
            state: Current car state
            
        Returns:
            Tuple of (s, d) where s is distance along track and d is lateral distance from center
        """
        # For a straight track, s is just the x position
        s = state.x
        
        # d is the lateral distance from center line
        d = state.y - self.center_line
        
        return (s, d)

def detect_road_boundaries(state: CarState, track: Track) -> bool:
    """
    Detect road boundaries and handle car positioning.
    
    Args:
        state: Current car state
        track: Track object with boundaries
        
    Returns:
        True if car is on road, False if off road
    """
    return not track.is_off_road(state)

def handle_off_road(state: CarState, track: Track, cfg: CarConfig) -> CarState:
    """
    Handle when car goes off road - reset to center of track.
    
    Args:
        state: Current car state
        track: Track object with boundaries
        cfg: Car configuration
        
    Returns:
        New car state (reset to center)
    """
    # Reset car to center of track
    new_state = CarState(
        x=state.x,
        y=track.center_line,
        psi=state.psi,
        v=0.0,  # Stop the car
        steer=0.0,
        gear=state.gear,
        rpm=0.0,
        skid=state.skid,
        rolled=state.rolled
    )
    return new_state

def get_lane_following_steering(state: CarState, track: Track, cfg: CarConfig) -> float:
    """
    Calculate steering angle for lane following.
    
    Args:
        state: Current car state
        track: Track object with boundaries
        cfg: Car configuration
        
    Returns:
        Steering angle for lane following
    """
    # If car is off road, reset it
    if track.is_off_road(state):
        return 0.0  # No steering when off road
    
    # Calculate auto-centering steering
    auto_center_steer = track.auto_center(state, cfg)
    
    # Add some proportional control to keep car in lane
    lane_center = track.get_lane_center(track.get_lane_index(state.y))
    lane_offset = state.y - lane_center
    lane_steer = -lane_offset * 0.05  # Proportional gain
    
    # Combine the steering adjustments
    total_steer = auto_center_steer + lane_steer
    
    # Limit the steering
    total_steer = np.clip(total_steer, -cfg.max_steer, cfg.max_steer)
    
    return total_steer

def get_track_progress(state: CarState, track: Track) -> float:
    """
    Calculate track completion progress based on x position.
    
    Args:
        state: Current car state
        track: Track object
        
    Returns:
        Progress as a percentage (0-100)
    """
    # For a straight track, progress is based on x position
    # Assuming track goes from x=0 to x=1000 (arbitrary large value)
    max_x = 1000.0
    progress = (state.x / max_x) * 100.0
    return min(progress, 100.0)  # Cap at 100%