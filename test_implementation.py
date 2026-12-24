#!/usr/bin/env python3
"""
Test script to verify the T4 implementation (road detector).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

# Test imports
from sim.sensors import ego_patch
from sim.track import Track
from sim.config import CarConfig, CarState
import torch
import numpy as np

def test_ego_patch():
    """Test the ego_patch function."""
    print("Testing ego_patch function...")
    
    # Create track and car state
    track = Track(width=10.0, lane_width=3.0)
    cfg = CarConfig()
    
    # Create a simple car state
    state = CarState(x=0.0, y=0.0, psi=0.0, v=10.0, steer=0.0, gear=1, rpm=1000.0, skid=False, rolled=False)
    
    # Generate patch
    patch = ego_patch(track, state)
    
    print(f"Patch shape: {patch.shape}")
    print(f"Patch dtype: {patch.dtype}")
    print(f"Patch min value: {patch.min()}")
    print(f"Patch max value: {patch.max()}")
    
    # Check that patch is 64x64
    assert patch.shape == (64, 64), f"Expected shape (64, 64), got {patch.shape}"
    
    # Check that values are in expected range
    assert patch.min() >= 0.0, "Patch values should be non-negative"
    assert patch.max() <= 1.0, "Patch values should be <= 1.0"
    
    print("ego_patch test passed!")

def test_track_methods():
    """Test the Track methods."""
    print("Testing Track methods...")
    
    track = Track(width=10.0, lane_width=3.0)
    
    # Test is_road method
    state = CarState(x=0.0, y=0.0, psi=0.0, v=10.0, steer=0.0, gear=1, rpm=1000.0, skid=False, rolled=False)
    is_road = track.is_road(state)
    print(f"is_road result: {is_road}")
    
    # Test mask method
    patch = track.mask(state)
    print(f"mask shape: {patch.shape}")
    assert patch.shape == (64, 64), f"Expected shape (64, 64), got {patch.shape}"
    
    # Test frenet method
    s, d = track.frenet(state)
    print(f"frenet result: s={s}, d={d}")
    
    print("Track methods test passed!")

def test_detector_model():
    """Test that the detector model works with the correct parameter count."""
    print("Testing detector model...")
    
    # Import the detector
    from ai.detector import RoadDetector
    
    # Create model
    model = RoadDetector()
    
    # Check parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {total_params} parameters")
    
    # Should be less than 100k parameters
    assert total_params < 100000, f"Model has {total_params} parameters, exceeds 100k limit"
    
    # Test forward pass with dummy input
    dummy_input = torch.randn(1, 1, 64, 64)  # batch_size=1, channels=1, height=64, width=64
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Sample output: {output}")
    
    assert output.shape == (1, 2), f"Expected output shape (1, 2), got {output.shape}"
    
    print("Detector model test passed!")

if __name__ == "__main__":
    print("Running T4 implementation tests...")
    test_ego_patch()
    test_track_methods()
    test_detector_model()
    print("All tests passed!")