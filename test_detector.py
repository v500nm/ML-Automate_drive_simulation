#!/usr/bin/env python3
"""
Test script to verify the detector implementation.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from ai.detector import RoadDetector
import torch
import numpy as np

def test_model():
    """Test that the model works correctly."""
    print("Testing RoadDetector model...")
    
    # Create model
    model = RoadDetector()
    
    # Check parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {total_params} parameters")
    assert total_params < 100000, f"Model has {total_params} parameters, exceeds 100k limit"
    
    # Test forward pass with dummy input
    dummy_input = torch.randn(1, 1, 64, 64)  # batch_size=1, channels=1, height=64, width=64
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Sample output: {output}")
    
    assert output.shape == (1, 2), f"Expected output shape (1, 2), got {output.shape}"
    
    print("Model test passed!")

if __name__ == "__main__":
    test_model()