# Self-Driving Car Simulation - T4 Implementation

This repository contains the implementation of the road detector (T4) for the self-driving car simulation.

## Implementation Details

### Road Detector (ai/detector.py)
- 3-layer CNN with less than 100k parameters (38,826 parameters)
- Takes 64x64 grayscale patches as input
- Outputs [e_y, e_psi] - lateral error and heading error
- Supports --smoke and --train command line flags
- Saves model to `models/detector.pt`
- Logs metrics to `logs/detector_metrics.csv`

### Sensor Simulation (sim/sensors.py)
- Implements `ego_patch()` function that generates 64x64 road patches
- Patches show road 0-32m ahead and ±16m sideways
- Uses car's current state and track boundaries

### Track Enhancements (sim/track.py)
- Added `is_road()` method to check if car is on the road
- Added `mask()` method to generate road patches
- Added `frenet()` method to convert car state to Frenet coordinates

## Usage

### Smoke Test
```bash
python -m ai.detector --smoke
```

### Training
```bash
python -m ai.detector --train
```

## Model Architecture
The CNN consists of:
1. Conv1: 32 filters, 3x3 kernel, stride 1, padding 1
2. Conv2: 64 filters, 3x3 kernel, stride 1, padding 1  
3. Conv3: 128 filters, 3x3 kernel, stride 1, padding 1
4. Fully connected layers for final output

## Files Created
- `models/detector.pt` - Trained model weights
- `logs/detector_metrics.csv` - Training metrics