"""
PID-like steering controller for auto-centre assist (T5).

Formula: steer = clip((-e_psi - atan(k*e_y/(v+1))) / 0.35, -1, 1)
with k = 1.0, using detector outputs only.
"""

import math
import numpy as np

K_GAIN = 1.0
NORMALISER = 0.35  # max_steer denominator


def compute_steering(e_y: float, e_psi: float, v: float, k: float = K_GAIN) -> float:
    """
    Compute steering command from detector outputs.

    Args:
        e_y: lateral error in metres (e_y > 0 means car left of centre).
        e_psi: heading error in radians (e_psi > 0 means car points left).
        v: vehicle speed in m/s.
        k: cross-track gain (default 1.0).

    Returns:
        Steering command in [-1, 1] (positive = turn left).
    """
    term = -e_psi - math.atan(k * e_y / (v + 1.0))
    steer = np.clip(term / NORMALISER, -1.0, 1.0)
    return float(steer)
