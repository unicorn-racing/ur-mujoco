"""What the 2D LiDAR drivers share (not a driver itself). Scan: 361 beams over 270 degrees, from right (-135) to left (+135), 15 cm above the road.

The walls are 25 cm high, so the scan is only right while the road ahead lies in the plane of the car:
- before a climb the beams hit the road itself. It looks like a wall across the road, although the road goes on.
- after a crest the beams pass over the walls. It looks like free space where there is a wall.
Both errors grow with distance, so these drivers do not trust anything beyond 'reach' metres and never stop for something far away.
"""
import numpy as np
from scipy.ndimage import median_filter

ANGLES = np.radians(np.linspace(-135, 135, 361))            # rad, left positive


def clean(scan, reach):
    """Remove single bad beams (a lost beam reads 30 m) with a median over 5 beams, and cut everything off at 'reach' [m]."""
    return np.minimum(median_filter(scan, 5, mode="nearest"), reach)


def beam(scan, degrees, width=2.0):
    """Mean distance of the beams around this angle [deg]."""
    return scan[np.abs(ANGLES - np.radians(degrees)) <= np.radians(width)].mean()


def free_ahead(scan, steer, half_width=0.17):
    """Distance [m] that a strip as wide as the car can move in the direction where the wheels point."""
    a = ANGLES - steer
    x, y = scan * np.cos(a), scan * np.sin(a)
    hit = (x > 0) & (np.abs(y) < half_width)
    return x[hit].min() if hit.any() else scan.max()


def safe_speed(free, slowest, fastest, brake=3.0, stop=0.5):
    """Speed from which the car can still slow down to 'slowest' within the free distance."""
    return float(np.clip(np.sqrt(slowest ** 2 + 2 * brake * max(free - stop, 0)), slowest, fastest))
