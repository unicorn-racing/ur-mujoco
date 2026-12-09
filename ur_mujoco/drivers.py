"""Simple drivers for demos and examples (not tuned for speed)."""
from __future__ import annotations

import math

import numpy as np


def pure_pursuit(path: np.ndarray, x: float, y: float, yaw: float, lookahead: float, wheelbase: float = 0.33) -> float:
    """Steering angle toward the point ``lookahead`` metres along a closed path from the point closest to the car."""
    i = int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y)))
    seg = np.hypot(*np.diff(np.vstack([path, path[:1]]), axis=0).T)
    j, run = i, 0.0
    while run < lookahead:
        run += seg[j]
        j = (j + 1) % len(path)
    dx, dy = path[j, 0] - x, path[j, 1] - y
    ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
    return math.atan2(2.0 * wheelbase * ly, dx * dx + dy * dy)


class CentrelineDriver:
    """Pure pursuit on the track's centre line at a fixed speed."""

    def __init__(self, path, speed: float):
        self.path, self.speed = np.asarray(path, float), float(speed)

    def __call__(self, x, y, yaw) -> list[float]:
        return [pure_pursuit(self.path, x, y, yaw, max(0.8, 0.35 * self.speed)), self.speed]
