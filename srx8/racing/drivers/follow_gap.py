"""Follow the gap (Sezer and Gokasan 2012): steer into the widest free space. Only the 2D LiDAR, no map.

1. cut the scan at 'reach' and remove bad beams,
2. put a bubble around the nearest point, so that the car body does not touch it,
3. take the widest group of beams that are free for at least 'free' metres,
4. steer to the middle of this group, weighted with the distance; drive as fast as the free distance allows.
"""
import numpy as np

from racing import core
from racing.drivers.scan import ANGLES, clean, free_ahead, safe_speed


class Driver(core.OneCar):
    sensors = ("lidar2d",)
    scene = "track_wall"

    def __init__(self, reach=4.0, free=1.1, bubble=0.25, gain=0.9, slowest=1.2, fastest=4.5, brake=3.5):
        """reach, free, bubble [m], gain: steering angle per angle to the gap, slowest, fastest [m/s], brake [m/s2]"""
        self.reach, self.free, self.bubble, self.gain = reach, free, bubble, gain
        self.slowest, self.fastest, self.brake = slowest, fastest, brake

    def drive(self, obs):
        scan = clean(obs["lidar2d"], self.reach)
        front = np.abs(ANGLES) < np.radians(90)
        near = np.argmin(np.where(front, scan, np.inf))
        inside = np.abs(ANGLES - ANGLES[near]) < np.arctan2(self.bubble, scan[near])
        open_beam = front & ~inside & (scan > min(self.free, 0.8 * scan[front].max()))
        # the longest run of open beams
        edges = np.flatnonzero(np.diff(np.r_[0, open_beam.astype(int), 0]))
        if len(edges) == 0:
            return 0.0, self.slowest
        first, last = edges[::2], edges[1::2]
        best = np.argmax(last - first)
        gap = slice(first[best], last[best])
        target = np.average(ANGLES[gap], weights=scan[gap] ** 2)
        steer = float(np.clip(self.gain * target, -0.289, 0.289))
        return steer, safe_speed(free_ahead(scan, steer), self.slowest, self.fastest, self.brake)
