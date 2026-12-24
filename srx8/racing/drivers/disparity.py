"""Disparity extender (UNC at the F1TENTH race 2019): steer to the farthest point that the whole car can reach. Only the 2D LiDAR, no map.

A disparity is a jump of the distance between two neighbouring beams: an edge, behind which the road goes on. The car is wider than a beam,
so the near side of every edge is extended by half a car width. After that the farthest beam is a direction in which the car fits.
"""
import numpy as np

from racing import core
from racing.drivers.scan import ANGLES, clean, free_ahead, safe_speed


class Driver(core.OneCar):
    sensors = ("lidar2d",)
    scene = "track_wall"

    def __init__(self, reach=4.0, jump=0.25, half_width=0.32, gain=0.8, slowest=1.2, fastest=4.0, brake=3.0):
        """reach, jump, half_width [m], gain: steering angle per angle to the target, slowest, fastest [m/s], brake [m/s2]"""
        self.reach, self.jump, self.half_width, self.gain = reach, jump, half_width, gain
        self.slowest, self.fastest, self.brake = slowest, fastest, brake

    def drive(self, obs):
        scan = clean(obs["lidar2d"], self.reach)
        room = scan.copy()
        for i in np.flatnonzero(np.abs(np.diff(scan)) > self.jump):
            near, step = (i, 1) if scan[i] < scan[i + 1] else (i + 1, -1)            # extend from the near beam towards the far side
            beams = int(np.arctan2(self.half_width, scan[near]) / (ANGLES[1] - ANGLES[0]))
            cover = slice(near, near + beams + 1) if step > 0 else slice(max(near - beams, 0), near + 1)
            room[cover] = np.minimum(room[cover], scan[near])
        front = np.abs(ANGLES) < np.radians(80)
        far = front & (room > 0.97 * room[front].max())                              # all beams that are about as far as the farthest
        target = ANGLES[far][np.argmin(np.abs(ANGLES[far] - np.median(ANGLES[far])))]
        steer = float(np.clip(self.gain * target, -0.289, 0.289))
        return steer, safe_speed(free_ahead(scan, steer), self.slowest, self.fastest, self.brake)
