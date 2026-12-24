"""Wall following with a PID controller. Only the 2D LiDAR, no map.

Two beams on one side, one straight to the side and one 'angle' degrees further to the front, give the direction of the wall and the distance to it.
The distance is computed for a point 'ahead' metres in front of the car. This is done for both walls, and the controller keeps the car in the middle.
"""
import numpy as np

from racing import core
from racing.drivers.scan import beam, clean, free_ahead, safe_speed


class Driver(core.OneCar):
    sensors = ("lidar2d",)
    scene = "track_wall"

    def __init__(self, kp=0.8, ki=0.0, kd=0.1, angle=40, ahead=0.9, reach=3.5, slowest=1.2, fastest=4.0, brake=4.0):
        """kp [rad/m], ki [rad/m/s], kd [rad s/m]: gains. angle [deg] between the two beams, ahead, reach [m], slowest, fastest [m/s], brake [m/s2]"""
        self.kp, self.ki, self.kd, self.angle, self.ahead = kp, ki, kd, angle, ahead
        self.reach, self.slowest, self.fastest, self.brake = reach, slowest, fastest, brake

    def begin(self):
        self.sum, self.last = 0.0, None

    def distance(self, scan, side):
        """Distance to the wall on this side (+1 left, -1 right) at a point 'ahead' metres in front of the car."""
        b, a = beam(scan, side * 90), beam(scan, side * (90 - self.angle))
        t = np.radians(self.angle)
        tilt = np.arctan2(a * np.cos(t) - b, a * np.sin(t))                          # > 0: the car drives away from this wall
        return b * np.cos(tilt) + self.ahead * np.sin(tilt)

    def drive(self, obs):
        scan = clean(obs["lidar2d"], self.reach)
        error = 0.5 * (self.distance(scan, 1) - self.distance(scan, -1))             # > 0: more room on the left
        change = 0.0 if self.last is None else (error - self.last) / self.sim.dt
        self.sum = np.clip(self.sum + error * self.sim.dt, -0.3, 0.3)
        self.last = error
        steer = float(np.clip(self.kp * error + self.ki * self.sum + self.kd * change, -0.289, 0.289))
        return steer, safe_speed(free_ahead(scan, steer), self.slowest, self.fastest, self.brake)
