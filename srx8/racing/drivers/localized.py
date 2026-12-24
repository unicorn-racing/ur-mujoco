"""Follow the centre line or a race line with sensors only: a localizer gives the pose, pure pursuit steers.

    python -m racing.compare ASSETS "localized?by=track3d"                           hills and bridge, 3D LiDAR
    python -m racing.compare ASSETS --track FLAT "localized?by=pf2d"                 2D LiDAR and the walls of the track folder
    python -m racing.compare ASSETS --track FLAT "localized?by=pf2d,map=map.yaml"    2D LiDAR and a map made by locate/slam.py
    python -m racing.compare ASSETS --track FLAT "localized?by=pf2d,start=global"    start pose unknown

by       odometry, pf2d, or track3d. Other arguments go to that localizer (map, start, walls, particles, ...).
line     race line file (CSV with x,y or x,y,speed in m and m/s, closed), default the centre line of the track folder,
         or of the map when a map is given (its coordinates can be shifted a little against the track folder)
speed    m/s, used when the line has no speeds
wait     seconds to stand still after a start

What it knows: the track (road shape or map, and the line to follow) beforehand, and the sensors while driving.
Not the true pose, with one exception: when a car is put on the road (at the start and after leaving the road) the localizer
gets the true pose with an error of 0.3 m and 10 deg in a random direction, like the initial pose a person gives a real car.
The car then stands for half a second, so that the localizer can remove this error before the first bend.
With start=global it does not get even that. It then drives slowly without a map, on 2D LiDAR and
between walls (also for track3d), until it is sure of its place.
"""
import math

import numpy as np
import torch

from racing import core, tracks
from racing.locate import arcs
from racing.locate.odometry import Odometry, wrap
from racing.locate.particle_filter import ParticleFilter
from racing.locate.track3d import Track3D

LOCALIZERS = dict(odometry=Odometry, pf2d=ParticleFilter, track3d=Track3D)


def rough(pose, metres=0.3, degrees=10):
    """x y yaw with an error of exactly this size in a random direction."""
    angle = torch.rand(len(pose), device=pose.device) * 2 * torch.pi
    sign = torch.randint(0, 2, (len(pose),), device=pose.device) * 2 - 1
    return pose + torch.stack([metres * torch.cos(angle), metres * torch.sin(angle), sign * math.radians(degrees)], 1)


def centre_of_map(path, example):
    """Centre line (n, 2) found in a ROS map, in the driving direction of the closed line `example`."""
    c = tracks.centerline(tracks.read_map(path)[0])
    line = np.stack([c["x"], c["y"]], 1)
    area = lambda p: (p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)).sum()      # > 0: counterclockwise
    return line if area(line) * area(example) > 0 else line[::-1].copy()


class Driver(core.Driver):
    def __init__(self, by="pf2d", line=None, speed=2.0, wait=0.5, look=0.35, look_per_speed=0.15, **localizer):
        if by == "track3d" and localizer.get("start") == "global":
            localizer["walls"] = True                                                       # the 2D LiDAR needs walls until the place is known
        self.localizer = LOCALIZERS[by](**localizer)
        self.line_file, self.speed, self.look, self.gain = line, speed, look, look_per_speed
        self.wait = wait
        self.map_file, self.anywhere = localizer.get("map"), localizer.get("start") == "global"
        self.sensors = tuple(dict.fromkeys(self.localizer.sensors + (("lidar2d",) if self.anywhere else ())))
        self.scene = "track_wall" if self.anywhere else getattr(self.localizer, "scene", "track")

    def start(self, sim):
        super().start(sim)
        self.localizer.start(sim)
        if self.line_file:
            line = np.genfromtxt(self.line_file, delimiter=",", comments="#")
            line = line[np.isfinite(line[:, :2]).all(1)]                                   # drops a line with column names
        elif self.map_file:
            line = centre_of_map(self.map_file, sim.line.p[:, :2])
        else:
            line = sim.line.p[:, :2]
        self.path = torch.tensor(line[:, :2], dtype=torch.float32, device=sim.device)
        speeds = line[:, 2] if line.shape[1] > 2 else np.full(len(line), self.speed)
        self.speeds = torch.tensor(speeds, dtype=torch.float32, device=sim.device)
        step = torch.roll(self.path, -1, 0) - self.path
        self.spacing = step.norm(dim=1).mean()
        self.direction = torch.atan2(step[:, 1], step[:, 0])
        self.index = torch.zeros(sim.n, dtype=torch.long, device=sim.device)               # nearest point of the line
        self.standing = torch.zeros(sim.n, device=sim.device)                               # steps to wait before driving off
        self.jump = torch.ones(sim.n, dtype=torch.bool, device=sim.device)                 # look for it on the whole line

    def restart(self, cars):
        given = torch.nan_to_num(self.sim.placed[:, [0, 1, 3]])                            # only the cars that were just put down
        self.localizer.restart(cars, torch.zeros_like(given) if self.anywhere else rough(given))
        self.jump |= cars
        self.standing[cars] = self.wait / self.sim.dt

    def nearest(self, pose):
        """Next to the last point, so that a road crossing above or below is not taken. On the whole line after a jump."""
        gap = (pose[:, None, :2] - self.path).norm(dim=2) + 0.5 * wrap(pose[:, 2:] - self.direction).abs()
        ahead = (torch.arange(len(self.path), device=pose.device) - self.index[:, None]) % len(self.path)
        window = int(2.0 / self.spacing)
        close = (ahead < window) | (ahead > len(self.path) - window) | self.jump[:, None]
        return torch.where(close, gap, 1e6).argmin(1)

    def act(self, obs):
        pose = self.localizer.update(obs)
        self.index = self.nearest(pose)
        sure = self.localizer.sure
        self.jump = ~sure                                                                    # the estimate may still jump
        speed = self.speeds[self.index]
        look = self.look + self.gain * speed                                                 # from the speed of the line: a slow start must not look too close
        target = self.path[(self.index + (look / self.spacing).long()) % len(self.path)] - pose[:, :2]
        angle = torch.atan2(target[:, 1], target[:, 0]) - pose[:, 2]
        steer = torch.atan(2 * self.sim.wheelbase * torch.sin(angle) / look)
        if self.anywhere and not sure.all():
            bend, _ = arcs.clearest_arc(*arcs.scan_points(obs["lidar2d"], self.sim.specs["lidar2d"]))
            steer = torch.where(sure, steer, torch.atan(self.sim.wheelbase * bend))
            speed = torch.where(sure, speed, 1.0)
        self.standing -= 1
        speed = torch.where(self.standing > 0, 0.0, speed)
        self.debug = {"pose": pose, "sure": sure}
        return torch.stack([steer, speed], 1)
