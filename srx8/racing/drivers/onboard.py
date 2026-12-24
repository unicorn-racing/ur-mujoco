"""Any controller that needs the pose, driven by a localizer instead of the truth: sensors -> pose -> controller, as on the real car.

    python -m racing.compare ASSETS "onboard"                                                 hills and bridge, 3D LiDAR + IMU + wheels
    python -m racing.compare ASSETS --track FLAT "onboard?driver=mpc,by=pf2d,safety=0.75"      2D LiDAR + IMU + wheels, walls

driver   name of a driver in racing/drivers that uses the truth (mpc, mppi, raceline, stanley, pure_pursuit ...). mpc is the best here:
         it knows the delay of the steering
by       odometry, pf2d, track3d (racing/locate). walls=1: the scene has walls (track3d)
Other arguments go to the controller (safety, speed, ...).

What it knows: the track beforehand and the sensors while driving. As in localized.py, the localizer gets the true pose with an
error of 0.3 m and 10 deg when a car is put on the road. The controller gets the estimate in place of the truth:
pose (x y yaw), velocity (from wheels and IMU), and s, lateral, heading computed from them on the centre line.
"""
import torch

from racing import core
from racing.drivers import localized
from racing.locate.odometry import wrap


class Driver(localized.Driver):
    def __init__(self, driver="mpc", by="track3d", wait=0.5, walls=0, **controller):
        super().__init__(by=by, wait=wait, **(dict(walls=bool(walls)) if by == "track3d" else {}))
        if driver in ("mpc", "mppi", "raceline", "stanley"):
            controller.setdefault("safety", 0.7 if driver in ("mpc", "mppi") else 0.45)       # the pose is a few cm wrong: keep more reserve than with the truth
        args = ",".join(f"{k}={v}" for k, v in controller.items())
        self.controller = core.load(f"{driver}?{args}" if args else driver)
        if self.controller.sensors:
            raise ValueError(f"{driver} drives on sensors already")

    def start(self, sim):
        super().start(sim)                                        # localizer, and the centre line as self.path
        self.controller.start(sim)
        self.progress = torch.zeros(sim.n, device=sim.device)

    def restart(self, cars):
        super().restart(cars)
        self.controller.restart(cars)

    def act(self, obs):
        pose = self.localizer.update(obs)
        odometry = getattr(self.localizer, "odometry", self.localizer)
        self.index = self.nearest(pose)
        self.jump = ~self.localizer.sure
        off = pose[:, :2] - self.path[self.index]
        along = self.direction[self.index]
        zero = torch.zeros_like(along)
        estimate = dict(pose=torch.stack([pose[:, 0], pose[:, 1], zero, pose[:, 2], zero, zero], 1),
                        velocity=torch.stack([odometry.velocity[:, 0], odometry.velocity[:, 1], odometry.rate[:, 2]], 1),
                        s=self.index * self.sim.line.ds, lateral=torch.cos(along) * off[:, 1] - torch.sin(along) * off[:, 0],
                        heading=wrap(pose[:, 2] - along), progress=self.progress, cmd=obs["cmd"], time=obs["time"])
        command = self.controller.act(estimate)
        self.standing -= 1
        speed = torch.where(self.standing > 0, 0.0, command[:, 1])    # stand until the start error of the pose is gone
        self.debug = {"pose": pose}
        return torch.stack([command[:, 0], speed], 1)
