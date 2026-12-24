"""Follow: drive the race line and keep a time gap behind the car in front.

    python -m racing.compare ASSETS --race "bot?speed=1.8" "follow?time_gap=0.5"

The car in front is found in one of two ways (rivals=...):
    truth    its true position and speed from the simulator
    lidar    the 2D LiDAR (racing/rivals/detect.py). Our own pose is still the true one, so the tables mark the driver as "truth".
"""
import torch

from racing import core
from racing.rivals.road import CAR_LENGTH, CAR_WIDTH, Road, steer_along


def nearest_ahead(road, obs, rivals, width):
    """Distance along the road [m] and speed [m/s] of the closest car in front whose lateral distance is below width. inf when there is none.
    rivals (N, R, 7): x y z yaw speed progress lateral, NaN rows are ignored."""
    gap = rivals[:, :, 5] - obs["progress"][:, None]
    gap = road.ahead(torch.zeros_like(gap), gap)
    beside = (rivals[:, :, 6] - obs["lateral"][:, None]).abs() < width
    gap = torch.where((gap > 0) & beside, gap, torch.full_like(gap, float("inf")))    # comparisons with NaN are False
    best, i = gap.min(1)
    return best, torch.where(best.isfinite(), rivals[:, :, 4].gather(1, i[:, None])[:, 0], torch.zeros_like(best))


def gap_speed(road, obs, rivals, time_gap=0.4, stand=0.25, gain=2.0, width=CAR_WIDTH + 0.05):
    """Highest speed that keeps the wanted free road to the car in front: stand [m] + time_gap [s] * own speed. inf without a car in front."""
    distance, speed = nearest_ahead(road, obs, rivals, width)
    own = obs["velocity"][:, 0].clamp(min=0)
    free = distance - CAR_LENGTH                                                      # bumper to bumper
    return (speed + gain * (free - stand - time_gap * own)).clamp(min=0)


class Driver(core.Driver):
    truth = True

    def __init__(self, speed=5.0, grip=4.5, time_gap=0.4, rivals="truth"):
        self.speed, self.grip, self.time_gap, self.source = speed, grip, time_gap, rivals
        if rivals == "lidar":
            self.sensors, self.scene = ("lidar2d",), "track_wall"

    def start(self, sim):
        super().start(sim)
        self.road = Road(sim.line, sim.device)
        self.path = self.road.race_line(0.2)
        self.limit = self.road.speed_limit(self.path, self.speed, self.grip)
        if self.source == "lidar":
            from racing.rivals.detect import RivalSensor
            self.eyes = RivalSensor(sim)

    def restart(self, cars):
        if self.source == "lidar":
            self.eyes.restart(cars)

    def seen(self, obs):
        """The other cars (N, R, 7), from the simulator or from the LiDAR."""
        if self.source == "lidar":
            return self.eyes.rivals(obs)
        return obs.get("rivals", torch.full((self.sim.n, 1, 7), float("nan"), device=self.sim.device))

    def free_drive(self, obs):
        """Steering and speed on the empty race line."""
        v = obs["velocity"][:, 0].clamp(min=0)
        steer = steer_along(self.road, obs, lambda s: self.path[self.road.index(s)])
        return steer, self.limit[self.road.index(obs["s"] + 0.15 * v)]

    def act(self, obs):
        steer, speed = self.free_drive(obs)
        # width 2 m: also a car on the other side of the road counts, we only want to follow
        speed = torch.minimum(speed, gap_speed(self.road, obs, self.seen(obs), self.time_gap, width=2.0))
        return torch.stack([steer, speed], 1)
