"""Self-play: a policy trained in races against older versions of itself (racing/train_selfplay.py).

    python -m racing.compare ASSETS --race "bot?speed=2.5" "selfplay?policy=/path/selfplay_state.pt"

The policy file knows which input it was trained with:
    state    a few numbers from the simulator (true pose, true rival): place on the road, shape of the road ahead, nearest rival. truth.
    lidar    2D LiDAR + wheel speeds + IMU + last command. Sensors only, no map, needs the track with walls.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

from racing import core
from racing.rivals.road import Road

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import common  # noqa: E402  (PPO example: the network with encoder + five extra numbers)
import train_lidar2d  # noqa: E402

AHEAD = (0.4, 0.8, 1.2, 1.7, 2.3, 3.0, 4.0, 5.0)                                      # m, where the state input looks at the road
SENSORS = {"state": (), "lidar": ("lidar2d", "wheels", "imu")}
SCENE = {"state": "track", "lidar": "track_wall"}


class StatePolicy(common.Policy):
    """Same body as in the examples, but the input is a short list of numbers instead of a picture."""

    def __init__(self, shape):
        super().__init__(lambda shape: nn.Sequential(nn.Linear(shape[0], 128), nn.ELU()), shape)

    def forward(self, x, proprio):
        h = self.body(torch.cat([self.encoder(x), proprio], 1))
        return self.mean(h), self.value(h)[:, 0]


def network(kind, shape):
    return StatePolicy(shape) if kind == "state" else common.Policy(train_lidar2d.encoder, shape)


def inputs(kind, obs, road, max_delta):
    """The two network inputs from the observation of a driver (see core.Driver)."""
    command = torch.stack([obs["cmd"][:, 0] / max_delta, obs["cmd"][:, 1] / 5], 1)
    if kind == "lidar":
        own = torch.stack([obs["wheels"].mean(1) / 5, obs["imu"][:, 1] / 10, obs["imu"][:, 5] / 3], 1)
        return train_lidar2d.observe(obs), torch.cat([own, command], 1).clamp(-3, 3)

    v = obs["velocity"]
    own = torch.stack([v[:, 0] / 5, v[:, 1], v[:, 2] / 3], 1)
    pose, s, lateral = obs["pose"], obs["s"], obs["lateral"]
    away = torch.tensor(AHEAD, device=s.device)
    points = road.to_xy(s[:, None] + away, torch.zeros(len(s), len(AHEAD), device=s.device)) - pose[:, None, :2]
    c, d = torch.cos(pose[:, 3:4]), torch.sin(pose[:, 3:4])
    view = torch.cat([(points[..., 0] * c + points[..., 1] * d) / away - 1, (points[..., 1] * c - points[..., 0] * d) / away], 1)      # centre line in the car frame
    rivals = obs["rivals"]
    gap = rivals[:, :, 5] - obs["progress"][:, None]
    gap = road.ahead(torch.zeros_like(gap), gap)
    nearest = gap.abs().argmin(1)
    me = torch.arange(len(s), device=s.device)
    r, gap = rivals[me, nearest], gap[me, nearest]
    angle = (r[:, 3] - pose[:, 3] + torch.pi) % (2 * torch.pi) - torch.pi
    rival = torch.stack([gap / 2, 2 * (r[:, 6] - lateral), (r[:, 4] - v[:, 0]) / 2, angle, 2 * r[:, 6]], 1) * (gap.abs() < 5)[:, None]
    x = torch.cat([2 * lateral[:, None] / road.width, obs["heading"][:, None], view, rival, (gap.abs() < 5).float()[:, None]], 1)
    return x.clamp(-3, 3), torch.cat([own, command], 1).clamp(-3, 3)


def scale(action, max_delta, top_speed):
    """Network output -> steering angle [rad] and speed 1 .. top_speed [m/s]. The same as env.scale."""
    a = action.clamp(-1, 1)
    return torch.stack([a[:, 0] * max_delta, 1 + (a[:, 1] + 1) / 2 * (top_speed - 1)], 1)


class Driver(core.Driver):
    def __init__(self, policy="runs/selfplay_state.pt"):
        self.file = torch.load(policy, weights_only=True, map_location="cpu")
        self.kind = self.file["input"]
        self.truth, self.sensors, self.scene = self.kind == "state", SENSORS[self.kind], SCENE[self.kind]

    def start(self, sim):
        super().start(sim)
        self.road = Road(sim.line, sim.device) if self.truth else None                # the LiDAR policy knows no map
        self.policy = network(self.kind, self.file["shape"]).to(sim.device)
        self.policy.load_state_dict(self.file["policy"])
        self.standing = torch.ones(sim.n, dtype=torch.bool, device=sim.device)

    def restart(self, cars):
        self.standing = self.standing | cars

    @torch.no_grad()
    def act(self, obs):
        obs = dict(obs, cmd=obs["cmd"] * ~self.standing[:, None])                     # as in training: a new start has no last command
        self.standing = torch.zeros_like(self.standing)
        x, p = inputs(self.kind, obs, self.road, self.sim.max_delta)
        return scale(self.policy(x, p)[0], self.sim.max_delta, self.file["top_speed"])
