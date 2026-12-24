"""What the plan-following drivers share (not a driver itself): the race line as torch tensors and a simple model of the car.

The model is a dynamic bicycle that drives along the race line. Its state has 7 numbers per car, last dimension:
    0 place on the line [m]   1 distance to the left of the line [m]   2 heading against the line [rad]
    3 forward speed   4 sideways speed of the centre of mass [m/s]     5 yaw rate [rad/s]   6 wheel angle [rad]
Tyre curves, steering delay and steering lag come from params.json of the car.
"""
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from racing import core, plan

G = 9.81
COLUMNS = ("x", "y", "yaw", "kappa", "v", "a", "push", "load", "offset")


def wrap(angle):
    return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


class RaceLine:
    """Table with one row every few centimetres. Column meaning: racing/plan.py."""
    def __init__(self, track, device, **settings):
        p = plan.load(track, **settings)
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        self.length, self.ds, self.lap_time = p["length"], p["ds"], p["lap_time"]
        self.table, self.center_s = t(np.stack([p[c] for c in COLUMNS], 1)), t(p["center_s"])
        self.n = len(self.table)
        self.near = torch.arange(-12, 13, device=device)                             # search window, +-0.6 m

    def at(self, place):
        """Values of the line at these places [m], as a dictionary. Any shape."""
        u = torch.remainder(place, self.length) / self.ds
        i = u.long() % self.n
        a, b, f = self.table[i], self.table[(i + 1) % self.n], (u - u.floor())[..., None]
        out = dict(zip(COLUMNS, (a + (b - a) * f).unbind(-1)))
        out["yaw"] = a[..., 2] + wrap(b[..., 2] - a[..., 2]) * f[..., 0]
        return out

    def locate(self, obs):
        """Place on the line and distance to its left, from the true pose. Searching near obs["s"] never jumps to the other road at a bridge."""
        xy = obs["pose"][:, :2]
        i = (torch.searchsorted(self.center_s, obs["s"].contiguous())[:, None] + self.near) % self.n
        i = i.gather(1, (self.table[i][..., :2] - xy[:, None]).square().sum(-1).argmin(1, keepdim=True))[:, 0]
        x, y, yaw = self.table[i, :3].unbind(1)
        dx, dy = xy[:, 0] - x, xy[:, 1] - y
        return i * self.ds + dx * yaw.cos() + dy * yaw.sin(), dy * yaw.cos() - dx * yaw.sin()


class Bicycle:
    def __init__(self, sim, line, substeps=2):
        q = json.loads((Path(sim.assets) / "params.json").read_text())
        self.line, self.dt, self.substeps = line, sim.dt, substeps
        self.front, self.rear = sim.wheelbase - q["com"][0], q["com"][0]             # centre of mass to the axles [m]
        self.tire_f, self.tire_r = q["tire"]
        inertia = ElementTree.parse(Path(sim.assets) / "srx_rl.xml").find(".//inertial").get("fullinertia").split()
        self.spin = float(inertia[2]) / q["mass"]                                    # yaw inertia / mass [m2]
        self.max_steer = q["max_delta"]
        # The steering command acts after kd_steer physics steps (54 ms): whole control steps plus a rest. The rest is added to the lag.
        delay = q["kd_steer"] * q["dt"]
        self.delay = int(round(delay / sim.dt))
        lag = -q["dt"] / math.log(1 - q["steer_lag"]) + max(delay - self.delay * sim.dt, 0)
        h = sim.dt / substeps
        # how fast the tyres stop sideways motion and rotation at 1 m/s, used to keep long time steps stable
        stiff_f, stiff_r = (b * c * d * G for b, c, d, _ in (self.tire_f, self.tire_r))
        share = self.rear / (self.front + self.rear)                                 # weight on the front axle
        self.stop_side = stiff_f * share + stiff_r * (1 - share)
        self.stop_turn = (stiff_f * share * self.front ** 2 + stiff_r * (1 - share) * self.rear ** 2) / self.spin
        self.follow = 1 - math.exp(-h / lag)                                         # share of the wheel angle error that is closed per substep
        self.gain, self.accel, self.brake = 9.0, 7.0, 8.0                            # speed controller [1/s], limits [m/s2]

    def speed_for(self, speed, accel):
        """Speed command that makes the motor controller give this acceleration [m/s2] during the next control step."""
        return speed + accel * (1 / self.gain + 0.5 * self.dt)

    def grip(self, tire, side, forward):
        """Sideways force / load for slip 'side', less when the tyre also has to pull or brake ('forward' in g)."""
        b, c, d, e = tire
        s = b * side
        return d * torch.sin(c * torch.atan(s - e * (s - torch.atan(s)))) * torch.sqrt((1 - (forward / d) ** 2).clamp(min=0.05))

    def step(self, state, steer, speed):
        """One control step. steer, speed: the commands that act during this step."""
        h = self.dt / self.substeps
        place, left, heading, vx, vy, rate, wheel = state.unbind(-1)
        road = self.line.at(place + 0.5 * self.dt * vx)                              # the road hardly changes within one step
        for _ in range(self.substeps):
            wheel = wheel + self.follow * (steer - wheel)
            pull = ((speed - vx) * self.gain).clamp(-self.brake, self.accel)
            roll = torch.sqrt(vx * vx + 1.0)                                         # same low-speed rule as the simulator tyre
            c, s = wheel.cos(), wheel.sin()
            slip_f = (vx * s - (vy + self.front * rate) * c) / roll
            slip_r = -(vy - self.rear * rate) / roll
            f = self.grip(self.tire_f, slip_f, pull / G) * G * road["load"] * self.rear / (self.front + self.rear) * c
            r = self.grip(self.tire_r, slip_r, pull / G) * G * road["load"] * self.front / (self.front + self.rear)
            side, turn = f + r - road["push"] - vx * rate, (f * self.front - r * self.rear) / self.spin
            vy = vy + h * side / (1 + 0.5 * h * self.stop_side / roll)               # half implicit: second order and stable
            rate = rate + h * turn / (1 + 0.5 * h * self.stop_turn / roll)
            vx = (vx + h * pull).clamp(min=0)
            axle = vy - self.rear * rate                                             # sideways speed of the rear axle, the point that is tracked
            c, s = heading.cos(), heading.sin()
            along = (vx * c - axle * s) / (1 - road["kappa"] * left).clamp(min=0.3)
            place, left = place + h * along, left + h * (vx * s + axle * c)
            heading = heading + h * (rate - road["kappa"] * along)
        return torch.stack([place, left, heading, vx, vy, rate, wheel], -1)


class Follower(core.Driver):
    """Base of the drivers that follow the race line: remembers the commands that are still on their way to the wheels."""
    truth = True
    plan = {}                                                                        # settings for racing.plan.load

    def start(self, sim):
        super().start(sim)
        self.line = RaceLine(sim.track, sim.device, **self.plan)
        self.car = Bicycle(sim, self.line)
        self.past = torch.zeros(sim.n, self.car.delay, device=sim.device)            # steering commands not yet active, oldest first
        self.wheel = torch.zeros(sim.n, device=sim.device)

    def restart(self, cars):
        self.past[cars], self.wheel[cars] = 0, 0

    def now(self, obs):
        """State (N, 7) of the bicycle model at this moment."""
        place, left = self.line.locate(obs)
        vx, vy, rate = obs["velocity"].unbind(1)
        heading = wrap(obs["pose"][:, 3] - self.line.at(place)["yaw"])
        return torch.stack([place, left, heading, vx, vy + self.car.rear * rate, rate, self.wheel], 1)

    def after_delay(self, state, speed):
        """State at the time when a steering command given now begins to act."""
        for k in range(self.car.delay):
            state = self.car.step(state, self.past[:, k], speed)
        return state

    def careful(self, state, speed):
        """Slow down while the car is far from the line or points away from it, for example after a start on the centre line."""
        off = state[:, 1].abs() + 0.3 * state[:, 2].abs()                            # full speed up to 0.1 m, 2 m/s from 0.3 m on
        return torch.minimum(speed, 2 + 30 * (0.3 - off).clamp(min=0))

    def gentle(self, state, speed, strongest=5.5, grip=8.0):
        """Limit the motor to what the tyres have left beside the sideways force of the corner (friction ellipse). Brakes are not limited."""
        place, v, rate = state[:, 0], state[:, 3], state[:, 5]
        road = self.line.at(place)
        used = (v * rate + road["push"]) / (grip * road["load"].clamp(min=0.3))
        accel = strongest * torch.sqrt((1 - used ** 2).clamp(min=0.05))
        return torch.minimum(speed, self.car.speed_for(v, accel))

    def send(self, steer, speed):
        """Clamp, remember and return the command."""
        steer = steer.clamp(-self.car.max_steer, self.car.max_steer)
        if self.car.delay:
            active, self.past = self.past[:, 0], torch.cat([self.past[:, 1:], steer[:, None]], 1)
        else:
            active = steer
        self.wheel = self.wheel + (1 - (1 - self.car.follow) ** self.car.substeps) * (active - self.wheel)
        return torch.stack([steer, speed], 1)
