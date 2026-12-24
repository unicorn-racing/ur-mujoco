"""Opponent cars with a skill and a style, for races and overtaking tests. Uses the true pose.

    python -m racing.compare ASSETS --race "bot?style=block,speed=2" overtake

skill   speed [m/s] on the straights, grip [m/s2] sideways in the corners
style   steady       constant distance to the centre line (offset, metres to the left)
        race_line    the line with the least curvature
        weave        swings left and right (weave [m], every weave_period [m] of road)
        block        moves in front of the car behind it (block: 0 = never, 1 = fully)
        slow_corner  brakes far too much for corners
        mistakes     now and then runs wide or lifts off the throttle (mistakes: how many per second)
The styles are only presets of the arguments: every argument can also be given by hand.
polite = True: slow down behind a slower car instead of pushing it.
fair = True: do not move towards a car that is already alongside (with fair=false weave and block push it off the road).
"""
import math

import torch

from racing import core
from racing.rivals.road import CAR_WIDTH, Road, steer_along

STYLES = {
    "steady": {},
    "race_line": dict(race_line=True),
    "weave": dict(weave=0.15),
    "block": dict(block=1.0),
    "slow_corner": dict(corner=0.55),
    "mistakes": dict(mistakes=0.15),
}


class Driver(core.Driver):
    truth = True

    def __init__(self, speed=2.0, grip=4.5, style="steady", offset=0.0, seed=0, polite=True, fair=True, **more):
        self.speed, self.grip, self.style, self.offset, self.seed = speed, grip, style, offset, seed
        self.polite, self.fair = polite, fair
        self.race_line, self.weave, self.weave_period = False, 0.0, 6.0
        self.block, self.corner, self.mistakes = 0.0, 1.0, 0.0
        for name, value in {**STYLES[style], **more}.items():
            if not hasattr(self, name):
                raise TypeError(f"unknown argument {name}")
            setattr(self, name, value)

    def start(self, sim):
        super().start(sim)
        self.road = road = Road(sim.line, sim.device)
        self.room = road.width / 2 - CAR_WIDTH / 2 - 0.05                              # stay this close to the centre line [m]
        path = road.race_line(self.room) if self.race_line else torch.zeros(road.n, device=sim.device)
        path = path + self.offset
        if self.weave:
            swings = max(1, round(road.length / self.weave_period))
            path = path + self.weave * torch.sin(2 * math.pi * swings * torch.arange(road.n, device=sim.device) / road.n)
        self.path = path.clamp(-self.room, self.room)
        # the weaving itself does not slow the bot down, only the road does
        self.limit = road.speed_limit(torch.full_like(path, self.offset) if self.weave else self.path, self.speed, self.grip * self.corner)
        self.random = torch.Generator(sim.device)
        self.random.manual_seed(self.seed)
        zero = torch.zeros(sim.n, device=sim.device)
        self.shift, self.wide, self.lift, self.busy = zero.clone(), zero.clone(), zero.clone(), zero.clone()

    def restart(self, cars):
        for memory in (self.shift, self.wide, self.lift, self.busy):
            memory[cars] = 0

    def act(self, obs):
        road, dt, s, v = self.road, self.sim.dt, obs["s"], obs["velocity"][:, 0]
        lateral = self.path[road.index(s + 0.6)]
        speed = self.limit[road.index(s + 0.15 * v)]                                  # a little ahead: the motor needs time

        if self.block and "rivals" in obs:
            gap = obs["rivals"][:, :, 5] - obs["progress"][:, None]                   # < 0: behind me
            gap = road.ahead(torch.zeros_like(gap), gap)
            behind = torch.where((gap < -0.3) & (gap > -2.5), gap, -1e9)
            nearest = behind.argmax(1, keepdim=True)
            there = behind.gather(1, nearest)[:, 0] > -1e8
            want = self.block * (obs["rivals"][:, :, 6].gather(1, nearest)[:, 0] - lateral)
            step = 0.5 * dt                                                            # moves over with 0.5 m/s
            self.shift += torch.where(there, want - self.shift, -self.shift).clamp(-step, step)

        if self.mistakes:
            dice = torch.rand(self.sim.n, device=self.sim.device, generator=self.random)
            kind = torch.rand(self.sim.n, device=self.sim.device, generator=self.random)
            new = (dice < self.mistakes * dt) & (self.busy <= 0)
            outside = -torch.sign(road.curvature[road.index(s + 0.5)])
            self.busy = torch.where(new, torch.ones_like(self.busy), self.busy - dt)   # one mistake lasts 1 s
            self.wide = torch.where(new, 0.3 * outside * (kind < 0.5), self.wide) * (self.busy > 0)
            self.lift = torch.where(new, (kind >= 0.5).float(), self.lift) * (self.busy > 0)
            speed = speed * (1 - 0.5 * self.lift)

        if self.polite and "rivals" in obs:
            from racing.drivers.follow import gap_speed
            speed = torch.minimum(speed, gap_speed(road, obs, obs["rivals"]))
        extra = self.shift + self.wide
        low = torch.full_like(s, -self.room)
        high = -low
        if self.fair and "rivals" in obs:
            low, high = self.free_side(obs, low, high)
        steer = steer_along(road, obs, lambda s: torch.minimum(torch.maximum(self.path[road.index(s)] + extra, low), high))
        return torch.stack([steer, speed], 1)

    def free_side(self, obs, low, high):
        """Limits for the lateral offset that leave room for cars alongside. A bot that is already closer stays where it is."""
        me = obs["lateral"]
        for r in range(obs["rivals"].shape[1]):
            gap = obs["rivals"][:, r, 5] - obs["progress"]
            gap = self.road.ahead(torch.zeros_like(gap), gap)
            other, alongside = obs["rivals"][:, r, 6], gap.abs() < 0.7
            low = torch.where(alongside & (other < me), torch.maximum(low, torch.minimum(other + CAR_WIDTH + 0.08, me)), low)
            high = torch.where(alongside & (other >= me), torch.minimum(high, torch.maximum(other - CAR_WIDTH - 0.08, me)), high)
        return low, high
