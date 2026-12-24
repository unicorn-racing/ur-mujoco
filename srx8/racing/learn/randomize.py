"""Domain randomization: make the simulated car and its sensors differ from car to car and from episode to episode,
so that a policy cannot rely on one exact car.

    env = Randomized(Env(ASSETS, 1024, sensors=("depth",), noise=noise_dict(2.0)))
    obs = env.reset(); obs, reward, done = env.step(env.scale(action))       # same interface as Env

Drawn per car, again at every new episode:
    tyre grip                env.set_friction, 1 = dry road of the car file
    command delay            0..2 extra control steps (50 ms each) between the command and the car
    steering offset, scale   the car steers  scale * command + offset
    speed scale              the car drives  scale * commanded speed
    sensor latency           the picture is 0 or 1 control steps old
    state error              noise on vx, vy, yaw rate (the policy gets these as numbers); vy missing on some cars
Stronger sensor noise is a setting of Env itself: pass noise=noise_dict(factor).

The command in obs["state"][:, 5:7] stays the one the policy sent: a real car does not know its own steering error.
Reward and done come from the simulator, unchanged.
"""
from dataclasses import dataclass

import torch

from racing.learn import common  # noqa: F401  (puts srx8/ on the path)
from env import NOISE

PICTURES = ("lidar2d", "lidar3d", "rgb", "depth")


@dataclass
class Ranges:
    friction: tuple = (0.65, 1.05)     # grip factor, uniform. None: leave the grip alone
    delay: int = 2                     # largest extra command delay, control steps
    steer_offset: float = 0.02         # rad, +-
    steer_scale: float = 0.10          # fraction, +-
    speed_scale: float = 0.10          # fraction, +-
    latency: int = 1                   # largest age of the sensor picture, control steps (0 or 1)
    vx_scale: float = 0.05             # fraction, standard deviation, per episode
    vy_noise: float = 0.10             # m/s, standard deviation, every step
    yaw_noise: float = 0.05            # rad/s, standard deviation, every step
    vy_missing: float = 0.5            # share of episodes with vy = 0 (a car that cannot measure side slip)


def noise_dict(factor=2.0):
    """Env(noise=...) with the standard sensor noise times factor."""
    return {group: {k: v * factor for k, v in values.items()} for group, values in NOISE.items()}


class Randomized:
    def __init__(self, env, ranges=None, seed=0):
        self.env, self.r = env, ranges or Ranges()
        assert self.r.latency in (0, 1), "latency is 0 or 1 control steps"
        dev = self.device = env.torch_dev
        n = env.n
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.mu = torch.ones(n, device=dev)
        self.delay = torch.zeros(n, dtype=torch.long, device=dev)
        self.age = torch.zeros(n, dtype=torch.long, device=dev)
        self.steer_offset, self.steer_scale, self.speed_scale, self.vx_scale, self.vy_keep = (torch.zeros(n, device=dev) for _ in range(5))
        self.queue = torch.zeros(self.r.delay + 1, n, 2, device=dev)      # queue[d] = command of d steps ago
        self.old = {}                                                     # sensor pictures of the step before

    def __getattr__(self, name):                                          # torch_dev, n, dt, line, out, max_delta, ...
        return getattr(self.env, name)

    @property
    def vmax(self):
        return self.env.vmax

    @vmax.setter
    def vmax(self, v):
        self.env.vmax = v

    def scale(self, action):
        return self.env.scale(action)

    def _uniform(self, low, high):
        return low + (high - low) * torch.rand(self.env.n, device=self.device, generator=self.gen)

    def _normal(self):
        return torch.randn(self.env.n, device=self.device, generator=self.gen)

    def _draw(self, cars):
        """New random values for the cars in the bool mask."""
        r = self.r

        def put(old, new):
            old[cars] = new[cars]

        if r.friction:
            put(self.mu, self._uniform(*r.friction))
            self.env.set_friction(self.mu)
        put(self.delay, (self._uniform(0, r.delay + 1)).long().clamp(max=r.delay))
        put(self.age, (self._uniform(0, r.latency + 1)).long().clamp(max=r.latency))
        put(self.steer_offset, self._uniform(-r.steer_offset, r.steer_offset))
        put(self.steer_scale, self._uniform(1 - r.steer_scale, 1 + r.steer_scale))
        put(self.speed_scale, self._uniform(1 - r.speed_scale, 1 + r.speed_scale))
        put(self.vx_scale, 1 + r.vx_scale * self._normal())
        put(self.vy_keep, (self._uniform(0, 1) >= r.vy_missing).float())

    def _state(self, state, command):
        """What the policy is told: estimated velocities, and the command it sent itself."""
        s = state.clone()
        s[:, 0] = s[:, 0] * self.vx_scale
        s[:, 1] = (s[:, 1] + self.r.vy_noise * self._normal()) * self.vy_keep
        s[:, 2] = s[:, 2] + self.r.yaw_noise * self._normal()
        s[:, 5:7] = command
        return s

    def reset(self, idx=None):
        self._draw(torch.ones(self.env.n, dtype=torch.bool, device=self.device))
        obs = self.env.reset(idx)
        self.queue.zero_()
        self.old = {k: obs[k].clone() for k in PICTURES if k in obs}
        return dict(obs, state=self._state(obs["state"], self.queue[0]))

    def step(self, action):
        command = action.to(self.device).float()
        self.queue = torch.roll(self.queue, 1, 0)
        self.queue[0] = command
        late = self.queue[self.delay, torch.arange(self.env.n, device=self.device)]
        applied = torch.stack([late[:, 0] * self.steer_scale + self.steer_offset, late[:, 1] * self.speed_scale], 1)
        obs, reward, done = self.env.step(applied)

        new = done > 0
        if new.any():                                     # a new episode starts with an empty command queue
            self.queue[:, new] = 0
            self._draw(new)
            command = torch.where(new[:, None], torch.zeros_like(command), command)

        out = dict(obs, state=self._state(obs["state"], command))
        for k in self.old:
            now = obs[k].clone()
            stale = (self.age == 1) & ~new
            out[k] = torch.where(stale.view(-1, *[1] * (now.dim() - 1)), self.old[k], now)
            self.old[k] = now
        return out, reward, done
