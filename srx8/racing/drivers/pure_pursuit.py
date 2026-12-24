"""Pure Pursuit: steer on the arc through a point of the path ahead. Uses the true pose."""
import torch

from racing import core


class Driver(core.Driver):
    truth = True

    def __init__(self, speed=2.0, look=0.35, look_per_speed=0.15):
        self.speed, self.look, self.gain = speed, look, look_per_speed

    def start(self, sim):
        super().start(sim)
        self.path = torch.tensor(sim.line.p[:, :2], dtype=torch.float32, device=sim.device)

    def act(self, obs):
        x, y, yaw = obs["pose"][:, 0], obs["pose"][:, 1], obs["pose"][:, 3]
        v = obs["velocity"][:, 0]
        look = self.look + self.gain * v.clamp(min=0)                               # look further ahead when fast
        i = (obs["s"] + look) / self.sim.line.ds
        target = self.path[i.long() % len(self.path)]
        angle = torch.atan2(target[:, 1] - y, target[:, 0] - x) - yaw
        steer = torch.atan(2 * self.sim.wheelbase * torch.sin(angle) / look)
        return torch.stack([steer, torch.full_like(steer, self.speed)], 1)
