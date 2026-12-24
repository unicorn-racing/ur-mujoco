"""Run a learned policy (.pt from PPO / imitation, or .onnx from racing.learn.export) like any other driver.

    python -m racing.compare ASSETS "policy?file=runs/x.onnx" "policy?file=runs/x.onnx,truth=1"

Inputs: the sensor the policy was trained with, the last command, and vx, vy, yaw rate, which a real car estimates:
    default      sensors only: vx = mean of the four wheel speeds, yaw rate = gyro z of the IMU, vy = 0
    truth=1      vx, vy, yaw rate from the simulator (marked **truth** in the tables; the input used in training)
The 2D LiDAR policies need a track with walls; the scene is taken from the file.
Camera policies are trained with the "warp" renderer: give racing.compare --renderer warp (its default is "egl").
"""
from types import SimpleNamespace

import torch

from racing import core
from racing.learn import common, sensor_parts


class Driver(core.Driver):
    def __init__(self, file, truth=0):
        self.file, self.truth = str(file), bool(truth)
        if self.file.endswith(".onnx"):
            from racing.learn.export import session
            self.session = session(self.file)
            meta = self.session.get_modelmeta().custom_metadata_map
            self.sensor, self.scene, self.checkpoint = meta["sensor"], meta["scene"], None
        else:
            self.checkpoint = torch.load(self.file, weights_only=True, map_location="cpu")
            cfg = self.checkpoint["config"]
            self.sensor, self.scene, self.session = cfg["sensor"], cfg["scene"], None
        self.sensors = (self.sensor,) if self.truth else (self.sensor, "wheels", "imu")

    def start(self, sim):
        super().start(sim)
        self.fresh = torch.ones(sim.n, dtype=torch.bool, device=sim.device)
        if self.session is None:
            self.observe, encoder = sensor_parts(self.sensor)
            self.policy = common.Policy(encoder, self.checkpoint["shape"]).to(sim.device).eval()
            self.policy.load_state_dict(self.checkpoint["policy"])
            self.car = SimpleNamespace(max_delta=sim.max_delta, vmax=self.checkpoint["config"]["top_speed"])

    def restart(self, cars):
        self.fresh |= cars

    def velocity(self, obs):
        """(N,3) vx, vy [m/s], yaw rate [rad/s]."""
        if self.truth:
            return obs["velocity"]
        vx = obs["wheels"].mean(1)
        return torch.stack([vx, torch.zeros_like(vx), obs["imu"][:, 5]], 1)

    @torch.no_grad()
    def act(self, obs):
        last = obs["cmd"].clone()
        last[self.fresh] = 0                              # a car that was just put back has not commanded anything yet
        self.fresh[:] = False
        state = torch.cat([self.velocity(obs), last], 1)
        picture = obs[self.sensor]
        if self.session is not None:
            out = self.session.run(None, {self.sensor: picture.cpu().numpy(), "state": state.cpu().float().numpy()})[0]
            return torch.from_numpy(out).to(self.sim.device)
        full = torch.cat([state[:, :3], torch.zeros_like(state[:, :2]), state[:, 3:]], 1)
        mean = self.policy(self.observe({self.sensor: picture}), common.proprio(dict(state=full), self.car))[0]
        from env import Env
        return Env.scale(self.car, mean)
