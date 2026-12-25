"""Shared part of the reinforcement-learning examples: a small PPO, an evaluation, and the command line.

Every example file defines two things and calls main():
    observe(obs)      sensor output -> uint8 tensor (N, C, ...) that is stored and fed to the network
    encoder(shape)    network from that tensor to a flat feature vector
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import Env, fast_physics  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Config:
    sensor: str                # lidar2d, lidar3d, rgb, depth
    scene: str = "track"       # "track", or "track_wall" with walls on both road edges
    cars: int = 1024
    renderer: str = "warp"     # camera: "warp", "optix" (NVIDIA only, same picture, faster), "egl"
    minutes: float = 2.0
    top_speed: float = 5.0     # m/s, the policy chooses 1 .. top_speed
    seed: int = 0
    # PPO
    horizon: int = 24          # control steps (50 ms) per update
    epochs: int = 3
    minibatches: int = 4
    lr: float = 5e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.002


class Policy(nn.Module):
    """Sensor encoder + five numbers the real car also has: speed, side slip, yaw rate, last steering, last speed command."""

    def __init__(self, encoder, shape):
        super().__init__()
        self.encoder = encoder(shape)
        with torch.no_grad():
            features = self.encoder(torch.zeros(1, *shape)).shape[1]
        self.body = nn.Sequential(nn.Linear(features + 5, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU())
        self.mean = nn.Linear(128, 2)              # steering, speed in [-1, 1]
        self.value = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.7))
        nn.init.orthogonal_(self.mean.weight, 0.01)
        nn.init.zeros_(self.mean.bias)

    def forward(self, image, proprio):
        h = self.body(torch.cat([self.encoder(image.float() / 255), proprio], 1))
        return self.mean(h), self.value(h)[:, 0]

    def log_prob(self, mean, action):
        return (-0.5 * ((action - mean) / self.log_std.exp()) ** 2 - self.log_std).sum(1)


def proprio(obs, env):
    s = obs["state"]                               # vx vy yaw_rate lateral heading_error steer speed
    x = torch.stack([s[:, 0] / 5, s[:, 1], s[:, 2] / 3, s[:, 5] / env.max_delta, s[:, 6] / 5], 1)
    return x.clamp(-3, 3)                          # lateral position and heading error are left out on purpose


def make_env(assets, cfg, cars, **kw):
    env = Env(assets, cars, physics=fast_physics(), sensors=(cfg.sensor,), renderer=cfg.renderer, scene=cfg.scene, noise=True, seed=cfg.seed, **kw)
    env.vmax = cfg.top_speed
    return env


def train(assets, cfg, observe, encoder, out, checkpoints=()):
    """PPO for cfg.minutes. Saves out/<name>.pt (and one file per checkpoint minute). Returns the policy and the log."""
    torch.manual_seed(cfg.seed)
    env = make_env(assets, cfg, cfg.cars, max_steps=400)
    dev, n, T = env.torch_dev, cfg.cars, cfg.horizon
    obs = env.reset()
    x, p = observe(obs), proprio(obs, env)
    policy = Policy(encoder, x.shape[1:]).to(dev)
    optim = torch.optim.Adam(policy.parameters(), cfg.lr)

    X = torch.zeros(T, *x.shape, dtype=torch.uint8, device=dev)
    P = torch.zeros(T, n, 5, device=dev)
    A = torch.zeros(T, n, 2, device=dev)
    logp, value, reward, done = (torch.zeros(T, n, device=dev) for _ in range(4))
    log, todo, steps, start = [], sorted(checkpoints), 0, time.perf_counter()

    def save(tag=""):
        path = out / f"{cfg.sensor}_{cfg.scene}_s{cfg.seed}{tag}.pt"
        torch.save(dict(policy=policy.state_dict(), shape=tuple(x.shape[1:]), config=vars(cfg)), path)
        return path

    while (minutes := (time.perf_counter() - start) / 60) < cfg.minutes:
        optim.param_groups[0]["lr"] = cfg.lr * (1 - 0.8 * minutes / cfg.minutes)

        # 1. drive
        distance = falls = 0.0
        for t in range(T):
            with torch.no_grad():
                mean, v = policy(x, p)
                a = mean + policy.log_std.exp() * torch.randn_like(mean)
                X[t], P[t], A[t], value[t], logp[t] = x, p, a, v, policy.log_prob(mean, a)
            obs, r, d = env.step(env.scale(a))
            reward[t] = r + cfg.gamma * v * (d == 2)          # 2 = time limit: the drive would have gone on
            done[t] = (d > 0).float()
            distance, falls = distance + r.clamp(min=0).mean(), falls + (d == 1).float().mean()
            x, p = observe(obs), proprio(obs, env)

        # 2. advantages (GAE)
        with torch.no_grad():
            adv, g, nxt = torch.zeros_like(reward), 0.0, policy(x, p)[1]
            for t in reversed(range(T)):
                g = reward[t] + cfg.gamma * nxt * (1 - done[t]) - value[t] + cfg.gamma * cfg.lam * (1 - done[t]) * g
                adv[t], nxt = g, value[t]
            target = (adv + value).flatten()
            adv = adv.flatten()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # 3. update
        fx, fp, fa, fl = X.flatten(0, 1), P.flatten(0, 1), A.flatten(0, 1), logp.flatten()
        for _ in range(cfg.epochs):
            for i in torch.randperm(T * n, device=dev).chunk(cfg.minibatches):
                mean, v = policy(fx[i], fp[i])
                ratio = (policy.log_prob(mean, fa[i]) - fl[i]).exp()
                loss = -torch.min(ratio * adv[i], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[i]).mean()
                loss = loss + 0.5 * (v - target[i]).pow(2).mean() - cfg.entropy * policy.log_std.sum()
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optim.step()

        steps += T * n
        seconds = time.perf_counter() - start
        log.append(dict(seconds=seconds, steps=steps, speed=float(distance) / T / 0.05, falls_per_s=float(falls) / T / 0.05))
        if len(log) % 50 == 0:
            print(f"{seconds:6.0f} s  {steps / 1e6:6.2f} M steps  {steps / seconds:8,.0f} step/s  {log[-1]['speed']:.2f} m/s  {log[-1]['falls_per_s']:.4f} off/s", flush=True)
        while todo and seconds / 60 >= todo[0]:
            save(f"_{todo.pop(0):g}min")
    path = save()
    path.with_suffix(".json").write_text(json.dumps(dict(config=vars(cfg), log=log)))
    env.close()
    return policy, log


@torch.no_grad()
def evaluate(assets, cfg, policy, observe, cars=64, seconds=90.0):
    """Drive from evenly spaced starts with sensor noise and without exploration. A car counts until it first leaves the road."""
    steps = int(seconds * 20)
    env = make_env(assets, cfg, cars, max_steps=10 ** 6, random_start=False)
    line, dev = env.line, env.torch_dev
    obs = env.reset(np.arange(cars) * line.n // cars)
    last = env.out["idx"].clone()
    points = torch.zeros(cars, device=dev)
    alive = torch.ones(cars, dtype=torch.bool, device=dev)
    lap_time = torch.full((cars,), float("nan"), device=dev)
    driven = torch.zeros(cars, device=dev)
    for k in range(steps):
        obs, _, done = env.step(env.scale(policy(observe(obs), proprio(obs, env))[0]))
        alive &= done == 0
        move = (env.out["idx"] - last + line.n // 2) % line.n - line.n // 2
        last = env.out["idx"].clone()
        points += move * alive
        driven += 0.05 * alive
        lap_time = torch.where((points >= line.n) & lap_time.isnan(), torch.full_like(lap_time, (k + 1) * 0.05), lap_time)
    env.close()
    laps = ~lap_time.isnan()
    return dict(one_lap=float(laps.float().mean()), no_exit=float(alive.float().mean()), lap_s=float(lap_time[laps].mean()) if laps.any() else None,
                speed=float((points * line.ds).sum() / driven.sum()), seconds=seconds, cars=cars)


def load(path, encoder, device=DEVICE):
    c = torch.load(path, map_location=device, weights_only=True)
    policy = Policy(encoder, c["shape"]).to(device)
    policy.load_state_dict(c["policy"])
    return policy, Config(**c["config"])


def main(sensor, observe, encoder, **defaults):
    cfg = Config(sensor=sensor, **defaults)
    a = argparse.ArgumentParser(description=f"PPO on the SRX8 GTE-R with {sensor}")
    a.add_argument("assets", help="folder with the car and the track")
    a.add_argument("--out", type=Path, default=Path("runs"))
    a.add_argument("--checkpoints", type=float, nargs="*", default=[], help="also save and evaluate after these minutes")
    a.add_argument("--load", type=Path, help="evaluate this policy instead of training")
    for k, v in vars(cfg).items():
        if k != "sensor":
            a.add_argument("--" + k, type=type(v), default=v)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.load:
        policy, cfg = load(a.load, encoder)
        print(json.dumps(evaluate(a.assets, cfg, policy, observe)))
        return
    cfg = Config(sensor=sensor, **{k: getattr(a, k) for k in vars(cfg) if k != "sensor"})
    policy, log = train(a.assets, cfg, observe, encoder, a.out, a.checkpoints)
    rows = []
    for m in [*a.checkpoints, None]:
        if m is not None:
            policy_m, _ = load(a.out / f"{sensor}_{cfg.scene}_s{cfg.seed}_{m:g}min.pt", encoder)
        r = dict(sensor=sensor, scene=cfg.scene, seed=cfg.seed, minutes=m or cfg.minutes, train_sps=log[-1]["steps"] / log[-1]["seconds"], **evaluate(a.assets, cfg, policy_m if m else policy, observe))
        rows.append(r)
        print("RESULT", json.dumps(r), flush=True)
    with open(a.out / "results.jsonl", "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
