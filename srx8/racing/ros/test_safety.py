"""Safety layer test (about a minute).  Add --speeds 2 2.5 to see a driver that is too fast for itself.

    cd srx8 && python -m racing.ros.test_safety ASSETS [--track FOLDER]

1. A driver that goes straight at a wall (scene "blocks", end wall) at 1, 2, 3, 4 m/s must be stopped before contact.
2. A good driver (pure pursuit on the walled track) must not be disturbed: interventions per km.
3. Watchdog: old, NaN and out-of-range commands must give speed 0.
"""
import argparse
import math

import numpy as np
import torch
import warp as wp

from racing import core, safety
from racing.ros.place import place

WALL_FACE = -0.92                      # x of the end wall of the "blocks" scene, m


class Straight(core.Driver):
    """Never looks: steering straight, constant speed."""
    sensors = ()

    def __init__(self, speed=2.0):
        self.speed = speed

    def act(self, obs):
        return torch.tensor([[0.0, self.speed]] * self.sim.n, device=self.sim.device)


def wall(assets, speeds=(1, 2, 3, 4), seconds=9.0):
    env = core.Env(assets, len(speeds), physics="cpu", sensors=("lidar2d", "wheels"), scene="blocks", noise=True,
                   max_steps=10 ** 9, random_start=False)
    drivers = [safety.Safe(Straight(float(v))) for v in speeds]
    for d in drivers:
        d.start(core.Sim(env, 1))
    obs = env.reset()
    for i in range(len(speeds)):
        place(env, i, 8.0, -0.3, math.pi)
    obs = env._obs()
    steps = int(seconds / env.dt)
    x, v = np.zeros((steps, len(speeds))), np.zeros((steps, len(speeds)))
    brake = np.zeros((steps, len(speeds)), bool)
    for k in range(steps):
        cmd = torch.cat([d.act(dict(lidar2d=obs["lidar2d"][i:i + 1], wheels=obs["wheels"][i:i + 1])) for i, d in enumerate(drivers)])
        brake[k] = [bool(d.braking[0]) for d in drivers]
        x[k] = wp.to_torch(env.qpos)[:, 0].cpu().numpy()                 # state before the step
        v[k] = env.out["state"][:, 0].cpu().numpy()
        obs, _, done = env.step(cmd)
        assert not done.any(), "car left the test area"
    env.close()
    print("| commanded [m/s] | speed at brake [m/s] | braking distance [m] | gap left to the wall [m] | contact |")
    print("|---|---|---|---|---|")
    ok = True
    for i, s in enumerate(speeds):
        k = int(np.argmax(brake[:, i])) if brake[:, i].any() else None
        gap = float((x[:, i] - safety.FRONT - WALL_FACE).min())                # bumper to wall
        contact = gap <= 0.005
        dist = "-" if k is None else f"{x[k, i] - x[k:, i].min():.2f}"
        at = "-" if k is None else f"{v[k, i]:.2f}"
        print(f"| {s} | {at} | {dist} | {gap:.2f} | {'YES' if contact else 'no'} |")
        ok &= not contact
    return ok


def laps(assets, track, speeds=(2,), seconds=40.0, cars=8):
    name = track or assets
    print(f"\nNormal driving, pure pursuit (truth) on {name} with walls, {cars} cars, {seconds:.0f} s")
    print("| speed [m/s] | driver | distance [km] | off road | mean lap [s] | AEB brakes per km | speed caps per km | watchdog stops |")
    print("|---|---|---|---|---|---|---|---|")
    for s in speeds:
        for safe in (False, True):
            d = core.load(f"racing.safety:Safe?driver=pure_pursuit,speed={s}" if safe else f"pure_pursuit?speed={s}")
            d.scene = "track_wall"
            r = core.run(d, assets, track=track, cars=cars, seconds=seconds, names=["x"], log=False)
            row = r.summary()[0]
            km = sum(c["distance"] for c in r.cars) / 1000
            c = d.count if safe else None
            lap = "-" if row["mean_lap"] is None else f"{row['mean_lap']:.2f}"
            print(f"| {s} | {'with safety' if safe else 'alone'} | {km:.2f} | {row['exits']} | {lap} | "
                  + (f"{c['brake'] / km:.1f} | {c['cap'] / km:.1f} | {c['watchdog']} |" if safe else "- | - | - |"))


def watchdog():
    w = safety.Watchdog(timeout=0.25)
    cmd = torch.tensor([[0.1, 2.0], [0.1, 2.0], [float("nan"), 2.0], [0.1, float("inf")], [2.0, 2.0], [0.1, 50.0]])
    age = torch.tensor([0.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    out, bad = w.check(cmd, age)
    assert bad.tolist() == [False, True, True, True, True, True], bad
    assert torch.isfinite(out).all() and out[1:, 1].abs().max() == 0 and out[0, 1] == 2
    print("\nwatchdog: old / NaN / inf / out-of-range commands all give speed 0: ok")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--track")
    a.add_argument("--speeds", type=float, nargs="+", default=(2,))
    a.add_argument("--seconds", type=float, default=40)
    a.add_argument("--device", default="cpu", help="Warp device; cpu is quick enough and does not wait for a busy GPU")
    a = a.parse_args()
    wp.set_device(a.device)
    watchdog()
    ok = wall(a.assets)
    laps(a.assets, a.track, a.speeds, a.seconds)
    print("\nwall test:", "passed" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)
