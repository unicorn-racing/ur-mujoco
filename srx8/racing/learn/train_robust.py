"""PPO of examples/common.py, trained on many random tracks with domain randomization.

    python -m racing.learn.train_robust ASSETS --sensor depth
    python -m racing.learn.train_robust ASSETS --sensor lidar2d --minutes 10 --checkpoints 5 --out runs/robust

The policy network, the PPO and the input are those of examples/train_<sensor>.py (the input includes the true vx, vy and
yaw rate, here with noise added). Only the environment differs: a world with many tracks (multi_track.py) and Randomized (randomize.py).
2D LiDAR drives on tracks with walls. The default track of ASSETS is not used, so it stays unseen.

Saves OUT/<sensor>_<scene>_s<seed>.pt (and _<minute>min.pt at the checkpoints) and a .json training log.
Look at it with racing.learn.unseen.
"""
import argparse
import dataclasses
import json
import time
from pathlib import Path

from racing.learn import common, default_scene, sensor_parts
from env import Env, fast_physics
from racing.learn.multi_track import make_world
from racing.learn.randomize import Randomized, Ranges, noise_dict

TRAIN_SEEDS = range(100, 200)        # random tracks for training; unseen.py uses seeds from 900


def train_robust(assets, cfg, out, tracks=24, noise=2.0, ranges=None, checkpoints=(), work=None):
    observe, encoder = sensor_parts(cfg.sensor)
    world = make_world(work or out / "tracks", TRAIN_SEEDS[:tracks])

    def make_env(assets, cfg, cars, **kw):                    # replaces common.make_env, which common.train calls
        env = Env(assets, cars, physics=fast_physics(), sensors=(cfg.sensor,), renderer=cfg.renderer, scene=cfg.scene, noise=noise_dict(noise),
                  seed=cfg.seed, track=world, **kw)
        env = Randomized(env, ranges or Ranges(), seed=cfg.seed)
        env.vmax = cfg.top_speed
        return env

    original = common.make_env
    common.make_env = make_env
    try:
        return common.train(assets, cfg, observe, encoder, out, checkpoints)
    finally:
        common.make_env = original


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--sensor", default="depth", choices=("depth", "lidar2d", "lidar3d", "rgb"))
    a.add_argument("--out", type=Path, default=Path("runs/robust"))
    a.add_argument("--minutes", type=float, default=10.0)
    a.add_argument("--checkpoints", type=float, nargs="*", default=[])
    a.add_argument("--tracks", type=int, default=24, help="random tracks; the drawn tracks of tracks3d/out are added")
    a.add_argument("--cars", type=int, default=4096, help="all tracks together")
    a.add_argument("--noise", type=float, default=2.0, help="factor on the standard sensor noise")
    a.add_argument("--renderer", default="warp")
    a.add_argument("--top_speed", type=float, default=5.0)
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = common.Config(sensor=a.sensor, scene=default_scene(a.sensor), cars=a.cars, renderer=a.renderer,
                        minutes=a.minutes, top_speed=a.top_speed, seed=a.seed, minibatches=max(4, a.cars // 256))
    start = time.perf_counter()
    _, log = train_robust(a.assets, cfg, a.out, a.tracks, a.noise, checkpoints=a.checkpoints)
    print("trained", json.dumps(dict(sensor=a.sensor, seconds=round(time.perf_counter() - start), steps=log[-1]["steps"],
                                     tracks=a.tracks, noise=a.noise, ranges=dataclasses.asdict(Ranges()))))


if __name__ == "__main__":
    main()
