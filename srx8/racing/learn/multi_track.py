"""Many tracks in one world, so that one Env trains on all of them at the speed of one track.

    world = make_world("/tmp/tracks", seeds=range(100, 124))          # 24 random tracks (8 with a bridge) + 8 drawn ones, side by side
    env = Env(ASSETS, 4096, track=world, sensors=("depth",))          # every car starts on a random place of a random track

Look at the tracks or measure the speed:
    python -m racing.learn.multi_track ASSETS --tracks 16 --cars 4096 --sensor depth
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from racing.learn import common, default_scene  # noqa: F401
from env import Env
from racing import tracks as track_tool

DRAWN = sorted((Path(__file__).resolve().parents[2] / "tracks").glob("t0[1-8]_*.json"))    # made with the track editor, none is the default track
LIFT = 0.15                                                    # m, deck of the drawn tracks above the floor


def random_shape(seed, wide=False):
    """xyz, bank, width of a random track. Size, road width, hills and banking vary with the seed. Every third one has a bridge.
    wide: tighter corners, steeper hills and more banking, for training."""
    rng = np.random.default_rng(seed + 12345)
    size = (rng.uniform(13 if wide else 16, 26), rng.uniform(8 if wide else 9, 13))       # m
    hills = rng.uniform(0, 1.1 if wide else 0.8)                                          # m
    bank = rng.uniform(0, 18 if wide else 14)                                             # deg
    width = round(rng.uniform(0.9, 1.6), 2)                                               # m
    radius = max(0.8 if wide else 0.9, width / 2 + 0.25)
    base = rng.uniform(0.1, 0.25)                                                         # m, deck above the floor (see make_tracks)
    if seed % 3 == 0:                                                                     # every third track crosses over itself
        size = (rng.uniform(15, 24), rng.uniform(10, 15))
        xyz, angle = track_tool.random_bridges(seed, size, hills, bank, width, radius)
    else:
        xyz, angle = track_tool.random_curve(seed, size, hills, bank, width, radius)
    if seed % 2:                                                                          # half of the tracks in the other direction
        xyz, angle = xyz[::-1].copy(), -angle[::-1]
    return xyz, angle, width, base


def make_tracks(folder, seeds, wide=False):
    """Track folders folder/s<seed>, made if missing.

    The road is a deck raised a little above the floor, like the default track. Where the road lies on the floor, a depth
    camera cannot tell one from the other: such a track cannot be driven by depth without walls."""
    out = []
    for seed in seeds:
        path = Path(folder) / f"{'w' if wide else 's'}{seed}"
        if not (path / "centerline.json").exists():
            xyz, bank, width, base = random_shape(seed, wide)
            track_tool.write(path, xyz, bank, width, lift=base)
        out.append(path)
    return out


def make_world(folder, seeds, drawn=True):
    """One track folder with all training tracks side by side."""
    folder = Path(folder)
    seeds = list(seeds)
    world = folder / f"world_{seeds[0]}_{len(seeds)}{'_drawn' if drawn else ''}"
    if not (world / "centerline.json").exists():
        parts = make_tracks(folder, seeds, wide=True)
        for f in DRAWN if drawn else []:
            path = folder / f.stem
            if not (path / "centerline.json").exists():
                track_tool.write(path, *track_tool.read_file(f), lift=LIFT)
            parts.append(path)
        track_tool.join(world, parts)
    return world


def main():
    import warp as wp
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--tracks", type=int, default=24, help="random tracks")
    a.add_argument("--cars", type=int, default=4096)
    a.add_argument("--sensor", default="depth")
    a.add_argument("--renderer", default="warp")
    a.add_argument("--work", type=Path, default=Path("runs/tracks"))
    a = a.parse_args()
    device = wp.get_device()
    before = device.free_memory
    world = make_world(a.work, range(100, 100 + a.tracks))
    env = Env(a.assets, a.cars, track=world, sensors=(a.sensor,), renderer=a.renderer, scene=default_scene(a.sensor), noise=True)
    env.reset()
    steps = 100
    for k in range(steps + 10):
        if k == 10:
            env.sync()
            start = time.perf_counter()
        env.step(env.expert())
    env.sync()
    loops = len(json.loads((world / "centerline.json").read_text())["loops"])
    print(f"{loops} tracks, {a.cars} cars, {a.sensor}: {steps * env.n / (time.perf_counter() - start):,.0f} steps/s, "
          f"GPU memory {(before - device.free_memory) / 2 ** 30:.2f} GB, {float((env.out['done'] == 1).float().mean()) * 100:.1f} % off the road in the last step")
    env.close()


if __name__ == "__main__":
    main()
