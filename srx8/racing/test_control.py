"""Every control driver must complete laps on three tracks and stay on the road:  python -m racing.test_control ASSETS [driver ...]

Tracks: the default one (hills, banks, bridge) and two generated ones (flat, and hilly with banks). LiDAR noise is on.
16 cars start evenly spaced. "Laps" are timed laps, "relay" counts full laps driven by all cars together: every metre of road is
driven at least twice. "Edge": how close a corner of the car body came to the road edge (negative: beyond it, or into the wall).
A driver passes when no car leaves the road, no wall is touched, and every car has driven at least one eighth of the lap.
"""
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from racing import core, tracks  # noqa: E402

DRIVERS = ("mpc", "mppi", "stanley", "raceline", "pure_pursuit", "follow_gap", "disparity", "wall_follow")
BODY = [(x, y) for x in (-0.056, 0.388) for y in (-0.139, 0.139)]                            # corners of the body, m from the rear axle centre


def body_to_edge(result):
    """Smallest distance [m] of the body corners to the road edge, for every logged step and car. Negative = outside."""
    c = json.loads((Path(result.meta["track"]) / "centerline.json").read_text())
    road, left = np.stack([c["x"], c["y"], c["z"]], 1), tracks.frames(c)[:, :, 1]
    q = result.log["qpos"]
    w, x, y, z = np.moveaxis(q[..., 3:], -1, 0)
    ahead = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    beside = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    high = np.array([1, 1, 3])                                                               # count height more: the road below the bridge is another place
    tree, out = cKDTree(road * high), np.full(q.shape[:2], np.inf)
    for a, b in BODY:
        p = q[..., :3] + a * ahead + b * beside
        i = tree.query((p * high).reshape(-1, 3))[1].reshape(out.shape)
        out = np.minimum(out, c["width"] / 2 - np.abs(((p - road[i]) * left[i]).sum(-1)))
    return out


def job(task):
    """One driver on all tracks."""
    name, assets, folders = task
    lines = []
    for track in folders:
        length = track_length(track)
        driver = core.load(name)
        # enough for one timed lap, which starts 5 m after the start. On a long track the relay is enough
        slowest = 1.9 if name == "pure_pursuit" else 2.8 if driver.scene == "track_wall" else 4.3
        seconds = min((length + 6) / slowest + 1, 20 if length < 100 or name == "pure_pursuit" else 10)
        r = core.run(driver, assets, track=track, cars=16, seconds=seconds, names=[name], threads=1)
        s, edge = r.summary()[0], body_to_edge(r)
        distance = [c["distance"] for c in r.cars]
        touch = edge.min() < 0.005 and driver.scene == "track_wall"
        ok = s["exits"] == 0 and not touch and min(distance) > length / 8
        lap = "   -  " if s["mean_lap"] is None else f"{s['mean_lap']:6.2f}"
        lines.append((ok, f"{'PASS' if ok else 'FAIL'} {name:13s} {Path(track).name:8s} lap {lap} s  laps {s['laps']:2d}  relay {sum(distance) / length:4.1f}  "
                          f"exits {s['exits']}  edge {edge.min():+.2f} m  {s['act_ms']:5.1f} ms/step"))
    return lines


def track_length(folder):
    c = json.loads((Path(folder) / "centerline.json").read_text())
    return c["ds"] * len(c["x"])


if __name__ == "__main__":
    assets, names, t0 = sys.argv[1], sys.argv[2:] or DRIVERS, time.time()
    with tempfile.TemporaryDirectory() as t:
        folders = [str(Path(assets).resolve())]
        for name, seed, hills, bank in (("flat", 5, 0.0, 0), ("hills", 2, 0.3, 6)):
            tracks.write(Path(t) / name, *tracks.random_curve(seed, size=(14, 8), hills=hills, bank_deg=bank))
            folders.append(str(Path(t) / name))
        with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
            good = True
            for lines in pool.map(job, [(n, assets, folders) for n in names]):
                for ok, text in lines:
                    print(text, flush=True)
                    good &= ok
    print(("ALL PASS" if good else "FAILED") + f" in {time.time() - t0:.0f} s")
    sys.exit(not good)
