"""Checks for odometry, particle filter, SLAM, 3D localization and the two sensor-only drivers, about one minute:
    python -m racing.locate.test_locate ASSETS"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from racing import core, tracks
from racing.drivers import depth_road, localized
from racing.locate import evaluate, slam
from racing.locate.odometry import attitude

A = sys.argv[1]
bad, began = [], time.time()


def check(name, ok, text):
    print(("PASS " if ok else "FAIL ") + f"{name}: {text}  [{time.time() - began:.0f} s]", flush=True)
    bad.extend([] if ok else [name])


def errors(n):
    return f"position {100 * n['place']:.1f} cm (95 %: {100 * n['place_95']:.1f}), heading {n['turn']:.2f} deg, {n['exits']} times off the road"


class Watch(localized.Driver):
    """Notes what the frame gives away about the true pose."""
    seen = []

    def restart(self, cars):
        shown = torch.isfinite(self.sim.placed).all(1)
        self.seen.append((cars.cpu().numpy().copy(), shown.cpu().numpy()))
        super().restart(cars)


def main():
    # the attitude from the "up" direction is the rotation matrix it came from
    c = json.loads((Path(A) / "centerline.json").read_text())
    R = torch.tensor(tracks.frames(c))
    off = (attitude(R[:, 2], torch.atan2(R[:, 1, 0], R[:, 0, 0])) - R).abs().max().item()
    check("attitude", off < 1e-6, f"largest difference {off:.1e}")

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        tracks.write(t / "flat", *tracks.random_curve(5, size=(13, 8)))
        flat = dict(track=t / "flat", cars=4, seconds=12)

        for name, track, limit in (("flat", t / "flat", 8), ("hills", A, 8)):
            r = core.run(evaluate.Passenger(2.0), A, track=track, cars=8, seconds=12)
            d = evaluate.drift(r)
            check(f"odometry, {name}", d[0] < limit, f"{d[0]:.1f} % of the way after 10 m (95 %: {d[1]:.1f} %), {d[2]:.2f} deg/m")

        n = evaluate.numbers(core.run(localized.Driver("pf2d"), A, **flat))
        check("2D filter", n["place_95"] < 0.15 and n["exits"] == 0, errors(n))
        n = evaluate.numbers(core.run(localized.Driver("pf2d", start="global"), A, **flat))
        check("2D filter, start unknown", n["place_95"] < 0.3 and n["exits"] <= 1 and n["never"] == 0, errors(n) + f", sure and right after {n['after_max']:.1f} s")

        w = Watch("pf2d", speed=4.0)                                        # too fast: the cars leave the road and are put back
        n = evaluate.numbers(core.run(w, A, solid_walls=False, **flat))
        check("back on the road", n["exits"] > 3 and n["place"] < 0.15, errors(n))
        check("truth only for cars just placed", all((cars == shown).all() for cars, shown in w.seen[1:]) and len(w.seen) > 3, f"{len(w.seen) - 1} restarts")

        log = slam.record(A, t / "flat", speed=2.0)
        made = slam.make_map(log, t / "map")
        walls = made["moved"]
        check("SLAM map", walls["wall_95"] < 0.12, f"walls {100 * walls['wall_median']:.1f} cm (95 %: {100 * walls['wall_95']:.1f}) from the truth after moving the map")
        info = tracks.write(t / "again", *tracks.read_map(t / "map" / "map.yaml"))
        true = tracks.centerline(tracks.read_file(t / "flat" / "centerline.json")[0])
        length = true["ds"] * len(true["x"])
        check("SLAM map -> track", abs(info["length_m"] - length) < 0.03 * length, f"{info['length_m']} m, true track {length:.1f} m")
        n = evaluate.numbers(core.run(localized.Driver("pf2d", map=str(t / "map" / "map.yaml")), A, **flat), np.array(made["fit"]))
        check("drive on the SLAM map", n["place_95"] < 0.2 and n["exits"] == 0, errors(n))

    n = evaluate.numbers(core.run(localized.Driver("track3d"), A, cars=8, seconds=12))
    check("3D filter, hills and bridge", n["place_95"] < 0.15 and n["exits"] == 0, errors(n))
    s = core.run(depth_road.Driver(1.5), A, cars=8, seconds=12).summary()[0]
    check("depth camera only", s["exits"] == 0 and s["speed"] > 1.2, f"{s['exits']} times off the road at {s['speed']:.2f} m/s")
    print(("ALL PASS" if not bad else f"FAILED: {bad}") + f" ({time.time() - began:.0f} s)")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
