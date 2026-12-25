"""Checks for new tracks, the driver frame and the scoring:  python test_racing.py ASSETS [OUT_DIR for a picture]"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from racing import core, tracks
from racing.drivers import pure_pursuit

A, out = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else None
bad = []


def check(name, ok, text):
    print(("PASS " if ok else "FAIL ") + f"{name}: {text}", flush=True)
    bad.extend([] if ok else [name])


class Gap(core.OneCar):
    """One-car driver on sensors only: steer towards the longest beam."""
    sensors, scene = ("lidar2d", "imu", "wheels"), "track_wall"
    def drive(self, obs):
        scan = np.minimum(np.convolve(obs["lidar2d"], np.ones(25) / 25, "same")[90:271], 5)
        return np.radians(np.argmax(scan) - 90) * 0.75, 1.2


def main():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        same = json.loads((Path(A) / "centerline.json").read_text())
        tracks.write(t / "copy", *tracks.read_file(Path(A) / "centerline.json"))
        tracks.write(t / "new", *tracks.random_curve(3, hills=.3, bank_deg=6))
        a = core.run(pure_pursuit.Driver(), A, cars=4, seconds=25, start=[0, 1500, 3000, 4500])
        b = core.run(pure_pursuit.Driver(), A, cars=4, seconds=25, start=[0, 1500, 3000, 4500], track=t / "copy")
        d = [abs(x["distance"] - y["distance"]) for x, y in zip(a.cars, b.cars)]
        check("remade track", max(d) < 0.3 and sum(c["exits"] for c in a.cars + b.cars) == 0, f"same distance after 25 s within {max(d):.3f} m")
        for physics in ("cpu", "warp"):
            r = core.run(pure_pursuit.Driver(), A, cars=4, seconds=62, track=t / "new", physics=physics)
            s = r.summary()[0]
            L = r.meta["length"]
            check(f"new track, {physics}", s["laps"] == 8 and s["exits"] == 0 and abs(s["mean_lap"] - L / 2.0) < 1.0, f"{s['laps']} laps of {L:.1f} m in {s['mean_lap']:.2f} s at 2 m/s")
        tracks.write(t / "wide", *tracks.read_file(t / "new" / "centerline.json")[:2], 1.5)          # other road width than the first track
        tracks.join(t / "both", [t / "copy", t / "wide"])
        n = tracks.read_file(t / "copy" / "centerline.json")[0].shape[0]
        for physics in ("cpu", "warp"):                                          # the same drive on the joined world and on the single track, walls included
            d = []
            for folder, start in ((t / "both", [n + 700, n + 10]), (t / "wide", [700, 10])):
                e = core.Env(A, 2, physics=physics, scene="track_wall", solid_walls=True, track=folder, max_steps=10 ** 6, on_exit="put_back", sensors=("lidar2d",))
                o, push = e.reset(np.array(start)), 0
                for k in range(60):
                    a = e.expert(2.5)
                    if k > 30:                                                     # into the wall
                        a[:, 0] = 0.25
                    o, _, _ = e.step(a)
                    push = push + e.wall.numpy()
                d.append((e.out["progress"].cpu().numpy().copy(), e.out["state"][:, :4].cpu().numpy().copy(), o["lidar2d"].cpu().numpy().copy(), push))
                e.close()
            x, y = d
            check(f"two tracks in one world, {physics}", x[3].min() > 0 and np.abs(x[3] - y[3]).max() < .1 and np.abs(x[0] - y[0]).max() < .05 and np.abs(x[1] - y[1]).max() < .05 and np.median(np.abs(x[2] - y[2])) < .01,
                  f"progress differs by {np.abs(x[0] - y[0]).max() * 1000:.1f} mm, LiDAR median by {np.median(np.abs(x[2] - y[2])) * 1000:.1f} mm, both cars pushed against the wall with {x[3].min():.1f} N s or more")
        r = core.run(Gap(), A, cars=4, seconds=20, track=t / "new")
        check("one-car driver, sensors only", all(c["distance"] > 15 for c in r.cars), f"{min(c['distance'] for c in r.cars):.1f} m or more in 20 s, {sum(c['exits'] for c in r.cars)} exits")
        r = core.run([pure_pursuit.Driver(1.5), pure_pursuit.Driver(2.5)], A, cars=8, seconds=30, track=t / "new")
        s = r.summary()
        p = r.save(t / "log.npz")
        with np.load(p) as z:                                                     # closed again: Windows cannot delete an open file
            shape = z["qpos"].shape
        check("race of two drivers", s[1]["speed"] > s[0]["speed"] and s[0]["hits"] == s[1]["hits"] > 0 and shape == (600, 8, 7), f"speeds {s[0]['speed']:.2f} and {s[1]['speed']:.2f} m/s, {s[0]['hits']} contacts, log {p.stat().st_size / 1e6:.1f} MB")
        if out:
            from PIL import Image
            from env import Env
            e = Env(A, 2, physics="cpu", race=2, sensors=("rgb",), renderer="egl", res=(640, 400), scene="track_wall", track=t / "new")
            o = e.reset(np.array([700]))
            out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.concatenate(list(o["rgb"].cpu().numpy()[..., 2::-1]), 1)).save(out / "new_track.png")
            e.close()
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
