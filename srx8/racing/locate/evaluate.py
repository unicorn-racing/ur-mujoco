"""Compare all localizers and print one table.

    python -m racing.locate.evaluate ASSETS [--tracks FOLDER ...] [--seconds 75] [--cars 8] [--out PICTURES]
    python -m racing.locate.evaluate ASSETS --quick                                    # 25 s, no SLAM

The default track of ASSETS is always included. Position and heading errors are the estimate against the truth of the simulator.
The driver (drivers/localized.py) never sees that truth, it drives on its own estimate. "odometry" is different: dead reckoning gets lost
within some metres, so a driver with the true pose drives and the odometry only listens.

Errors count from one second after the localizer first says that it is sure of its place, also when it is wrong.
"right after" is the time until it is sure and within 0.5 m of the truth: median and slowest start, and how often that never happened.
For a map from SLAM the whole map is first moved onto the track (one shift and turn), because its frame is only as good as the first scans.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from racing import core
from racing.drivers import localized, pure_pursuit
from racing.locate import slam, wallmap
from racing.locate.odometry import Odometry

wrap = slam.wrap


class Passenger(pure_pursuit.Driver):
    """The true pose drives, the odometry listens."""
    sensors = Odometry.sensors

    def start(self, sim):
        super().start(sim)
        self.odometry = Odometry()
        self.odometry.start(sim)

    def restart(self, cars):
        self.odometry.restart(cars, torch.nan_to_num(self.sim.placed[:, [0, 1, 3]]))

    def act(self, obs):
        pose = self.odometry.update(obs)
        self.debug = {"pose": pose, "sure": self.odometry.sure}
        return super().act(obs)


def compare(result, fit=np.zeros(3)):
    """Estimated and true poses (T, N, 3) at the same moments, and which rows count. The estimate of step k + 1 belongs to the state after step k."""
    estimate, sure = result.log["debug_0_pose"][1:].astype(float), result.log["debug_0_sure"][1:]
    q = result.log["qpos"][:-1].astype(float)
    yaw = np.arctan2(2 * (q[..., 3] * q[..., 6] + q[..., 4] * q[..., 5]), 1 - 2 * (q[..., 5] ** 2 + q[..., 6] ** 2))
    truth = np.stack([q[..., 0], q[..., 1], yaw], -1)
    estimate = slam.compose(np.broadcast_to(fit, estimate.shape), estimate)
    placed = result.log["done"][:-1, :estimate.shape[1]] > 0
    placed[0] = True
    second, counts, after = int(round(1 / result.meta["dt"])), np.zeros(sure.shape, bool), []
    for car in range(sure.shape[1]):
        starts = np.flatnonzero(placed[:, car])
        for a, b in zip(starts, np.r_[starts[1:], len(sure)]):
            if sure[a:b, car].any():
                first = a + int(np.argmax(sure[a:b, car]))
                right = sure[a:b, car] & (np.linalg.norm((estimate - truth)[a:b, car, :2], axis=1) < 0.5)
                after.append(np.argmax(right) / second if right.any() else np.inf)
                counts[first + second:b, car] = True
    return estimate, truth, counts, after


def numbers(result, fit=np.zeros(3)):
    estimate, truth, counts, after = compare(result, fit)
    place = np.linalg.norm((estimate - truth)[..., :2], axis=2)[counts]
    turn = np.degrees(np.abs(wrap(estimate - truth)[..., 2]))[counts]
    found = [t for t in after if np.isfinite(t)]
    s = result.summary()[0]
    return dict(place=np.median(place), place_95=np.percentile(place, 95), turn=np.median(turn), turn_95=np.percentile(turn, 95), lost=(place > 1).mean(),
                after=np.median(after), after_max=max(found, default=np.inf), never=len(after) - len(found),
                exits=s["exits"], exits_per_km=s["exits_per_km"], laps=s["laps"], lap=s["mean_lap"], ms=s["act_ms"])


def drift(result, way=10.0):
    """Dead reckoning error after `way` metres, in % of the way: every piece of the drive starts again without error."""
    estimate, truth, _, _ = compare(result)
    out = []
    for car in range(truth.shape[1]):
        step = np.linalg.norm(np.diff(truth[:, car, :2], axis=0), axis=1)
        jump = step > 0.4                                            # put back on the road
        s = np.r_[0, np.cumsum(np.where(jump, 1e6, step))]
        a = np.arange(0, len(s) - 1, 10)
        b = np.searchsorted(s, s[a] + way)
        a, b = a[b < len(s)], b[b < len(s)]
        a, b = a[s[b] - s[a] < way + 1], b[s[b] - s[a] < way + 1]
        d = slam.between(estimate[a, car], estimate[b, car]) - slam.between(truth[a, car], truth[b, car])
        out.append(np.c_[np.linalg.norm(d[:, :2], axis=1) / way * 100, np.degrees(np.abs(wrap(d[:, 2])))])
    out = np.vstack(out)
    return np.median(out[:, 0]), np.percentile(out[:, 0], 95), np.median(out[:, 1]) / way


def picture(path, track, runs, fits):
    """Trajectories of car 0 over the road, and the position error over the distance of all cars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6))
    for e in wallmap.road_edges(track)[0]:
        left.plot(*e.T, color="0.8", lw=1)
    for k, (name, result) in enumerate(runs.items()):
        estimate, truth, counts, _ = compare(result, fits.get(name, np.zeros(3)))
        if k == 0:
            left.plot(*truth[:, 0, :2].T, color="black", lw=2.5, alpha=0.4, label="true path (first run)")
        show = np.where(counts[:, :1], estimate[:, 0, :2], np.nan)
        left.plot(*show.T, lw=1, color=f"C{k}", label=name)
        error = np.where(counts, np.linalg.norm((estimate - truth)[..., :2], axis=2), np.nan)
        way = result.log["progress"][:-1, :error.shape[1]]
        order = np.argsort(way, axis=None)
        x, y = way.ravel()[order], error.ravel()[order]
        bins = np.arange(0, x.max(), 1.0)
        i = np.digitize(x, bins)
        middle = [np.nanmedian(y[i == j]) if np.isfinite(y[i == j]).any() else np.nan for j in range(1, len(bins))]
        right.plot(bins[1:], 100 * np.array(middle), color=f"C{k}", lw=1, label=name)
    left.set(aspect="equal", xlabel="x [m]", ylabel="y [m]")
    left.legend(fontsize=8)
    right.set(xlabel="distance driven [m]", ylabel="position error, median of the cars [cm]", yscale="log")
    right.grid(alpha=0.3)
    right.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def flat(track):
    c = json.loads((Path(track) / "centerline.json").read_text())
    return np.ptp(c["z"]) < 0.02 and np.abs(c["bank"]).max() < 0.01


def evaluate(assets, tracks, seconds=75, cars=8, out=None, use_slam=True, speed=2.0):
    rows = []
    for track in tracks:
        name = "default" if Path(track) == Path(assets) else Path(track).name
        kw = dict(track=track, cars=cars, seconds=seconds)
        runs, fits = {"odometry (listens)": core.run(Passenger(speed), assets, **kw)}, {}
        walk = drift(runs["odometry (listens)"])
        # by, arguments: a flat road without walls shows nothing to a 3D LiDAR, so there track3d gets walls
        todo = {"pf2d": dict(by="pf2d"), "pf2d, start unknown": dict(by="pf2d", start="global")}
        if use_slam and flat(track) and out:
            folder = Path(out) / f"slam_{name}"
            made = slam.make_map(slam.record(assets, track, speed=1.5), folder)
            slam.report(made)
            todo["pf2d on SLAM map"] = dict(by="pf2d", map=made["map"])
            fits["pf2d on SLAM map"] = np.array(made["fit"])
        if not flat(track):
            todo["track3d"] = dict(by="track3d")
        todo["track3d, walls"] = dict(by="track3d", walls=True)
        for label, arguments in todo.items():
            runs[label] = core.run(localized.Driver(speed=speed, **arguments), assets, **kw)
        for label, result in runs.items():
            n = dict(numbers(result, fits.get(label, np.zeros(3))), track=name, by=label)
            if label.startswith("odometry"):
                n["drift"] = walk
            rows.append(n)
            print(line(n), flush=True)
        if out:
            Path(out).mkdir(parents=True, exist_ok=True)
            picture(Path(out) / f"localizers_{name}.png", track, runs, fits)
    return rows


HEAD = ("track", "localizer", "position error median / 95 % [cm]", "heading error median / 95 % [deg]", "more than 1 m off",
        "right after median / slowest [s] (never)", "laps", "mean lap [s]", "off road (per km)", "time per step [ms]")


def line(n):
    lap = "-" if n["lap"] is None else f"{n['lap']:.2f}"
    cells = (n["track"], n["by"], f"{100 * n['place']:.1f} / {100 * n['place_95']:.1f}", f"{n['turn']:.2f} / {n['turn_95']:.2f}", f"{n['lost']:.1%}",
             f"{n['after']:.1f} / {n['after_max']:.1f} ({n['never']})", n["laps"], lap, f"{n['exits']} ({n['exits_per_km']:.1f})", f"{n['ms']:.1f}")
    return "| " + " | ".join(map(str, cells)) + " |"


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--tracks", nargs="*", default=[], help="more track folders")
    a.add_argument("--seconds", type=float, default=75)
    a.add_argument("--cars", type=int, default=8)
    a.add_argument("--speed", type=float, default=2.0)
    a.add_argument("--out", default="locate_out", help="folder for pictures and the SLAM maps")
    a.add_argument("--quick", action="store_true")
    a = a.parse_args()
    rows = evaluate(a.assets, [a.assets, *a.tracks], 25 if a.quick else a.seconds, a.cars, a.out, not a.quick, a.speed)
    print(f"\n{a.cars} cars, {a.speed} m/s, sensor noise on\n| " + " | ".join(HEAD) + " |\n" + "|---" * len(HEAD) + "|")
    for n in rows:
        print(line(n))
    print("\nDead reckoning, error after every 10 m of way, in % of the way:")
    for n in rows:
        if "drift" in n:
            print(f"  {n['track']}: median {n['drift'][0]:.1f} %, 95 % {n['drift'][1]:.1f} %, heading {n['drift'][2]:.2f} deg per metre")
