"""2D LiDAR SLAM: drive one lap without a map, then make a map of the walls.

    python -m racing.locate.slam drive ASSETS LOG.npz [--track FOLDER] [--speed 1.0]     drive one lap without a map and record
    python -m racing.locate.slam map   LOG.npz OUT                                        LOG -> OUT/map.yaml + map.png + slam.png
    python -m racing.tracks map NEWTRACK OUT/map.yaml                                     map -> track folder with a centre line

Input: "lidar2d", "imu", "wheels" of one car. The log also holds the true pose ("truth"). It is used for two things only: the map starts
at the true start pose, so that map and track have the same coordinates, and the report compares the result with the truth.

1. Keyframes: one scan every 0.25 m.
2. Scan matching: point-to-line ICP of the new scan against the last 15 keyframes (a submap), starting from the odometry.
   The wheel radius is never known exactly, so the ratio between matched and measured way is learned on the go.
   The odometry also stays in the equations as a weak spring, because a scan in a straight corridor cannot tell how far the car went.
3. Loop closure: the last submap is searched on the submap of the start (all shifts and turns in a window), then matched with ICP.
   One scan alone is not enough: in a smooth corridor it fits at many places.
4. Pose graph: move all keyframes a little so that neighbours keep their relative poses and the loop closes (least squares).
5. Map: count for every cell how often a beam ended there and how often a beam passed through.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

from racing import core
from racing.locate import arcs, wallmap
from racing.locate.odometry import Odometry


# ---- drive and record
class Explorer(core.Driver):
    """No map, no pose: 2D LiDAR only. Steers along the arc that stays away from the walls."""
    sensors = ("lidar2d", "imu", "wheels")
    scene = "track_wall"

    def __init__(self, speed=1.0):
        self.speed = speed

    def act(self, obs):
        bend, _ = arcs.clearest_arc(*arcs.scan_points(obs["lidar2d"], self.sim.specs["lidar2d"]))
        steer = torch.atan(self.sim.wheelbase * bend)
        return torch.stack([steer, torch.full_like(steer, self.speed)], 1)


def record(assets, track, speed=1.0, more=4.0, seed=0):
    """One lap and `more` metres, one car. Returns a dictionary of arrays, one row per control step."""
    log = {k: [] for k in ("lidar2d", "imu", "wheels", "truth")}

    def keep(env, obs, action, k):
        for name in ("lidar2d", "imu", "wheels"):
            log[name].append(obs[name][0].cpu().numpy().copy())
        log["truth"].append(core.truth(env)["pose"][0, [0, 1, 3]].cpu().numpy())

    line = json.loads((Path(track or assets) / "centerline.json").read_text())
    length = line["ds"] * len(line["x"])
    result = core.run(Explorer(speed), assets, track=track, cars=1, seconds=(length + more) / speed + 1, on_step=keep, seed=seed)
    print(f"drove {result.cars[0]['distance']:.1f} m, {result.cars[0]['exits']} times off the road")
    return dict({k: np.array(v, np.float32) for k, v in log.items()}, dt=result.meta["dt"], track=str(track or assets))


# ---- small helpers for poses x y yaw
def compose(a, b):
    """Pose b, given in the frame of a, in the frame of a's parent."""
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([a[..., 0] + c * b[..., 0] - s * b[..., 1], a[..., 1] + s * b[..., 0] + c * b[..., 1], a[..., 2] + b[..., 2]], -1)


def between(a, b):
    """Pose b seen from a."""
    c, s, d = np.cos(a[..., 2]), np.sin(a[..., 2]), b - a
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], wrap(d[..., 2])], -1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def place(pose, xy, turn_only=False):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return xy @ np.array([[c, s], [-s, c]]) + (0 if turn_only else pose[:2])


# ---- SLAM
class Keyframe:
    """points (n,2) of a scan in the car frame, and the direction (n,2) at a right angle to the wall there."""
    def __init__(self, scan, mount=0.24, fov=270, far=15.0):
        angle = np.radians(np.linspace(-fov / 2, fov / 2, len(scan)))
        xy = np.stack([mount + scan * np.cos(angle), scan * np.sin(angle)], 1)
        # wall direction: line through a beam before and a beam after, 25 cm apart. Closer ones give a noisy direction (1 cm range noise).
        along, good = np.zeros_like(xy), np.zeros(len(xy), bool)
        for k in (2, 4, 8, 16, 32):
            step = np.roll(xy, -k, 0) - np.roll(xy, k, 0)
            length = np.linalg.norm(step, axis=1)
            new = ~good & (length > 0.25) & (length < 0.6) & (scan < far) & (np.roll(scan, k) < far) & (np.roll(scan, -k) < far)
            new[:k] = new[-k:] = False
            along[new], good = step[new] / length[new, None], good | new
        self.points, self.normals = xy[good], np.stack([-along[good, 1], along[good, 0]], 1)
        self.scan, self.angle, self.mount = scan, angle, mount


class Submap:
    """The points of several keyframes together, in the frame of the poses."""
    def __init__(self, frames, poses):
        self.points = np.vstack([place(p, f.points) for f, p in zip(frames, poses)])
        self.normals = np.vstack([place(p, f.normals, True) for f, p in zip(frames, poses)])
        self.tree = cKDTree(self.points)


def match(frame, submap, guess, spring=(0.05, 0.03, 0.03), steps=15):
    """Point-to-line ICP. spring: how far the result may be from the guess (m, m, rad: forward, left, turn), as a standard deviation.
    Returns the pose and the share of points that lie on a line of the submap."""
    pose = guess.copy()
    stiff = 1 / np.array(spring) ** 2
    for k in range(steps):
        world = place(pose, frame.points)
        gap, i = submap.tree.query(world, distance_upper_bound=0.5 if k < 5 else 0.15)
        ok = np.isfinite(gap)
        ok[ok] = np.abs((submap.normals[i[ok]] * place(pose, frame.normals[ok], True)).sum(1)) > 0.8          # same wall direction
        if ok.sum() < 20:
            return guess, 0.0
        n, p = submap.normals[i[ok]], world[ok]
        error = ((submap.points[i[ok]] - p) * n).sum(1)
        arm = p - pose[:2]
        J = np.c_[n, n[:, 1] * arm[:, 0] - n[:, 0] * arm[:, 1]]                                               # d error / d (x, y, yaw)
        w = 1 / (1 + (error / 0.03) ** 2) / 0.02 ** 2 * min(1, 60 / ok.sum())                                 # 2 cm noise, far points count less
        turn = np.array([[math.cos(guess[2]), math.sin(guess[2]), 0], [-math.sin(guess[2]), math.cos(guess[2]), 0], [0, 0, 1]])
        away = turn @ (guess - pose)
        step = np.linalg.solve(J.T @ (J * w[:, None]) + turn.T @ (stiff[:, None] * turn), J.T @ (w * error) + turn.T @ (stiff * away))
        pose = pose + step
        if np.abs(step).max() < 1e-4:
            break
    return pose, float((np.abs(error) < 0.05).sum() / len(frame.points))


def close_loop(last, start, guess, window=3.0, turn=0.25):
    """last: submap of the last keyframes, seen from the last pose. Search it on the submap of the start: every shift up to `window` m
    (10 cm steps) and every turn up to `turn` rad (1.5 deg steps), then ICP. Returns the last pose and the share of points that fit."""
    field = wallmap.WallMap(start.points, start.points[:1])
    points = last.points[:: max(1, len(last.points) // 150)]
    side = np.arange(-window, window + 0.01, 0.1)
    shift = np.stack(np.meshgrid(side, side), -1).reshape(-1, 2)
    best = -1.0
    for angle in guess[2] + np.arange(-turn, turn + 0.01, 0.025):
        at = place(np.array([0, 0, angle]), points) + guess[:2]
        d = field.distance(torch.tensor(at[None] + shift[:, None], dtype=torch.float32)).numpy()
        score = np.exp(-0.5 * (d / 0.08) ** 2).mean(1)
        if score.max() > best:
            best, found = score.max(), np.r_[guess[:2] + shift[score.argmax()], angle]
    return match(last, start, found, spring=(1.0, 1.0, 1.0), steps=30)


def optimize(poses, steps, loop):
    """Pose graph. steps: relative pose of neighbours (n-1, 3), loop: (i, j, pose of j seen from i). The first pose stays."""
    n, (i, j, seen) = len(poses), loop
    size = np.linalg.norm(steps[:, :2], axis=1)
    sigma = np.stack([0.002 + 0.02 * size, 0.002 + 0.01 * size, 0.001 + 0.01 * size], 1)                      # m, m, rad

    def residual(x):
        p = np.vstack([poses[:1], x.reshape(-1, 3)])
        chain = between(p[:-1], p[1:]) - steps
        end = between(p[i], p[j]) - seen
        chain[:, 2], end[2] = wrap(chain[:, 2]), wrap(end[2])
        return np.r_[(chain / sigma).ravel(), end / (0.02, 0.02, 0.005)]

    pattern = lil_matrix((3 * n, 3 * n), dtype=int)                                                          # which pose enters which equation
    for k in range(n - 1):
        pattern[3 * k:3 * k + 3, 3 * k:3 * k + 6] = 1
    pattern[3 * n - 3:, 3 * i:3 * i + 3] = pattern[3 * n - 3:, 3 * j:3 * j + 3] = 1
    result = least_squares(residual, poses[1:].ravel(), jac_sparsity=pattern[:, 3:], x_scale="jac", method="trf")
    return np.vstack([poses[:1], result.x.reshape(-1, 3)])


def slam(log, spacing=0.25, submap=15):
    """Returns the keyframes, their poses (n,3), the poses before the loop was closed, and the control step of every keyframe."""
    odometry = Odometry()
    sim = type("Sim", (), dict(n=1, dt=float(log["dt"]), device="cpu"))
    odometry.start(sim)
    odometry.restart(torch.tensor([True]), torch.tensor(log["truth"][:1]))                                  # the map starts at the start pose of the car
    path = np.array([odometry.update({k: torch.tensor(log[k][t:t + 1]) for k in ("imu", "wheels")})[0].numpy() for t in range(len(log["imu"]))], float)

    frames, poses, at = [Keyframe(log["lidar2d"][0])], [path[0]], [0]
    scale = 1.0                                                                                              # true way / way of the wheels
    for t in range(1, len(path)):
        step = between(path[at[-1]], path[t])
        if np.hypot(*step[:2]) < spacing and abs(step[2]) < 0.2:
            continue
        frame = Keyframe(log["lidar2d"][t])
        pose, _ = match(frame, Submap(frames[-submap:], poses[-submap:]), compose(poses[-1], step * (scale, scale, 1)))
        if step[0] > 0.1:
            scale = np.clip(scale + 0.07 * (between(poses[-1], pose)[0] / step[0] - scale), 0.95, 1.05)
        frames.append(frame), poses.append(pose), at.append(t)
    poses = np.array(poses)

    start = Submap(frames[:submap], poses[:submap])
    last = Submap(frames[-submap:], between(poses[-1], poses[-submap:]))
    seen, share = close_loop(last, start, poses[-1])
    gap = between(poses[-1], seen)
    print(f"{len(frames)} keyframes, wheel scale {scale:.3f}. Loop: {share:.0%} of the last submap fits the start, "
          f"the lap was open by {np.hypot(*gap[:2]):.2f} m, {math.degrees(abs(gap[2])):.1f} deg")
    if share < 0.6:
        print("no loop found: the map keeps its drift")
        return frames, poses, poses, np.array(at)
    closed = optimize(poses, between(poses[:-1], poses[1:]), (0, len(poses) - 1, between(poses[0], seen)))
    return frames, closed, poses, np.array(at)


def draw_map(frames, poses, cell=0.05, far=12.0):
    """Occupancy grid from all keyframes: (occupied, free, origin), row 0 = lowest y."""
    ends = [place(p, f.points) for f, p in zip(frames, poses)]
    low = np.floor((np.vstack(ends).min(0) - 0.5) / cell) * cell
    size = np.ceil((np.vstack(ends).max(0) + 0.5 - low) / cell).astype(int)
    hits, passes = np.zeros(size), np.zeros(size)
    grid = lambda xy: tuple(np.clip(((xy - low) / cell).astype(int), 0, size - 1).T)
    for f, p in zip(frames, poses):
        here = f.scan < far
        lidar = place(p, np.array([[f.mount, 0.0]]))[0]
        yaw, r = f.angle[here] + p[2], f.scan[here]
        beam = np.stack([np.cos(yaw), np.sin(yaw)], 1)
        way = np.arange(0, far, cell / 2)
        i, k = np.nonzero(way[None] < r[:, None] - cell)
        through = np.zeros(size, bool)
        through[grid(lidar + beam[i] * way[k, None])] = True
        passes += through
        np.add.at(hits, grid(lidar + beam * r[:, None]), 1)
    occupied = (hits >= 2) & (hits > 0.3 * passes)
    return occupied.T, ((passes > 0) & ~occupied).T, low


# ---- comparison with the truth
def rigid_fit(a, b):
    """The pose (x, y, yaw) that moves the points a (n,2) best onto b."""
    p, q = a - a.mean(0), b - b.mean(0)
    yaw = math.atan2((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum(), (p * q).sum())
    return np.r_[b.mean(0) - place(np.array([0, 0, yaw]), a.mean(0)), yaw]


def map_error(occupied, origin, track, cell=0.05, fit=np.zeros(3)):
    """Distance [m] of every occupied cell to the nearest true wall."""
    cells = place(fit, (np.argwhere(occupied)[:, ::-1] + 0.5) * cell + origin)
    walls = np.vstack(wallmap.road_edges(track)[0])
    return cKDTree(walls).query(cells)[0], cells


def picture(path, cells, error, closed, before, truth, track):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for edge, label in zip(wallmap.road_edges(track)[0], ("true walls", None)):
        ax.plot(*edge.T, color="0.75", lw=3, zorder=0, label=label)
    h = ax.scatter(*cells.T, c=error * 100, s=3, cmap="viridis", vmin=0, vmax=max(5, np.percentile(error, 95) * 100))
    fig.colorbar(h, label="map error [cm]", shrink=0.7)
    ax.plot(*truth[:, :2].T, color="black", lw=1, label="true path")
    ax.plot(*before[:, :2].T, color="tab:orange", lw=1.2, label="before loop closure")
    ax.plot(*closed[:, :2].T, color="tab:blue", lw=1.2, ls="--", label="after loop closure")
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_map(log, out, cell=0.05):
    """SLAM on a log, writes map.yaml, map.png and slam.png, returns numbers for the report."""
    frames, poses, before, at = slam(log)
    occupied, free, origin = draw_map(frames, poses, cell)
    yaml = wallmap.write_ros(out, occupied, free, cell, origin)
    truth = log["truth"][at].astype(float)
    off = lambda p, fit=np.zeros(3): np.linalg.norm(place(fit, p[:, :2]) - truth[:, :2], axis=1)
    fit = rigid_fit(poses[:, :2], truth[:, :2])
    error, cells = map_error(occupied, origin, str(log["track"]), cell)
    fitted, _ = map_error(occupied, origin, str(log["track"]), cell, fit)
    picture(Path(out) / "slam.png", cells, error, poses, before, truth, str(log["track"]))
    row = lambda e, o: dict(wall_median=float(np.median(e)), wall_95=float(np.percentile(e, 95)), path_median=float(np.median(o)), path_max=float(o.max()))
    return dict(map=str(yaml), fit=fit.tolist(), as_made=row(error, off(poses)), moved=row(fitted, off(poses, fit)), path_max_open=float(off(before).max()))


def report(r):
    for name, text in (("as_made", "in the frame of the start pose"), ("moved", f"after moving the whole map ({np.hypot(*r['fit'][:2]):.2f} m, {math.degrees(r['fit'][2]):.2f} deg)")):
        e = {k: 100 * v for k, v in r[name].items()}
        print(f"{text}: walls median {e['wall_median']:.1f} cm, 95 % {e['wall_95']:.1f} cm; path of the car median {e['path_median']:.1f} cm, max {e['path_max']:.1f} cm")
    print(f"path before the loop closure: max {100 * r['path_max_open']:.1f} cm")
    print(r["map"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="what", required=True)
    d = sub.add_parser("drive")
    d.add_argument("assets")
    d.add_argument("log")
    d.add_argument("--track")
    d.add_argument("--speed", type=float, default=1.0)
    m = sub.add_parser("map")
    m.add_argument("log")
    m.add_argument("out")
    a = a.parse_args()
    if a.what == "drive":
        np.savez_compressed(a.log, **record(a.assets, a.track, a.speed))
    else:
        report(make_map(dict(np.load(a.log)), a.out))
