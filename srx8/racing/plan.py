"""Race line and speed profile for a track folder, from the track file and the measured limits of the car.

    python -m racing.plan ASSETS [--track FOLDER] [--picture line.png] [--out raceline.json]
    python -m racing.plan limits ASSETS                measure cornering, launch and braking on a flat plane (LIMITS below)

How it works
1. The line is a sideways offset from the centre line, one value every 0.4 m, joined by a smooth curve.
2. Speed: at every point the largest speed that tyres and steering allow, then one pass forward (motor) and one backward (brakes).
   Everything is computed with 3D vectors, so banks, slopes, crests and dips are included: a banked corner carries more speed,
   a crest takes load off the tyres, a slope helps or hurts the brakes.
3. Several lines between "least curvature" and "shortest way" are computed, and the one with the shortest lap time is kept.

In Python:  line = plan.load(track_folder)   arrays with one value every 5 cm:
    x y z yaw      position and direction           kappa   curvature [1/m, left positive]       v a     speed [m/s], acceleration [m/s2]
    offset         from the centre line [m]         center_s  place on the centre line [m]
    push           sideways force of the bank that the tyres must hold [m/s2, left positive]     load    weight on the wheels, 1 = flat road
Results are kept in ~/.cache/ur_sim_raceline, one file per track content and setting.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")               # small matrices: more threads make this slower

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racing.tracks import frames, smooth  # noqa: E402

G = 9.81
CACHE = Path.home() / ".cache" / "ur_sim_raceline"

# Measured with "python -m racing.plan limits ASSETS". This car runs out of steering before it runs out of grip:
# at full lock it drives a curvature of 0.86 1/m when slow, but only 0.44 1/m at 4 m/s.
LIMITS = dict(
    lock_curvature=[0.12, 0.17, 0.24, 0.37, 0.45, 0.54, 0.63, 0.71, 0.78, 0.87],     # 1/m at full lock, fast to slow
    lock_lateral=[9.0, 8.8, 8.5, 7.8, 7.2, 6.2, 4.9, 3.5, 2.0, 0.3],                 # m/s2 at the same moments
    accel=7.0, brake=8.0)                                                            # m/s2 on a straight, flat road


# ---- speed profile
def geometry(track, offset):
    """3D line for sideways offsets (B, N) [m, left positive]: tangent, curvature vector and step length at every point."""
    p = track["p"] + offset[..., None] * track["left"]
    ahead, back = np.roll(p, -1, 1) - p, p - np.roll(p, 1, 1)
    d1, d0 = np.linalg.norm(ahead, axis=2), np.linalg.norm(back, axis=2)
    bend = 2 * (ahead / d1[..., None] - back / d0[..., None]) / (d1 + d0)[..., None]         # second derivative by arc length
    tangent = ahead + back
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True)
    left = np.cross(track["up"], tangent)
    return dict(p=p, ds=d1, tangent=tangent, side=(bend * left).sum(2), rise=(bend * track["up"]).sum(2),
                g_side=G * left[..., 2], g_down=G * track["up"][:, 2], g_along=G * tangent[..., 2])


def speeds(geo, limits, safety, top_speed):
    """Fastest speed (B, N) along the line, and the lap time (B)."""
    lateral = safety * np.interp(np.abs(geo["side"]), limits["lock_curvature"], limits["lock_lateral"])
    mu = np.maximum(lateral, 0.15) / G                                                       # usable sideways force / load
    # tyres: |v2 * side + g_side| <= mu * (v2 * rise + g_down), solved for v2 = speed squared
    v2 = np.full_like(mu, top_speed ** 2)
    for sign in (1, -1):
        slope = sign * geo["side"] - mu * geo["rise"]
        room = mu * geo["g_down"] - sign * geo["g_side"]
        v2 = np.where(slope > 1e-6, np.minimum(v2, room / np.maximum(slope, 1e-6)), v2)
    light = geo["rise"] < -1e-6                                                              # crest: keep 40 % of the weight on the wheels
    v2 = np.where(light, np.minimum(v2, 0.6 * geo["g_down"] / np.maximum(-geo["rise"], 1e-6)), v2)
    v2 = np.maximum(v2, 0.25)

    def rest(i):
        """Share of the grip that is left for driving or braking at point i (friction ellipse)."""
        load = np.maximum(v2[:, i] * geo["rise"][:, i] + geo["g_down"][i], 0.1)
        used = (v2[:, i] * geo["side"][:, i] + geo["g_side"][:, i]) / (mu[:, i] * load)
        return np.sqrt(np.maximum(1 - used ** 2, 0.01)) * np.minimum(load / G, 1)

    n = v2.shape[1]
    for i in range(-n // 2, n):                                                              # forward: the motor. Starts early because the lap is closed
        a = safety * limits["accel"] * rest(i) - geo["g_along"][:, i]
        j = (i + 1) % n
        v2[:, j] = np.minimum(v2[:, j], np.maximum(v2[:, i] + 2 * geo["ds"][:, i] * a, 0.25))
    for i in range(n + n // 2, 0, -1):                                                       # backward: the brakes
        j, k = i % n, (i - 1) % n
        a = safety * limits["brake"] * rest(j) + geo["g_along"][:, j]
        v2[:, k] = np.minimum(v2[:, k], np.maximum(v2[:, j] + 2 * geo["ds"][:, k] * a, 0.25))
    v = np.sqrt(v2)
    return v, (2 * geo["ds"] / (v + np.roll(v, -1, 1))).sum(1)


# ---- line
def read_track(folder, step=0.1):
    """Centre line every 10 cm with the left and up direction of the road surface. Slightly smoothed, as the suspension does."""
    c = json.loads((Path(folder) / "centerline.json").read_text())
    n = len(c["x"])
    pick = np.round(np.linspace(0, n, int(round(n * c["ds"] / step)), endpoint=False)).astype(int)
    p, R = np.stack([c["x"], c["y"], c["z"]], 1), frames(c)
    s = lambda a: smooth(a, 0.12 / c["ds"])[pick]
    return dict(p=s(p), left=s(R[:, :, 1]), up=s(R[:, :, 2]), s=pick * c["ds"], step=n * c["ds"] / len(pick), width=c["width"], length=n * c["ds"])


def race_line(track, limits=LIMITS, safety=0.85, margin=0.25, top_speed=8.0):
    """Offset (N) from the centre line. margin: distance that the rear axle centre keeps from the road edge [m]."""
    n, m = len(track["p"]), 8 * int(round(track["length"] / 3.2))                             # points, knots (one every 0.4 m)
    away = np.abs((np.arange(n)[:, None] * m / n - np.arange(m) + m / 2) % m - m / 2)        # distance of every point from every knot, in knots
    base = np.where(away < 1, 2 / 3 - away ** 2 + away ** 3 / 2, np.maximum(2 - away, 0) ** 3 / 6)      # cubic B-spline: offset = base @ x
    room = track["width"] / 2 - margin
    best_lap, best, x = np.inf, None, np.zeros(m)
    for tension in (0.0, 0.03, 0.06, 0.1, 0.17, 0.3):                                        # 0 = least curvature, larger = shorter way
        def cost(batch):
            geo = geometry(track, batch @ base.T)
            return np.concatenate([geo["side"], tension ** 0.5 * geo["ds"] / track["step"]], 1)

        def slope(x, h=1e-4):
            """Derivative of cost by every knot value. A knot only moves the line near it, so every eighth knot can be tried in the same call."""
            group = np.arange(m) % 8
            y = cost(np.vstack([x, x + h * (group == np.arange(8)[:, None])]))
            return ((y[1:] - y[0]) / h)[group].T * np.tile(away < 4, (2, 1))

        x = least_squares(lambda x: cost(x[None])[0], x * 0.99, jac=slope, bounds=(-room, room), max_nfev=20).x
        lap = speeds(geometry(track, (base @ x)[None]), limits, safety, top_speed)[1][0]
        if lap < best_lap:
            best_lap, best = lap, base @ x
    return best


def make(folder, limits=LIMITS, safety=0.85, margin=0.25, top_speed=8.0, step=0.05):
    """The whole plan as a dictionary of lists, one entry every 5 cm along the line. The line is closed."""
    track = read_track(folder)
    offset = race_line(track, limits, safety, margin, top_speed)
    geo = geometry(track, offset[None])
    v, lap = speeds(geo, limits, safety, top_speed)
    s = np.r_[0, np.cumsum(geo["ds"][0])]
    n = int(round(s[-1] / step))
    at = np.arange(n) * s[-1] / n
    line = lambda a: CubicSpline(s, np.concatenate([a, a[:1]]), bc_type="periodic")
    xyz, d = line(geo["p"][0])(at), line(geo["p"][0])(at, 1)
    speed = np.interp(at, s, np.r_[v[0], v[0, 0]])
    push = geo["g_side"][0]                                                                 # sideways pull of gravity on a bank
    load = (v[0] ** 2 * geo["rise"][0] + geo["g_down"]) / G                                  # weight on the wheels, 1 = flat road
    out = dict(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], yaw=np.arctan2(d[:, 1], d[:, 0]), kappa=line(geo["side"][0])(at), v=speed,
               a=np.gradient(np.r_[speed[-1], speed, speed[0]] ** 2 / 2, s[-1] / n)[1:-1], offset=line(offset)(at), push=line(push)(at), load=line(load)(at),
               center_s=np.interp(at, s, np.r_[track["s"], track["length"]]))
    return dict(ds=s[-1] / n, length=s[-1], lap_time=float(lap[0]), safety=safety, margin=margin, top_speed=top_speed, width=track["width"],
                **{k: np.round(a, 5).tolist() for k, a in out.items()})


def load(folder, **settings):
    """make(), but computed only once for the same track content and settings. Lists come back as numpy arrays."""
    text = (Path(folder) / "centerline.json").read_bytes() + Path(__file__).read_bytes() + json.dumps(settings, sort_keys=True).encode()
    file = CACHE / hashlib.sha256(text).hexdigest()[:16] / "raceline.json"
    if not file.exists():                                    # in its own process, because numpy fixes its number of threads when it starts
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(f".{os.getpid()}")
        code = "import sys, json; sys.path.insert(0, sys.argv[1]); from racing import plan; open(sys.argv[4], 'w').write(json.dumps(plan.make(sys.argv[2], **json.loads(sys.argv[3]))))"
        subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve().parents[1]), str(folder), json.dumps(settings), str(part)],
                       check=True, env=dict(os.environ, OMP_NUM_THREADS="4"))
        try:
            os.replace(part, file)                           # complete files only, also when two programs plan the same track
        except PermissionError:                              # Windows: the other program was faster and its file is being read. It holds the same plan
            if not file.exists():
                raise
            part.unlink()
    return {k: np.array(v) if isinstance(v, list) else v for k, v in json.loads(file.read_text()).items()}


# ---- limits of the car
def measure(assets):
    """Drive on an endless flat plane: full lock while the speed rises slowly, then launch and brake."""
    import model as world
    from physics import CpuPhysics
    m = world.build(assets, "flat", car_visual=False)

    def drive(commands):
        """commands (T, 2) [steer rad, speed m/s] at 20 Hz -> forward speed and yaw rate (T)."""
        car = CpuPhysics(m, assets, 1, 25, threads=1)
        car.reset(0, np.array([0, 0, 0, 1, 0, 0, 0]))
        out = []
        for c in commands:
            car.cmd[:] = c
            car.step()
            w, x, y, z = car.qpos[0, 3:]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            out.append((car.qvel[0, 0] * np.cos(yaw) + car.qvel[0, 1] * np.sin(yaw), car.qvel[0, 5]))
        car.close()
        return np.array(out, float).T

    lock = json.loads((Path(assets) / "params.json").read_text())["max_delta"]
    ramp = np.linspace(0.6, 9, 1000)
    v, yaw_rate = drive(np.stack([np.full(1000, lock), ramp], 1))
    pick = [np.argmax(v > t) for t in (8.8, 7.1, 5.9, 4.6, 4.0, 3.4, 2.8, 2.2, 1.6, 0.6)]
    v2, _ = drive(np.stack([np.zeros(120), np.where(np.arange(120) < 60, 8.0, 0.0)], 1))
    time_between = lambda a, b, u: abs(np.argmax(u > a) - np.argmax(u > b)) * 0.05
    launch, stop = v2[:60], v2[60:][::-1]
    return dict(lock_curvature=(yaw_rate / v)[pick].round(3).tolist(), lock_lateral=(yaw_rate * v)[pick].round(2).tolist(),
                accel=round(4.0 / time_between(1.5, 5.5, launch), 2), brake=round(4.0 / time_between(1.5, 5.5, stop), 2))


def picture(folder, line, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    track = read_track(folder)
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 9), height_ratios=(3, 1))
    for side in (1, -1):
        edge = track["p"] + side * track["width"] / 2 * track["left"]
        a.plot(*np.vstack([edge, edge[:1]])[:, :2].T, color="0.55", lw=1)
    dots = a.scatter(line["x"], line["y"], c=line["v"], s=6, cmap="viridis")
    fig.colorbar(dots, label="speed [m/s]", shrink=0.8)
    a.annotate("start", (line["x"][0], line["y"][0]), (line["x"][20], line["y"][20] + 0.6), arrowprops=dict(arrowstyle="->"))
    a.set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=f"planned lap {line['lap_time']:.2f} s, {line['length']:.1f} m, safety {line['safety']}")
    s = np.arange(len(line["v"])) * line["ds"]
    b.plot(s, line["v"], label="speed [m/s]")
    b.plot(s, 10 * line["z"], color="0.6", lw=1, label="height [dm]")
    b.set(xlabel="distance along the race line [m]", xlim=(0, s[-1]))
    b.legend()
    fig.tight_layout()
    fig.savefig(file, dpi=110)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("words", nargs="+", metavar="[limits] ASSETS")
    a.add_argument("--track", help="track folder, default the one in ASSETS")
    a.add_argument("--picture", type=Path)
    a.add_argument("--out", type=Path, help="also write the plan to this file")
    a.add_argument("--safety", type=float, default=0.85, help="share of the measured limits that is used")
    a.add_argument("--margin", type=float, default=0.25, help="distance of the rear axle centre from the road edge [m]")
    a = a.parse_args()
    if a.words[0] == "limits":
        for name, value in measure(a.words[1]).items():
            print(f"{name:15s} {value}     in use: {LIMITS[name]}")
    else:
        folder = a.track or a.words[0]
        line = load(folder, safety=a.safety, margin=a.margin)
        print(f"planned lap {line['lap_time']:.2f} s, {line['length']:.1f} m, speed {line['v'].min():.2f} to {line['v'].max():.2f} m/s")
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in line.items()}))
        if a.picture:
            a.picture.parent.mkdir(parents=True, exist_ok=True)
            picture(folder, line, a.picture)
