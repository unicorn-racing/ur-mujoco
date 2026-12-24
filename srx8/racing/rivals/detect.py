"""Find the other cars in the 2D LiDAR and follow them with a Kalman filter: position, speed, heading.

    python -m racing.rivals.detect ASSETS [--track FOLDER] [--pose-error]      detection rate, false alarms and errors against distance

Every rival carries a box of 10 x 18 cm that the LiDAR sees (race.py). Two ways to find it:

    with a map      needs the map of the track and our own pose. Every LiDAR point is placed on the map. A point inside the road,
                    clear of the walls and above the ground, belongs to another car. In this file the own pose is the TRUE pose of the
                    simulator (a driver that uses it has truth = True). A localization can be put there instead: see `own_pose`.
    without a map   only LiDAR, wheel speeds and IMU. A short piece of the scan that stands in front of what is on both sides of it is
                    taken for a car. Positions are relative to our own car.

Neighbouring points are joined to groups, one group = one car. The Kalman filter keeps position and velocity (constant velocity
model) and drops groups that show up only once. With a map it works in track coordinates (s, lateral), without in the plane.
"""
import argparse
import math

import numpy as np
import torch

from racing import tracks
from racing.rivals.road import Road

BOX = (0.05, 0.09)                          # half length and half width of the box on every rival, m


# ---- one scan -> groups of points
def groups(points, distance, use, spread=0.15, largest=0.6):
    """Join neighbouring beams with use = True to groups (lists of beam numbers). Up to two missing beams inside a group are fine."""
    out, last = [], None
    for i in np.flatnonzero(use):
        if last is not None and i - last <= 3 and np.linalg.norm(points[i] - points[last]) < spread + 0.03 * distance[i]:
            out[-1].append(i)
        else:
            out.append([i])
        last = i
    good = []
    for g in out:
        size = np.linalg.norm(np.ptp(points[g], axis=0))
        enough = 3 if distance[g].min() < 3 else 2                                    # far cars are hit by only a few beams
        if len(g) >= enough and size < largest:
            good.append(g)
    return good


def box_centre(points, sensor, heading):
    """Centre of the box from the points on its visible sides (M, 2). The box is assumed to point along `heading`.
    The mean of the points lies between the visible faces; each face counts with the angle under which it is seen."""
    mean = points.mean(0)
    view = mean - sensor
    view = view / max(np.linalg.norm(view), 1e-6)
    front = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-front[1], front[0]])
    a, b = view @ front, view @ left
    weight_end, weight_side = BOX[1] * abs(a), BOX[0] * abs(b)
    shift = (weight_end * np.sign(a) * BOX[0] * front + weight_side * np.sign(b) * BOX[1] * left) / (weight_end + weight_side)
    return mean + shift


class MapFinder:
    """Rivals as (s, lateral) from one scan, the map and our own pose."""

    def __init__(self, line, spec, reach=9.0, wall=0.05, wall_per_metre=0.0):
        """reach: ignore everything further away [m]. wall: distance to the wall below which a point counts as wall, at 0 m and per metre
        of distance (make the second one larger when the own pose is not exact: 1 degree is 0.017 m per metre)."""
        self.every = 5                                                                # centre-line point every 10 cm
        self.p = line.p[::self.every]
        self.frame = tracks.frames(dict(yaw=line.yaw, pitch=line.pitch, bank=line.bank))[::self.every]
        self.yaw, self.step, self.half, self.length = line.yaw[::self.every], line.ds * self.every, line.width / 2, line.n * line.ds
        self.reach, self.wall, self.wall_per_metre = reach, wall, wall_per_metre
        self.mount = np.array(spec["xyz"], float)
        angle = np.radians(np.linspace(-spec["fov"] / 2, spec["fov"] / 2, spec["columns"]))
        self.beams = np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)

    def find(self, scan, pose, s):
        """pose: x y z yaw pitch roll of our car, s: our place on the centre line. Returns [(s, lateral, distance), ...]."""
        cy, sy, cp, sp, cr, sr = [f(v) for v in pose[3:] for f in (math.cos, math.sin)]
        R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        sensor = pose[:3] + R @ self.mount
        world = sensor + scan[:, None] * (self.beams @ R.T)
        # nearest centre-line point of every LiDAR point, only along the road near us (the road may cross itself)
        reach = int(self.reach / self.step) + 5
        near = (int(round(s / self.step)) + np.arange(-reach, reach + 1)) % len(self.p)
        i = near[((world[:, None] - self.p[near][None]) ** 2).sum(-1).argmin(1)]
        local = np.einsum("nij,ni->nj", self.frame[i], world - self.p[i])               # forward, left, up from the road surface
        inside = np.abs(local[:, 1]) < self.half - self.wall - self.wall_per_metre * scan
        car = (scan < self.reach) & inside & (local[:, 2] > 0.06) & (local[:, 2] < 0.35)
        out = []
        for g in groups(world, scan, car):
            middle = i[g[len(g) // 2]]
            centre = box_centre(world[g, :2], sensor[:2], self.yaw[middle])
            j = near[((centre - self.p[near, :2]) ** 2).sum(-1).argmin()]
            along, left = centre - self.p[j, :2], self.yaw[j]
            out.append((j * self.step + along @ [math.cos(left), math.sin(left)], along @ [-math.sin(left), math.cos(left)], scan[g].min()))
        return out


class FreeFinder:
    """Rivals as (x, y) in the frame of our car from one scan, nothing else known."""

    def __init__(self, spec, reach=6.0, step=0.3):
        """step: how much further away the background on both sides of a car must be [m]."""
        self.reach, self.step, self.far = reach, step, spec["max"]
        self.mount = np.array(spec["xyz"][:2], float)
        angle = np.radians(np.linspace(-spec["fov"] / 2, spec["fov"] / 2, spec["columns"]))
        self.beams = np.stack([np.cos(angle), np.sin(angle)], 1)

    def find(self, scan, heading=0.0):
        scan = scan.copy()
        lost = np.flatnonzero(scan > self.far - 0.1)                                  # single beams without echo: take the neighbour
        scan[lost] = np.minimum(scan[np.maximum(lost - 1, 0)], scan[np.minimum(lost + 1, len(scan) - 1)])
        points = self.mount + scan[:, None] * self.beams
        cut = np.flatnonzero(np.abs(np.diff(scan)) > 0.12 + 0.03 * np.minimum(scan[1:], scan[:-1])) + 1
        out = []
        for a, b in zip(cut[:-1], cut[1:]):                                           # pieces between two jumps
            near = scan[a:b].min()
            if near > self.reach or b - a < (3 if near < 3 else 2):
                continue
            size = np.linalg.norm(points[b - 1] - points[a])
            if 0.05 < size < 0.5 and scan[a - 1] > scan[a] + self.step and scan[b] > scan[b - 1] + self.step:
                out.append((*box_centre(points[a:b], self.mount, heading), near))
        return out


# ---- groups over time -> cars with position and velocity
class Track:
    def __init__(self, z, velocity, spread):
        self.x = np.array([*z, *velocity], float)                                     # position 2, velocity 2
        self.P = np.diag([spread[0] ** 2, spread[1] ** 2, 3.0 ** 2, 1.0 ** 2])
        self.hits, self.missed = 1, 0


class Tracker:
    """Kalman filter per car, constant velocity. accel: how hard the rivals speed up and swerve [m/s2] in the two directions."""

    def __init__(self, dt, accel=(3.0, 2.0), gate=0.6, confirm=3, forget=0.5):
        self.dt, self.gate, self.confirm, self.forget = dt, gate, confirm, int(forget / dt)
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]]) * np.array(accel)
        self.Q = G @ G.T
        self.cars = []

    def update(self, found, first_velocity=(0.0, 0.0), difference=lambda a, b: a - b):
        """found: [(u, v, distance), ...]. difference(a, b) = a - b, for coordinates that wrap round the lap. Returns the confirmed cars."""
        for c in self.cars:
            c.x, c.P = self.F @ c.x, self.F @ c.P @ self.F.T + self.Q
        left = list(found)
        for c in sorted(self.cars, key=lambda c: -c.hits):                            # old cars choose first
            miss = [np.linalg.norm(difference(np.array(z[:2]), c.x[:2])) for z in left]
            limit = self.gate if c.hits > 1 else 2 * self.gate                         # the speed of a new car is only a guess
            if miss and min(miss) < limit:
                z = left.pop(int(np.argmin(miss)))
                noise = 0.02 + 0.005 * z[2]
                S = c.P[:2, :2] + np.eye(2) * noise ** 2
                gain = c.P[:, :2] @ np.linalg.inv(S)
                c.x = c.x + gain @ difference(np.array(z[:2]), c.x[:2])
                c.P = c.P - gain @ c.P[:2]
                c.hits, c.missed = c.hits + 1, 0
            else:
                c.missed += 1
        self.cars = [c for c in self.cars if c.missed <= (self.forget if c.hits >= self.confirm else 1)]
        self.cars += [Track(z[:2], first_velocity, (0.05, 0.05)) for z in left]
        return [c for c in self.cars if c.hits >= self.confirm]


class RivalSensor:
    """For drivers: LiDAR + map + own pose -> the same table as obs["rivals"] of the simulator: (N, most, 7) x y z yaw speed progress lateral.
    Rows without a car are NaN. obs needs lidar2d, pose, s, progress and velocity."""

    def __init__(self, sim, most=2, own_pose=None, **finder):
        """own_pose(obs) -> pose (N, 6), s (N): put a localization here. Default: the TRUE pose of the simulator."""
        self.sim, self.most, self.road = sim, most, Road(sim.line)
        self.own_pose = own_pose or (lambda obs: (obs["pose"], obs["s"]))
        self.finder = MapFinder(sim.line, sim.specs["lidar2d"], **finder)
        self.trackers = [Tracker(sim.dt) for _ in range(sim.n)]
        self.found = [[] for _ in range(sim.n)]                                       # raw groups of the last scan

    def restart(self, cars):
        for i in torch.nonzero(cars)[:, 0].tolist():
            self.trackers[i].cars = []

    def difference(self, a, b):
        L = self.road.length
        d = a - b
        d[0] = (d[0] + L / 2) % L - L / 2
        return d

    def rivals(self, obs):
        pose, s = (v.cpu().numpy().astype(float) for v in self.own_pose(obs))
        scan, own_speed = obs["lidar2d"].cpu().numpy(), obs["velocity"][:, 0].cpu().numpy()
        table = np.full((self.sim.n, self.most, 4), np.nan)                          # s, lateral and their speeds
        for i in range(self.sim.n):
            self.found[i] = self.finder.find(scan[i], pose[i], s[i])
            cars = self.trackers[i].update(self.found[i], (own_speed[i], 0.0), self.difference)
            cars.sort(key=lambda c: abs(self.difference(c.x[:2].copy(), np.array([s[i], 0.0]))[0]))    # nearest first
            for k, c in enumerate(cars[:self.most]):
                table[i, k] = c.x
        t = torch.tensor(table, dtype=torch.float32)
        there = t[..., 0].isfinite()
        place = torch.nan_to_num(t[..., 0])
        j = self.road.index(place)
        along, side = t[..., 2] * (1 - self.road.curvature[j] * t[..., 1]), t[..., 3]
        xy = self.road.to_xy(place, t[..., 1])
        progress = obs["progress"].cpu()[:, None] + self.road.ahead(torch.tensor(s, dtype=torch.float32)[:, None], place)
        yaw = self.road.yaw[j] + torch.atan2(side, along.clamp(min=0.5))
        out = torch.stack([xy[..., 0], xy[..., 1], self.road.p[j, 2], yaw, torch.hypot(along, side), progress, t[..., 1]], -1)
        out[~there] = float("nan")
        return out.to(self.sim.device)


class FreeSensor:
    """LiDAR + wheel speeds + IMU, no map and no pose. rivals(obs) -> per car a list of (x, y, vx, vy) seen from our car
    (velocity over ground, turned into our frame). Our own motion comes from wheel speeds and yaw rate; its drift does not matter here."""

    def __init__(self, sim, **finder):
        self.sim, self.finder = sim, FreeFinder(sim.specs["lidar2d"], **finder)
        self.trackers = [Tracker(sim.dt, accel=(5.0, 5.0)) for _ in range(sim.n)]
        self.pose = np.zeros((sim.n, 3))                                             # x y yaw since the start, dead reckoning
        self.found = [[] for _ in range(sim.n)]

    def restart(self, cars):
        for i in torch.nonzero(cars)[:, 0].tolist():
            self.trackers[i].cars, self.pose[i] = [], 0

    def rivals(self, obs):
        scan, speed, turn = obs["lidar2d"].cpu().numpy(), obs["wheels"].cpu().numpy().mean(1), obs["imu"].cpu().numpy()[:, 5]
        out = []
        for i in range(self.sim.n):
            x, y, yaw = self.pose[i]
            middle = yaw + turn[i] * self.sim.dt / 2
            x, y, yaw = x + speed[i] * self.sim.dt * math.cos(middle), y + speed[i] * self.sim.dt * math.sin(middle), yaw + turn[i] * self.sim.dt
            self.pose[i] = x, y, yaw
            R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            self.found[i] = self.finder.find(scan[i])
            plane = [(*(R @ f[:2] + [x, y]), f[2]) for f in self.found[i]]
            cars = self.trackers[i].update(plane, R[:, 0] * speed[i])
            out.append([(*(R.T @ (c.x[:2] - [x, y])), *(R.T @ c.x[2:])) for c in cars])
        return out


# ---- how good is it?
def evaluate(assets, track=None, races=24, seconds=20, pose_error=False, physics="auto"):
    """Our car drives behind (sometimes past) bots at many distances. Rows per method and distance."""
    from racing import core
    from racing.drivers import bot, follow
    frames = []

    class Observer(follow.Driver):
        sensors, scene = ("lidar2d", "imu", "wheels"), "track_wall"

        def start(self, sim):
            super().start(sim)
            self.random, self.drift = np.random.default_rng(0), np.zeros((sim.n, 3))
            wide = dict(wall=0.09, wall_per_metre=0.02) if pose_error else {}
            self.with_map, self.free = RivalSensor(sim, own_pose=self.wrong if pose_error else None, **wide), FreeSensor(sim)
            self.age = np.zeros(sim.n)

        def wrong(self, obs):
            """The true pose with a slowly changing error, about 3 cm and 1 degree, like a localization."""
            self.drift = 0.95 * self.drift + math.sqrt(1 - 0.95 ** 2) * self.random.normal(0, (0.03, 0.03, math.radians(1)), (self.sim.n, 3))
            pose = obs["pose"].clone()
            pose[:, [0, 1, 3]] += torch.tensor(self.drift, dtype=pose.dtype, device=pose.device)
            return pose, obs["s"]

        def restart(self, cars):
            self.with_map.restart(cars)
            self.free.restart(cars)
            self.age[cars.cpu().numpy()] = 0

        def act(self, obs):
            a, b = self.with_map.rivals(obs).cpu().numpy(), self.free.rivals(obs)
            self.age += 1
            pose, truth, scan = obs["pose"].cpu().numpy(), obs["rivals"].cpu().numpy()[:, 0], obs["lidar2d"].cpu().numpy()
            for i in range(self.sim.n):
                yaw = pose[i, 3]
                R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
                there = R.T @ (truth[i, :2] - pose[i, :2])
                fov = np.radians(np.linspace(-135, 135, 361))
                points = [0.24, 0] + scan[i][:, None] * np.stack([np.cos(fov), np.sin(fov)], 1)
                d = points - there
                turn = truth[i, 3] - yaw
                local = np.stack([d @ [math.cos(turn), math.sin(turn)], d @ [-math.sin(turn), math.cos(turn)]], 1)
                beams = int((np.abs(local) < np.array(BOX) + 0.03).all(1).sum())       # beams that really hit the box
                if abs(truth[i, 2] - pose[i, 2]) > 0.4:
                    beams = 0                                                         # the other car is on the bridge
                v = truth[i, 4] * np.array([math.cos(turn), math.sin(turn)])
                raw_a = [R.T @ (self.with_map.road.to_xy(torch.tensor(f[0]), torch.tensor(f[1], dtype=torch.float32)).numpy() - pose[i, :2]) for f in self.with_map.found[i]]
                raw_b = [np.array(f[:2]) for f in self.free.found[i]]
                cars_a = [(R.T @ (c[:2] - pose[i, :2]), c[4] * np.array([math.cos(c[3] - yaw), math.sin(c[3] - yaw)])) for c in a[i] if np.isfinite(c[0])]
                cars_b = [(np.array(c[:2]), np.array(c[2:])) for c in b[i]]
                if self.age[i] > 20:
                    frames.append((there, v, beams, {"with map": (raw_a, cars_a), "without map": (raw_b, cars_b)}))
            return super().act(obs)

    for speed, gap in ((2.0, 1.0), (3.0, 3.0), (3.5, 6.0)):
        core.run([bot.Driver(speed, style="weave"), Observer(speed=speed + 0.5, time_gap=0.3 * gap)], assets, track=track, cars=2 * (races // 3), seconds=seconds, log=False, grid_gap=gap, physics=physics)
    rows = []
    for method in ("with map", "without map"):
        for low, high in ((0, 1), (1, 2), (2, 3), (3, 4.5), (4.5, 6), (6, 9)):
            here = [f for f in frames if low <= np.linalg.norm(f[0]) < high]
            seen = [f for f in here if f[2] >= 2]
            close = lambda cars, there, within: [c for c in cars if np.linalg.norm(c - there) < within]
            hit = [f for f in seen if close(f[3][method][0], f[0], 0.35)]
            tracked = [(min(f[3][method][1], key=lambda c: np.linalg.norm(c[0] - f[0])), f) for f in seen if f[3][method][1]]
            tracked = [(c, f) for c, f in tracked if np.linalg.norm(c[0] - f[0]) < 0.5]
            error = [np.linalg.norm(c[0] - f[0]) for c, f in tracked]
            speed = [abs(np.linalg.norm(c[1]) - np.linalg.norm(f[1])) for c, f in tracked]
            turn = [abs(math.degrees(math.remainder(math.atan2(c[1][1], c[1][0]) - math.atan2(f[1][1], f[1][0]), 2 * math.pi))) for c, f in tracked]
            mean = lambda x: float(np.mean(x)) if len(x) else float("nan")
            rows.append(dict(method=method, distance=f"{low} - {high}", frames=len(seen), hidden=1 - len(seen) / max(len(here), 1), single=len(hit) / max(len(seen), 1),
                             tracked=len(tracked) / max(len(seen), 1), position=mean(error), speed=mean(speed), heading=mean(turn)))
    alarms = {}
    minutes = len(frames) * 0.05 / 60
    for method in ("with map", "without map"):
        far = lambda cars, there: sum(np.linalg.norm(c - there) > 0.5 for c in cars)
        # behind the wall or on the bridge the car can not be seen, then every group is a false alarm
        alarms[method] = dict(groups_per_minute=sum(far(f[3][method][0], f[0]) for f in frames) / minutes, tracked_share=float(np.mean([far([c[0] for c in f[3][method][1]], f[0]) > 0 for f in frames])))
    return rows, alarms


def table(rows, alarms):
    out = ["| method | distance [m] | scans | hidden | found in one scan | tracked | position error [m] | speed error [m/s] | heading error [deg] |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['method']} | {r['distance']} | {r['frames']} | {100 * r['hidden']:.0f}% | {100 * r['single']:.1f}% | {100 * r['tracked']:.1f}% | {r['position']:.3f} | {r['speed']:.2f} | {r['heading']:.1f} |")
    for method, a in alarms.items():
        out.append(f"\nfalse alarms {method}: {a['groups_per_minute']:.1f} wrong groups per minute (1200 scans), a wrong car in the filter in {100 * a['tracked_share']:.2f}% of the scans")
    return "\n".join(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--track")
    a.add_argument("--seconds", type=float, default=20)
    a.add_argument("--pose-error", action="store_true", help="add an error of about 3 cm and 1 degree to our own pose")
    a.add_argument("--physics", default="auto", choices=("auto", "cpu", "warp"))
    a = a.parse_args()
    print(table(*evaluate(a.assets, a.track, seconds=a.seconds, pose_error=a.pose_error, physics=a.physics)))
