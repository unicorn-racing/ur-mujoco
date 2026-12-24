"""Common frame for every driving algorithm: the same input, the same scoring, the same log.

A driver turns sensor data into steering and speed for all cars at once (torch tensors, one row per car):

    class Driver(core.Driver):
        sensors = ("lidar2d",)                 # lidar2d lidar3d rgb depth imu wheels
        def act(self, obs):                    # obs["lidar2d"] (N, 361) ...
            return torch.stack([steer, speed], 1)          # rad, m/s

or for one car with plain numpy:

    class Driver(core.OneCar):
        sensors = ("lidar2d",)
        def drive(self, obs): return steer, speed

    result = core.run(Driver(), ASSETS, cars=16, seconds=60)
    print(result.table())
"""
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

wp.config.quiet = True

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import Env  # noqa: E402

WHEELBASE = 0.324
ROLL = 5.0                                     # m after the start where the lap clock begins


class Driver:
    """Base class. obs always has: cmd (N,2) last steering and speed command, time (s). Listed sensors are added under their names.
    truth = True adds what only the simulator knows (allowed for testing control without localization; the tables mark these drivers):
        pose (N,6) x y z yaw pitch roll    velocity (N,3) vx vy yaw_rate in the car frame    s (N) metres on the centre line
        lateral (N) metres to the left     heading (N) against the road                      progress (N) metres driven
        rivals (N,K-1,7) x y z yaw speed progress lateral of the other cars of the race"""
    sensors = ()
    truth = False
    scene = "track"                            # "track_wall" when the driver needs walls (2D LiDAR)

    def start(self, sim):
        """Once, before the first step. sim: n, dt, line (centre line .p .yaw .pitch .bank .ds .n .length .width), device, max_delta, assets, track, specs."""
        self.sim = sim

    def restart(self, cars):
        """cars (N) bool: these cars were just put on a new place, standing still."""

    def act(self, obs):
        raise NotImplementedError

    debug = {}                                 # optional tensors (N, ...) that the log should keep, e.g. {"path": (N, 20, 2)}


class OneCar(Driver):
    """Write drive(obs) -> (steer, speed) for a single car with numpy arrays. begin() is called for every new start."""
    def begin(self): pass
    def drive(self, obs): raise NotImplementedError

    def start(self, sim):
        super().start(sim)
        import copy
        self.each = [copy.copy(self) for _ in range(sim.n)]
        for c in self.each:
            c.begin()

    def restart(self, cars):
        for i in torch.nonzero(cars)[:, 0].tolist():
            self.each[i].begin()

    def act(self, obs):
        o = {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in obs.items()}
        a = [c.drive({k: v[i] if isinstance(v, np.ndarray) else v for k, v in o.items()}) for i, c in enumerate(self.each)]
        return torch.tensor(np.array(a, np.float32), device=self.sim.device)


class Sim:
    """What a driver may know about the simulator."""
    def __init__(self, env, n):
        self.n, self.dt, self.line, self.device, self.max_delta, self.specs = n, env.dt, env.line, env.torch_dev, env.max_delta, env.specs
        self.assets, self.track, self.wheelbase = env.folder, env.track, WHEELBASE
        self.placed = torch.full((n, 6), float("nan"), device=env.torch_dev)     # x y z yaw pitch roll of cars that were just put on a new place, NaN for all others: the "initial pose" a person gives a real car. Read it in restart() only.


def euler(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), torch.asin((2 * (w * y - z * x)).clamp(-1, 1)), torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))], -1)


def truth(env):
    q, s = wp.to_torch(env.qpos), env.out["state"].to(env.torch_dev, non_blocking=True)      # like env.step: without it every copy waits for the GPU
    p = torch.cat([q[:, :3], euler(q[:, 3:7])], 1)
    idx, prog = env.out["idx"].to(env.torch_dev, non_blocking=True), env.out["progress"].to(env.torch_dev, non_blocking=True)
    out = dict(pose=p, velocity=s[:, :3], s=idx * env.line.ds, lateral=s[:, 3], heading=s[:, 4], progress=prog)
    if env.K > 1:
        me = torch.cat([p[:, :4], s[:, :1], prog[:, None], s[:, 3:4]], 1).view(-1, env.K, 7)
        k = (torch.arange(env.K)[:, None] + torch.arange(1, env.K)[None]) % env.K
        out["rivals"] = me[:, k.to(env.torch_dev)].reshape(env.n, env.K - 1, 7)
    return out


def load(name):
    """"stanley" -> racing/drivers/stanley.py, "my.module:Class" -> any class, "name?speed=4,look=1.2" -> with arguments."""
    name, _, args = name.partition("?")
    kw = {}
    for a in filter(None, args.split(",")):
        k, v = a.split("=")
        try: kw[k] = json.loads(v)
        except ValueError: kw[k] = v
    module, _, cls = name.partition(":")
    return getattr(importlib.import_module(module if cls or "." in module else f"racing.drivers.{module}"), cls or "Driver")(**kw)


class Result:
    """Per car: laps (times, clean or not), exits, wall hits, contacts with cars. log: arrays (T, N, ...) at the control rate."""
    def __init__(self, names, meta, log, act_ms):
        self.names, self.meta, self.log, self.act_ms = names, meta, log, act_ms
        P, D, H, dt, L = log["progress"], log["done"], log["hit"], meta["dt"], meta["length"]
        self.cars = []
        for i in range(P.shape[1]):
            p = np.maximum.accumulate(P[:, i]); line = []                          # every lap has a flying start: the clock runs from ROLL metres after the start
            for m in np.arange(ROLL, p[-1], L):
                k = int(np.argmax(p >= m)); a = p[k - 1] if k else 0.0
                line.append((k + (m - a) / max(p[k] - a, 1e-6)) * dt)
            edge = np.array(line); t = np.diff(edge)
            off = np.flatnonzero(D[:, i] == 1) * dt; hit, wall = (np.flatnonzero(np.diff(np.r_[0, X[:, i] > 0.05].astype(int)) > 0) * dt for X in (H, log.get("wall", 0 * H)))
            clean = [not (((off >= a) & (off < b)).any() or ((wall >= a) & (wall < b)).any()) for a, b in zip(edge[:-1], edge[1:])]
            self.cars.append(dict(driver=names[i % len(names)], laps=t.round(3).tolist(), clean=clean, exits=len(off), hits=len(hit), walls=len(wall), distance=float(p[-1]), speed=float(p[-1] / (len(P) * dt))))

    def summary(self):
        out = []
        for k, n in enumerate(self.names):
            C = self.cars[k::len(self.names)]
            fly = [t for c in C for t, ok in zip(c["laps"], c["clean"]) if ok]; total = sum(c["distance"] for c in C)
            out.append(dict(driver=n, truth=self.meta["truth"][k], sensors=self.meta["sensors"][k], cars=len(C), laps=sum(len(c["laps"]) for c in C), best_lap=min(fly, default=None), mean_lap=float(np.mean(fly)) if fly else None,
                            exits=sum(c["exits"] for c in C), exits_per_km=1000 * sum(c["exits"] for c in C) / max(total, 1), hits=sum(c["hits"] for c in C), walls=sum(c["walls"] for c in C), speed=float(np.mean([c["speed"] for c in C])), act_ms=self.act_ms[k]))
        return out

    def table(self): return table(self.summary())

    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, meta=json.dumps(dict(self.meta, names=self.names, cars=self.cars, summary=self.summary())), **self.log)
        return path


def table(rows):
    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
    out = ["| driver | input | best lap [s] | mean lap [s] | mean speed [m/s] | laps | off road | per km | wall hits | car contacts | time per step [ms] |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["exits_per_km"] + r["walls"] / max(r["laps"], 1) > 1, r["mean_lap"] or 1e9)):
        src = " + ".join((["**truth**"] if r["truth"] else []) + list(r["sensors"])) or "-"
        out.append(f"| {r['driver']} | {src} | {f(r['best_lap'])} | {f(r['mean_lap'])} | {f(r['speed'])} | {r['laps']} | {r['exits']} | {f(r['exits_per_km'], 1)} | {r['walls']} | {r['hits']} | {f(r['act_ms'])} |")
    return "\n".join(out)


def run(drivers, assets, *, track=None, cars=16, seconds=60.0, names=None, noise=True, physics="auto", renderer="egl", res=(64, 64), scene=None, start=None, friction=None, seed=0,
        log=True, keep=16, warmup=True, on_step=None, solid_walls=True, **env):
    """Drive and score. One driver: cars drive alone, from evenly spaced starts. A list of drivers: races, car k of every race belongs to driver k.
    A car that leaves the road is put back on the centre line at zero speed. Walls (scene "track_wall") stop the car; solid_walls=False lets it leave the road there too. keep: how many cars go into the log. on_step(env, obs, action, k) for live views."""
    D = list(drivers) if isinstance(drivers, (list, tuple)) else [drivers]
    K, n = len(D), len(D) * max(1, math.ceil(cars / len(D)))
    sensors = tuple(dict.fromkeys(s for d in D for s in d.sensors))
    scene = scene or ("track_wall" if any(d.scene == "track_wall" for d in D) else "track")
    physics = ("cpu" if n <= 256 or wp.get_device().is_cpu else "warp") if physics == "auto" else physics
    e = Env(assets, n, physics=physics, sensors=sensors, renderer=renderer, res=res, scene=scene, noise=noise, max_steps=10 ** 9, random_start=False, track=track, race=K, on_exit="put_back", seed=seed, solid_walls=solid_walls, **env)
    if friction is not None:
        e.set_friction(torch.as_tensor(friction, dtype=torch.float32).expand(n))
    dev, races = e.torch_dev, n // K
    sims = [Sim(e, races) for _ in D]
    for d, sim in zip(D, sims):
        d.start(sim)
    names = names or [type(d).__module__.split(".")[-1] if type(d).__name__ == "Driver" else type(d).__name__ for d in D]
    obs = e.reset(np.asarray(start) if start is not None else np.arange(races) * e.line.n // races)
    cmd = torch.zeros(n, 2, device=dev); T = int(round(seconds / e.dt)); keep = min(keep, n) // K * K or n; L = {}; spent = [0.0] * K
    fresh = torch.ones(n, dtype=torch.bool, device=dev)

    def put(name, k, v):
        v = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        if name not in L:
            L[name] = np.zeros((T, *v.shape), v.dtype if v.dtype != np.float64 else np.float32)
        L[name][k] = v

    def look(k):
        o = {s: obs[s] for s in sensors}; t = truth(e) if any(d.truth for d in D) else {}; out = []
        for i, d in enumerate(D):
            w = {s: o[s][i::K] for s in d.sensors}
            out.append(dict(w, **({a: b[i::K] for a, b in t.items()} if d.truth else {}), cmd=cmd[i::K], time=k * e.dt))
        return out

    if warmup:                                                                    # first calls compile kernels: keep them out of the timing
        for d, o in zip(D, look(0)): d.act(o); d.restart(torch.ones(races, dtype=torch.bool, device=dev))
    for k in range(T):
        for i, (d, o) in enumerate(zip(D, look(k))):
            if fresh[i::K].any():
                sims[i].placed = torch.where(fresh[i::K, None], truth(e)["pose"][i::K], float("nan")); d.restart(fresh[i::K])
            t0 = time.perf_counter(); a = d.act(o); cmd[i::K] = a.to(dev).float()
            if dev.type == "cuda" and k % 20 == 0: torch.cuda.synchronize()
            spent[i] += time.perf_counter() - t0
        if not torch.isfinite(cmd).all():
            raise ValueError(f"a driver returned NaN or infinity at step {k}")
        obs, _, done = e.step(cmd); fresh = done > 0
        if on_step: on_step(e, obs, cmd, k)
        put("progress", k, e.out["progress"]); put("done", k, done); put("hit", k, wp.to_torch(e.hit)); put("wall", k, wp.to_torch(e.wall))
        if log:
            put("qpos", k, wp.to_torch(e.qpos)[:keep]); put("vis", k, wp.to_torch(e.vis)[:keep]); put("cmd", k, cmd[:keep]); put("state", k, e.out["state"][:keep])
            for i, d in enumerate(D):
                for a, v in d.debug.items(): put(f"debug_{i}_{a}", k, v[:keep // K])
    meta = dict(dt=e.dt, length=e.line.length, K=K, assets=str(e.folder), track=str(e.track), scene=scene, noise=bool(noise), seconds=seconds, truth=[d.truth for d in D], sensors=[list(d.sensors) for d in D], physics=physics)
    e.close()
    return Result(names, meta, L, [1000 * s / T for s in spent])
