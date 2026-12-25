"""SRX8 GTE-R racing environment, N cars. One option each for physics, LiDAR and camera back end; torch observations.
    env = Env(ASSETS, 1024, physics="warp", sensors=("lidar2d",), renderer="warp")
    obs = env.reset(); obs, reward, done = env.step(action)      # action (N,2) [steer rad, speed m/s], 20 Hz
K cars in one race: Env(..., race=K), n a multiple of K; cars w // K see and hit each other. track=FOLDER drives on another track (racing/tracks.py).
solid_walls=True: the walls of scene "track_wall" stop the car (wall = push in N s per step). Default: sensors see them, and crossing the road edge ends the drive.
sensors: lidar2d lidar3d rgb depth imu wheels. physics "warp" + graph-capable sensors = the whole step is one GPU graph (no host copy)."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import warp as wp
import car, model as world, motion, sensors as sn
from physics import CpuPhysics, WarpPhysics
from task import Task

NOISE = dict(lidar=dict(sigma=.01, dropout=.005), motion=dict(accel=.05, accel_bias=.05, gyro=.01, gyro_bias=.005, wheel=.02, wheel_scale=.01), camera=dict(gain=.2, pixel=4., depth_k=.004, depth_drop=.01))

if sys.platform == "win32" and not torch.cuda.is_available() and not wp.get_device().is_cpu: wp.set_device("cpu")     # torch without CUDA (the default on Windows): then Warp must not use the GPU either


def fast_physics(): return "cpu" if wp.get_device().is_cpu else "warp"          # for learning: without a GPU the C++ physics is about 20 times faster


class Env:
    def __init__(self, folder, n, physics="warp", sensors=(), renderer="warp", res=(64, 64), spp=1, shadows=False, noise=False, lidar="auto",
                 substeps=25, max_steps=400, random_start=True, scene="track", threads=None, procs=None, specs=None, seed=0, graph=True,
                 track=None, race=1, on_exit="restart", grid_gap=.8, solid_walls=False):
        assert n % race == 0, "n must be a multiple of race"
        self.folder, self.n, self.names = Path(folder), n, tuple(sensors); sn.m_folder[0] = str(self.folder); q = json.loads((self.folder / "params.json").read_text()); S = {k: dict(v) for k, v in q["sensors"].items()}
        for k, v in (specs or {}).items(): S[k].update(v)
        self.dev = wp.get_device(); self.gpu = physics == "warp"; no = NOISE if noise is True else (noise or {})
        track = self.track = Path(track or folder); self.K = race; self.dt = substeps * q["dt"]; self.m = world.build(folder, scene, track=track, car_visual=False); line = world.Line(track, scene)
        self.sim = (WarpPhysics(self.m, folder, n, substeps, race) if self.gpu else CpuPhysics(self.m, folder, n, substeps, threads, race))
        self.task = Task(line, q["com"], n, self.dev if self.gpu else "cpu", max_steps, seed=seed, random_start=random_start, race_cars=race, on_exit=on_exit, gap=grid_gap)
        if solid_walls and scene == "track_wall": self.sim.solid_walls(self.task)
        self.lid, self.cam, self.host_lidar = {}, None, {}; cams = [k for k in ("rgb", "depth") if k in self.names]; kind = ("mesh" if not self.dev.is_cpu or self.gpu or race > 1 else "cpu") if lidar == "auto" else lidar
        for k in self.names:
            if k.startswith("lidar"):
                if kind == "mesh" and sn.static_mesh(self.m, world.RAY_GROUPS) is None: kind = "warp"
                if kind == "mesh": self.lid[k] = sn.MeshLidar(self.m, S[k], n, no.get("lidar"), K=race)
                elif kind == "warp": self.lid[k] = sn.WarpLidar(self.m, S[k], n, no.get("lidar"), K=race)
                else: self.host_lidar[k] = (S[k], world.beams(S[k]))
        if cams:
            mc = world.build(folder, scene, track=track, rivals=race - 1, car_visual=True); mc.cam_fovy[mc.camera("rgb").id] = S["rgb"]["fovy"]; spec = dict(S["rgb"], width=res[0], height=res[1])
            self.cam = sn.RENDERERS[renderer](mc, spec, n, rgb="rgb" in cams, depth="depth" in cams, spp=spp, shadows=shadows, noise=no.get("camera"), **(dict(procs=procs) if renderer == "egl" else {})); self.mc = mc
        self.lnoise = no.get("lidar") or {}; self.rng = np.random.default_rng(seed); z = lambda *s: wp.zeros(s, dtype=float)
        if self.gpu: self.qpos, self.qvel, self.cmd = self.sim.d.qpos, self.sim.d.qvel, self.sim.cmd; self.vis = z(n, 10); self.hit, self.wall = self.sim.hit, self.sim.wall
        else:
            self.qpos, self.qvel, self.vis, self.cmd, self.hit, self.wall = z(n, 7), z(n, 6), z(n, 10), None, z(n), z(n); a = lambda x: wp.array(ptr=x.ctypes.data, dtype=float, shape=x.shape, device="cpu", copy=False); self.h = [a(self.sim.qpos), a(self.sim.qvel), a(self.sim.cmd)]
        T = self.task; t = wp.to_torch; self.torch_dev = t(wp.zeros(1, dtype=float)).device; self.out = {"state": t(T.state), "reward": t(T.rew), "done": t(T.done), "idx": t(T.idx), "progress": t(T.prog)}
        # imu and wheels: always computed, listed in obs only when asked for
        s = no.get("motion") or {}; self.sig = wp.array([s.get(k, 0.) for k in ("accel", "accel_bias", "gyro", "gyro_bias", "wheel", "wheel_scale")], dtype=float); self.imu, self.wheels = z(n, 6), z(n, 4)
        self.mbuf = [z(n, 4), z(n, 3), z(n, 4)]; i = lambda k: wp.zeros(k, dtype=int); self.tick, self.episode = i(1), i(n); self.done_dev = T.done if self.gpu else i(n); self.seed = seed; self.radius = wp.vec4(*q["radius"])
        self.obs = {k: t(v.out).view(n, *((len(S[k]["elevations"]), -1) if k == "lidar3d" else (-1,))) for k, v in self.lid.items()}
        for k in ("imu", "wheels"):
            if k in self.names: self.obs[k] = t(getattr(self, k))
        if self.cam:
            for k in cams: self.obs[k] = t(getattr(self.cam, k))
        self.cmd_t = t(self.cmd) if self.gpu else None; self.line_t = torch.tensor(line.p, dtype=torch.float32, device=self.torch_dev); self.line = line; self.lo_t, self.ln_t = (torch.tensor(v, device=self.torch_dev, dtype=torch.long) for v in (line.lo, line.ln))
        self.vmax = 6.0; self.max_delta = q["max_delta"]; self.want_graph = graph; self.capture = graph and self.gpu and not self.dev.is_cpu; self.g = self.g2 = None; self.specs = S; self.timers = {}

    # ---- stages. launch_* only enqueue GPU work on the warp path
    def _sense(self):
        """Sensors of the CPU-physics path: one graph where the back end allows it."""
        if not (not self.dev.is_cpu and self.want_graph) or not (self.lid or (self.cam and self.cam.graph_ok)): return self._sensors()
        if self.g2 is None:
            self._sensors(True); wp.synchronize()
            with wp.ScopedCapture() as c: self._sensors(True)
            self.g2 = c.graph
        wp.capture_launch(self.g2)
        if self.cam and not self.cam.graph_ok:                                        # OpenGL reads host poses, OptiX device poses
            self.cam.launch(*((self.sim.qpos, self.sim.vis[:, :10]) if isinstance(self.cam, sn.EglCamera) else (self.qpos, self.vis)))
    def _sensors(self, only_graph=None):
        for v in self.lid.values(): v.launch(self.qpos, self.vis)
        if self.cam and (only_graph is None or self.cam.graph_ok): self.cam.launch(self.qpos, self.vis)
    def _motion(self):
        wp.launch(sn.count, 1, [self.tick]); wp.launch(motion.motion, self.n, [self.dt, self.seed, self.radius, self.sig, self.tick, self.done_dev, self.episode, self.qpos, self.qvel, self.vis, *self.mbuf, self.imu, self.wheels])
    def set_friction(self, mu):
        """Tyre grip per car, 1 = the dry road of the car file. Any time between two steps."""
        self.sim.mu.assign(wp.from_torch(torch.as_tensor(mu, dtype=torch.float32, device=self.torch_dev).contiguous())) if self.gpu else self.sim.mu.__setitem__(slice(None), torch.as_tensor(mu).cpu().numpy())
    def _advance(self):
        self.sim.run(); self.task.launch(self.qpos, self.qvel, self.cmd); self.sim.reset_where(self.task.done, self.task.new_pose)
        wp.launch(car.pack_vis, self.n, [self.sim.ctl, self.sim.travel, self.sim.spin, self.vis]); self._motion()
    def _full(self): self._advance(); self._sensors(True)
    def reset(self, idx=None):
        idx = (self.rng.integers(0, self.line.n, self.n) if self.line.track else np.zeros(self.n, int)) if idx is None and self.K == 1 else self.rng.integers(0, self.line.n, self.n // self.K) if idx is None else np.asarray(idx); pose = self.task.start(idx)
        if self.gpu:
            if self.capture and self.g is None:
                self.sim.reset_all(pose); self._full(); wp.synchronize()                     # compile every kernel first
                with wp.ScopedCapture() as c: self._full()
                self.g = c.graph; pose = self.task.start(idx)
            self.sim.reset_all(pose); self.vis.zero_()
        else:
            for i in range(self.n): self.sim.reset(i, pose[i])
            self.sim.qpos[:] = pose; self.sim.qvel[:] = 0; self.sim.vis[:] = 0; self._upload()
        self.done_dev.fill_(1); self._motion(); self.done_dev.zero_(); self._sensors(); self._host_scan(); return self._obs()
    def _upload(self): self.qpos.assign(self.sim.qpos); self.qvel.assign(self.sim.qvel); self.hit.assign(self.sim.hit); self.wall.assign(self.sim.wall); self.vis.assign(self.sim.vis[:, :10])
    def _host_scan(self):
        for k, (s, b) in self.host_lidar.items():
            d = self.sim.lidar(s["xyz"], b, s["max"]); d = np.where(d < s["min"], s["max"], d); d = scan = sn.scan_noise(d, s["min"], s["max"], self.lnoise.get("sigma", 0), self.lnoise.get("dropout", 0), self.rng)
            self.obs[k] = torch.from_numpy(scan.astype(np.float32)).to(self.torch_dev, non_blocking=True).view(self.n, *((len(s["elevations"]), -1) if k == "lidar3d" else (-1,)))
    def _obs(self): return dict(self.obs, state=self.out["state"].to(self.torch_dev, non_blocking=True))
    def step(self, action):
        if self.gpu:
            self.cmd_t.copy_(action)
            if self.g is not None:
                if self.dev.is_cuda: wp.get_stream().wait_stream(wp.stream_from_torch(torch.cuda.current_stream())) if torch.cuda.current_stream().cuda_stream != wp.get_stream().cuda_stream else None
                wp.capture_launch(self.g)
                if self.cam and not self.cam.graph_ok: self.cam.launch(self.qpos, self.vis)
            else: self._advance(); self._sensors()
        else:
            self.sim.cmd[:] = action.detach().cpu().numpy(); self.sim.step(); T = self.task; T.launch(self.h[0], self.h[1], self.h[2]); done = T.done.numpy()
            for i in np.flatnonzero(done): self.sim.reset(i, T.new_pose.numpy()[i]); self.sim.qpos[i] = T.new_pose.numpy()[i]; self.sim.qvel[i] = 0; self.sim.vis[i] = 0
            self._upload(); self.done_dev.assign(T.done.numpy()); self._motion(); self._sense(); self._host_scan()
        return self._obs(), self.out["reward"].to(self.torch_dev, non_blocking=True), self.out["done"].to(self.torch_dev, non_blocking=True)

    def scale(self, a):
        """Policy output in [-1,1]^2 -> [steer, speed]."""
        a = a.clamp(-1, 1); return torch.stack([a[:, 0] * self.max_delta, 1.0 + (a[:, 1] + 1) * .5 * (self.vmax - 1.0)], 1)
    def expert(self, speed=2.0):
        """Pure pursuit on the centre line: keeps benchmark cars on the road."""
        q = wp.to_torch(self.qpos); i = self.out["idx"].to(self.torch_dev).long(); k = i + 30; k = torch.where(k < self.lo_t[i] + self.ln_t[i], k, k - self.ln_t[i]) if self.line.track else k.clamp(max=self.line.n - 1); g = self.line_t[k] - q[:, :3]
        yaw = torch.atan2(2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]), 1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2)); a = torch.atan2(g[:, 1], g[:, 0]) - yaw
        return torch.stack([torch.atan(.648 * torch.sin(a) / g[:, :2].norm(dim=1).clamp(min=.1)), torch.full_like(a, speed)], 1)
    def sync(self): wp.synchronize(); torch.cuda.synchronize() if self.dev.is_cuda and torch.cuda.is_available() else None
    def close(self):
        if self.cam: self.cam.close()
        if not self.gpu: self.sim.close()
