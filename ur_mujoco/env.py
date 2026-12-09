"""``RaceEnv``: the UNICORN car on a track, with the interface of f1tenth_gym (old gym API, 4 return values).

    from ur_mujoco import RaceEnv
    env = RaceEnv("f", num_agents=1, timestep=0.01)
    obs, step_reward, done, info = env.reset(poses=np.array([[x, y, theta]]))
    obs, step_reward, done, info = env.step(np.array([[steer, speed]]))

* The car is the single-track model identified on the real car (:mod:`ur_mujoco.vehicle`), stepped every ``physics_dt``
  (10 ms, the step it was fitted with). ``timestep`` is a multiple of it. Actions are Ackermann commands
  ``[steering angle [rad], speed [m/s]]`` that the car's low-level stack turns into servo and motor commands; the servo
  delay and the speed controller are part of the model. ``command_map="vesc_yaml"`` (default) converts them with the
  gains of the car's ``vesc.yaml`` like the real car, which is slightly off (steering about 0.75 x the command and 2.5 deg
  to the right, speed a few % off; see ``ackermann_command_to_real`` in the params); ``"calibrated"`` makes the
  steady-state wheel angle and wheel speed equal to the command.
* Poses and velocities are those of ``base_link`` (rear-axle centre, the stack's reference), as in sim-isaac's f110 env.
* ``obs`` has f1tenth_gym's keys (``ego_idx``, ``scans``, ``poses_x``, ``poses_y``, ``poses_theta``, ``linear_vels_x``,
  ``linear_vels_y``, ``ang_vels_z``, ``collisions``, ``lap_times``, ``lap_counts``) and more: ``time``, ``scan_time``
  (time of the latest scan; scans come at the lidar rate, on the first physics step at or after each scan time),
  ``imu_gyro`` and ``imu_accel`` (num_agents, 3), ``wheel_speed`` [m/s], ``erpm``, ``steering_angle`` (the wheel angle) [rad].
* Cars see and hit each other. A step that pushes a car further into a wall or another car is undone and the car is
  stopped (it can still back out); ``collisions`` stays 1 for the episode. ``done`` when the ego car collides or has
  finished ``laps_to_finish`` laps (laps are counted as in f1tenth_gym, by passing near the start point).
* ``camera="front"`` adds ``images`` (num_agents, height, width, 3) and ``image_time``, rendered at the camera rate
  (needs OpenGL; ``MUJOCO_GL=egl`` on Linux without a display). ``hall=True`` puts the lab hall around a track that
  knows its place in it (``hall_oval_v1``); the hall files come from ``tools/convert_hall.py``. The lidar sees the hall.
* Synchronous: nothing happens between calls. ur-mujoco never measures wall-clock time.
"""
from __future__ import annotations

import math
import weakref

import mujoco
import numpy as np

from .sensors import CAMERAS, LIDARS, CameraSpec, Imu, Lidar, LidarSpec
from .vehicle import SingleTrackModel
from .world import CarVisual, Hall, Track, build_mjcf, builtin


class RaceEnv:
    def __init__(self, track: str | Track = "f", num_agents: int = 1, timestep: float = 0.01, tires: str = "normal",
                 lidar: str | LidarSpec | None = "hokuyo", imu_noise: str | None = None, scan_noise: bool = True,
                 laps_to_finish: int = 2, start_radius: float = 1.0, ego_idx: int = 0, seed: int | None = None,
                 params=None, physics_dt: float = 0.01, command_map: str = "vesc_yaml",
                 camera: str | CameraSpec | None = None, hall: bool | str | Hall = False,
                 car_visual: bool | str | CarVisual = "auto"):
        self.track = builtin(track) if isinstance(track, str) else track
        self.num_agents, self.ego_idx = int(num_agents), int(ego_idx)
        self.physics_dt = float(physics_dt)
        self.decimation = max(1, int(round(timestep / self.physics_dt)))
        self.timestep = self.decimation * self.physics_dt
        self.laps_to_finish, self.start_radius = laps_to_finish, start_radius
        self.rng = np.random.default_rng(seed)
        self.car = SingleTrackModel(params, condition=tires)
        self.lr = float(self.car.lr)
        if command_map not in ("vesc_yaml", "calibrated"):
            raise ValueError(f"command_map must be 'vesc_yaml' or 'calibrated', got {command_map!r}")
        self.command_map = command_map
        self.hall = self._load_hall(hall)
        self.camera = CAMERAS[camera] if isinstance(camera, str) else camera
        self.car_visual = self._load_car_visual(car_visual)
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(self.track, self.num_agents, hall=self.hall, camera=self.camera,
                                                                car_visual=self.car_visual))
        if self.camera is not None:                     # clipping planes are fractions of the model extent
            self.model.vis.map.znear = self.camera.near / self.model.stat.extent
            self.model.vis.map.zfar = self.camera.far / self.model.stat.extent
        self._renderer = None
        self.data = mujoco.MjData(self.model)
        self._body = np.array([self.model.body(f"car{k}").id for k in range(self.num_agents)])
        self._qadr = np.array([self.model.jnt_qposadr[self.model.body_jntadr[b]] for b in self._body])
        self._geom_car = np.full(self.model.ngeom, -1)          # each car's collision geoms (car box, detection box)
        for k, b in enumerate(self._body):
            for g in range(self.model.body_geomadr[b], self.model.body_geomadr[b] + self.model.body_geomnum[b]):
                if self.model.geom_contype[g]:
                    self._geom_car[g] = k
        # every geom drawn for car k (box, meshes, wheels): hidden in car k's own camera image
        root = self.model.body_rootid
        self._car_geoms = [set(np.flatnonzero(root[self.model.geom_bodyid] == b).tolist()) for b in self._body]
        jn = lambda n: self.model.jnt_qposadr[self.model.joint(n).id]
        self._steer_q = [[jn(f"car{k}_{w}_steer") for w in ("fl_wheel", "fr_wheel")] for k in range(self.num_agents)] \
            if self.car_visual is not None else None
        self._spin_q = [[jn(f"car{k}_{w}_spin") for w in ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")] for k in range(self.num_agents)] \
            if self.car_visual is not None else None
        self._spin = np.zeros(self.num_agents)
        spec = LIDARS[lidar] if isinstance(lidar, str) else lidar
        self.lidar = Lidar(spec, self.rng) if spec is not None else None
        self.scan_noise = scan_noise
        self.imu = Imu(self.num_agents, self.physics_dt, self.lr, noise=imu_noise, rng=self.rng)
        self.state = None
        self.time = 0.0

    # ------------------------------------------------------------------ gym API
    def reset(self, poses=None):
        """Place the cars at rest. ``poses``: (num_agents, 3) ``[x, y, theta]`` of base_link; default: the track's start,
        cars one behind the other 1 m apart."""
        if poses is None:
            x, y, yaw = self.track.start_pose
            poses = [(x - 1.0 * k * math.cos(yaw), y - 1.0 * k * math.sin(yaw), yaw) for k in range(self.num_agents)]
        p = np.asarray(poses, dtype=np.float64).reshape(self.num_agents, 3)
        self.state = self.car.init_state(n=self.num_agents, x=0.0, y=0.0, yaw=0.0)
        self.state["x"] = p[:, 0] + self.lr * np.cos(p[:, 2])
        self.state["y"] = p[:, 1] + self.lr * np.sin(p[:, 2])
        self.state["yaw"] = p[:, 2].copy()
        self.time = 0.0
        self._start_xy = p[:, :2].copy()
        self._near_start = np.ones(self.num_agents, bool)
        self._toggles = np.zeros(self.num_agents, int)
        self._lap_times = np.zeros(self.num_agents)
        self._collided = np.zeros(self.num_agents, bool)
        self.imu.reset()
        self.imu.update(self.state["vx"], self.state["vy"], self.state["r"])
        self._place()
        self._contact_depth = self._contacts()
        self._collided |= np.isfinite(self._contact_depth)
        self._scans = None
        self._scan_time = np.nan
        self._next_scan = 0.0
        self._maybe_scan()
        self._images = None
        self._image_time = np.nan
        self._next_image = 0.0
        self._maybe_render()
        return self._observe(), self.timestep, self._done(), {}

    def step(self, action):
        """``action``: (num_agents, 2) ``[steering angle [rad], speed [m/s]]``, held for one ``timestep``."""
        a = np.asarray(action, dtype=np.float64).reshape(self.num_agents, 2)
        cmd = self._command(a[:, 1], a[:, 0])
        for _ in range(self.decimation):
            before = {k: self.state[k].copy() for k in ("x", "y", "yaw")}
            self.state = self.car.step(self.state, cmd, self.physics_dt)
            self.time += self.physics_dt
            self._spin += self.state["vw"] * self.physics_dt / 0.0525
            self._place()
            depth = self._contacts()
            # contact deeper than before (or new): undo the step for that car and stop it
            worse = np.isfinite(depth) & ~(depth > self._contact_depth + 1e-9)
            if worse.any():
                for k in ("x", "y", "yaw"):
                    self.state[k][worse] = before[k][worse]
                for k in ("vx", "vy", "r", "vw", "a_lt", "a_lat"):
                    self.state[k][worse] = 0.0
                self._place()
                depth = self._contacts()
            self._collided |= worse | np.isfinite(depth)
            self._contact_depth = depth
            self.imu.update(self.state["vx"], self.state["vy"], self.state["r"])
            self._count_laps()
            self._maybe_scan()
            self._maybe_render()
        return self._observe(), self.timestep, self._done(), {}

    # ------------------------------------------------------------------ internals
    def _command(self, speed, steer):
        """(ERPM, servo) for an Ackermann command."""
        if self.command_map == "vesc_yaml":
            return self.car.from_ackermann(speed, steer)
        m = self.car                               # calibrated: steady-state wheel angle and wheel speed are the command
        return speed * m.kerpm, np.clip(m.s0 + steer / m.sg, 0.0, 1.0)

    def base_pose(self):
        """(x, y, yaw) arrays of base_link."""
        s = self.state
        return s["x"] - self.lr * np.cos(s["yaw"]), s["y"] - self.lr * np.sin(s["yaw"]), s["yaw"]

    def _place(self) -> None:
        x, y, yaw = self.base_pose()
        for k, adr in enumerate(self._qadr):
            self.data.qpos[adr:adr + 7] = (x[k], y[k], 0.0, math.cos(0.5 * yaw[k]), 0.0, 0.0, math.sin(0.5 * yaw[k]))
        if self._steer_q is not None:
            delta = self.state["delta"]
            for k in range(self.num_agents):
                self.data.qpos[self._steer_q[k]] = delta[k]
                self.data.qpos[self._spin_q[k]] = self._spin[k]
        mujoco.mj_kinematics(self.model, self.data)

    def _contacts(self) -> np.ndarray:
        """Deepest contact distance per car (negative = penetration), inf without contact."""
        mujoco.mj_collision(self.model, self.data)
        depth = np.full(self.num_agents, np.inf)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for g in (c.geom1, c.geom2):
                k = self._geom_car[g]
                if k >= 0:
                    depth[k] = min(depth[k], c.dist)
        return depth

    def _maybe_scan(self) -> None:
        if self.lidar is None or self.time < self._next_scan - 1e-9:
            return
        x, y, yaw = self.base_pose()
        self._scans = np.stack([self.lidar.scan(self.model, self.data, x[k], y[k], yaw[k], int(self._body[k]), self.scan_noise)
                                for k in range(self.num_agents)])
        self._scan_time = self.time
        period = 1.0 / self.lidar.spec.rate_hz
        while self._next_scan <= self.time + 1e-9:
            self._next_scan += period

    def _load_car_visual(self, car_visual):
        if car_visual is False or car_visual is None:
            return None
        if isinstance(car_visual, CarVisual):
            return car_visual
        if car_visual == "auto":
            return CarVisual.find()
        return CarVisual.load(path=car_visual if isinstance(car_visual, str) else None)

    def _load_hall(self, hall):
        if hall is False or hall is None:
            return None
        if isinstance(hall, Hall):
            return hall
        info = self.track.hall or {"name": "hall_v2", "transform": (0.0, 0.0, 0.0)}
        path = hall if isinstance(hall, str) else None
        return Hall.load(info["name"], path=path, transform=info["transform"])

    def render_camera(self, car: int = 0, view: str = "front", width: int | None = None, height: int | None = None) -> np.ndarray:
        """RGB image (height, width, 3) of car ``car``'s camera (``view="front"``, the sensor) or of a camera following it
        (``"chase"``, 1 m behind, for looking at a run) at the current state."""
        if view == "front" and self.camera is None:
            raise RuntimeError("no camera: RaceEnv(..., camera='front')")
        w = width or (self.camera.width if self.camera is not None else 640)
        h = height or (self.camera.height if self.camera is not None else 480)
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (w, h):
            if self._renderer is not None:
                self._close_renderer()
            try:
                self._renderer = mujoco.Renderer(self.model, h, w)
                # close the GL context before interpreter shutdown (MuJoCo < 3.5 prints EGL errors otherwise)
                self._close_renderer = weakref.finalize(self, self._renderer.close)
            except Exception as e:                       # no OpenGL context
                raise RuntimeError("cannot render: on Linux without a display set MUJOCO_GL=egl (or osmesa) "
                                   f"before importing ur_mujoco ({e})") from e
            self._scene_opt = mujoco.MjvOption()
            self._scene_opt.geomgroup[3] = 1                # the floor (rays skip it, the camera shows it)
            if self.car_visual is not None:                 # draw the car meshes instead of the boxes
                self._scene_opt.geomgroup[1] = 0
            self._scene_opt.geomgroup[4] = 1                # duct tubes, car meshes
        mujoco.mj_comPos(self.model, self.data)          # camera poses (mj_kinematics alone leaves them at zero)
        mujoco.mj_camlight(self.model, self.data)
        self._renderer.update_scene(self.data, camera=f"car{car}_{'cam' if view == 'front' else 'chase'}", scene_option=self._scene_opt)
        return self._renderer.render()

    def _maybe_render(self) -> None:
        if self.camera is None or self.time < self._next_image - 1e-9:
            return
        self._images = np.stack([self.render_camera(k) for k in range(self.num_agents)])
        self._image_time = self.time
        while self._next_image <= self.time + 1e-9:
            self._next_image += 1.0 / self.camera.rate_hz

    def _count_laps(self) -> None:
        x, y, _ = self.base_pose()
        near = np.hypot(x - self._start_xy[:, 0], y - self._start_xy[:, 1]) < self.start_radius
        self._toggles += near != self._near_start
        self._near_start = near
        running = self._toggles < 2 * self.laps_to_finish
        self._lap_times = np.where(running, self.time, self._lap_times)

    def _done(self) -> bool:
        e = self.ego_idx
        return bool(self._collided[e] or self._toggles[e] // 2 >= self.laps_to_finish)

    def _observe(self) -> dict:
        s = self.state
        x, y, yaw = self.base_pose()
        n = self.num_agents
        return {
            "ego_idx": self.ego_idx,
            "scans": self._scans if self._scans is not None else np.zeros((n, 0)),
            "poses_x": x.copy(), "poses_y": y.copy(), "poses_theta": yaw.copy(),
            "linear_vels_x": s["vx"].copy(), "linear_vels_y": s["vy"] - self.lr * s["r"], "ang_vels_z": s["r"].copy(),
            "collisions": self._collided.astype(float), "lap_times": self._lap_times.copy(),
            "lap_counts": (self._toggles // 2).astype(float),
            "time": self.time, "scan_time": self._scan_time,
            "imu_gyro": self.imu.gyro.copy(), "imu_accel": self.imu.accel.copy(),
            "wheel_speed": s["vw"].copy(), "erpm": s["vw"] * self.car.kerpm, "steering_angle": s["delta"].copy(),
            **({"images": self._images, "image_time": self._image_time} if self.camera is not None else {}),
        }

    def close(self) -> None:
        if self._renderer is not None:
            self._close_renderer()
            self._renderer = None


__all__ = ["RaceEnv"]
