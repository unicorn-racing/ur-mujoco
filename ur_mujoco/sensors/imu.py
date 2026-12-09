"""Chassis IMU of the planar car: gyro and specific force at a mount point, optionally with the real IMU's noise.

The single-track model has no roll or pitch, so the gyro is (0, 0, yaw rate) and the specific force is the planar
acceleration of the mount point plus gravity on z: a = dv_p/dt + w x v_p (as sim-isaac does for its single-track mode).
Axes are the car's (x forward, y left, z up).
"""
from __future__ import annotations

import numpy as np

from .imu_noise import IMU_NOISE_MODELS, ImuNoise

G = 9.80665
IMU_MOUNT = (0.100, 0.0, 0.127)
"""(x, y, z) of the chassis IMU from base_link (rear-axle centre) [m], as the stack's TF (sim-isaac STACK_CONTRACT)."""


def nyquist_limited(model: dict, dt: float) -> dict:
    """The noise model without the vibration bands that start above the Nyquist frequency of ``dt`` (at the default
    10 ms physics step the 50-100 Hz band is dropped; use ``physics_dt=0.005`` to keep it, as the real IMU at 200 Hz)."""
    keep = [i for i, (lo, _) in enumerate(model["bands"]) if lo < 0.45 / dt]
    out = dict(model)
    out["bands"] = [model["bands"][i] for i in keep]
    for k in ("vibration_real", "vibration_physx"):
        out[k] = [[axis[i] for i in keep] for axis in model[k]]
    return out


class Imu:
    def __init__(self, num_cars: int, dt: float, lr: float, mount=IMU_MOUNT, noise: str | None = None,
                 rng: np.random.Generator | None = None):
        """``lr``: CG ahead of the rear axle [m]; ``noise``: None or a key of :data:`IMU_NOISE_MODELS` (``"cv7"``)."""
        self.n, self.dt = num_cars, dt
        self.px, self.py = mount[0] - lr, mount[1]          # mount relative to the CG
        self._prev = None
        self.noise = None
        if noise:
            if noise not in IMU_NOISE_MODELS:
                raise ValueError(f"imu noise must be None or one of {tuple(IMU_NOISE_MODELS)}, got {noise!r}")
            self.noise = ImuNoise(nyquist_limited(IMU_NOISE_MODELS[noise], dt), num_cars, dt,
                                  rng if rng is not None else np.random.default_rng(), dynamics="single_track")
        self.gyro = np.zeros((num_cars, 3))
        self.accel = np.zeros((num_cars, 3))
        self.accel[:, 2] = G

    def reset(self, ids=None) -> None:
        ids = np.arange(self.n) if ids is None else np.asarray(ids)
        self._prev = None
        if self.noise is not None:
            self.noise.reset(ids)

    def update(self, vx, vy, r) -> None:
        """Call once per physics step with the CG velocity (vehicle frame) and yaw rate after the step."""
        vx, vy, r = (np.broadcast_to(np.asarray(v, float), (self.n,)) for v in (vx, vy, r))
        vpx = vx - r * self.py
        vpy = vy + r * self.px
        if self._prev is None:
            ax = ay = np.zeros(self.n)
        else:
            ax = (vpx - self._prev[0]) / self.dt - r * vpy
            ay = (vpy - self._prev[1]) / self.dt + r * vpx
        self._prev = (vpx.copy(), vpy.copy())
        gyro = np.stack([np.zeros(self.n), np.zeros(self.n), r], -1)
        acc = np.stack([ax, ay, np.full(self.n, G)], -1)
        if self.noise is not None:
            self.noise.advance(np.hypot(vx, vy))
            gyro = gyro + self.noise.value[:, :3]
            acc = acc + self.noise.value[:, 3:]
        self.gyro, self.accel = gyro, acc
