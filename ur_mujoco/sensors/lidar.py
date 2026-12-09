"""2D lidar by ray casting in MuJoCo (``mj_multiRay``), with the settings of the real car's two lidars.

A scan is cast from one pose (the car's pose at the scan time); the motion during the sweep is not modelled yet.
A scan is an array of ``beams`` ranges [m]: beam i points at angle ``angle_min + i * angle_increment`` in the laser frame
(x forward, y left), with ``angle_min = -fov/2`` (right) and ``angle_increment = fov / (beams - 1)``, so the last beam is at
``+fov/2`` (left).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from ..world.mjcf import BASE_LINK_HEIGHT


@dataclass(frozen=True)
class LidarSpec:
    name: str
    beams: int
    fov: float                      # rad, symmetric about x
    rate_hz: float
    range_min: float                # m, as the driver reports it
    range_max: float                # m, the longest range measured (the ray length); farther walls are a no return
    noise_std: float = 0.0          # m, Gaussian range noise
    no_return: float = math.inf     # value of a beam that hits nothing
    mount: tuple[float, float, float] = (0.270, 0.0, 0.127)   # (x, y, z) from base_link (rear-axle centre, 0.0525 m up) [m]

    @property
    def angle_min(self) -> float:
        return -0.5 * self.fov

    @property
    def angle_increment(self) -> float:
        return self.fov / (self.beams - 1)

    def angles(self) -> np.ndarray:
        return self.angle_min + self.angle_increment * np.arange(self.beams)

    def with_(self, **kw) -> "LidarSpec":
        return replace(self, **kw)


HOKUYO = LidarSpec("hokuyo", beams=1081, fov=math.radians(270.0), rate_hz=40.0, range_min=0.01, range_max=60.0,
                   noise_std=0.003, no_return=65.533)
"""Hokuyo as the real car's urg_node reports it (sim-isaac ``docs/STACK_CONTRACT.md``, ``--scan-like-real``): 1081 beams,
0.25 deg, 40 Hz, 3 mm noise, 65.533 for no return, range_min 0.01 m, range_max 60 m."""

GL5 = LidarSpec("gl5", beams=1500, fov=math.radians(270.0), rate_hz=40.0, range_min=0.05, range_max=10.0,
                noise_std=0.0, no_return=math.inf)
"""SOSLAB GL-5: 1500 beams over 270 deg, 40 Hz, range_min 0.05 m (the car's soslab_gl5_driver). Maximum detection range
10 m: the driver reports range_max 25 m, but the sensor detects up to 10 m (user, 2026-12-04), which is the key limit
of this car (on a long straight the far wall is not seen). Beyond 10 m a beam is a no return. For the driver's value
use ``GL5.with_(range_max=25.0)``. Range noise and the no-return value are not measured yet (0 and inf here)."""

LIDARS = {"hokuyo": HOKUYO, "gl5": GL5}

RAY_GROUPS = np.array([1, 1, 1, 0, 0, 1], dtype=np.uint8)      # walls, car boxes, hall, duct capsules; not floor, not looks


def _multi_ray(model, data, pnt, vec, exclude_body, geomid, dist, nray, cutoff):
    """mj_multiRay; MuJoCo >= 3.5 takes a ``normal`` output argument, older versions do not."""
    try:
        mujoco.mj_multiRay(model, data, pnt, vec, RAY_GROUPS, 1, exclude_body, geomid, dist, None, nray, cutoff)
    except TypeError:
        mujoco.mj_multiRay(model, data, pnt, vec, RAY_GROUPS, 1, exclude_body, geomid, dist, nray, cutoff)


class Lidar:
    """Casts scans for one :class:`LidarSpec` in a MuJoCo model."""

    def __init__(self, spec: LidarSpec, rng: np.random.Generator | None = None):
        self.spec = spec
        self.rng = rng if rng is not None else np.random.default_rng()
        self._angles = spec.angles()
        n = spec.beams
        self._vec = np.zeros((n, 3))
        self._dist = np.zeros(n)
        self._geom = np.zeros(n, dtype=np.int32)

    def scan(self, model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float, yaw: float, exclude_body: int = -1,
             noise: bool = True) -> np.ndarray:
        """Ranges (beams,) from the base_link pose (x, y, yaw); ``data`` must hold up-to-date geom poses."""
        sp = self.spec
        c, s = math.cos(yaw), math.sin(yaw)
        mx, my, mz = sp.mount
        pnt = np.array([x + c * mx - s * my, y + s * mx + c * my, BASE_LINK_HEIGHT + mz])
        a = yaw + self._angles
        self._vec[:, 0] = np.cos(a)
        self._vec[:, 1] = np.sin(a)
        _multi_ray(model, data, pnt, self._vec.reshape(-1), exclude_body, self._geom, self._dist, sp.beams, sp.range_max)
        r = self._dist.copy()
        hit = (self._geom >= 0) & (r >= 0)
        if noise and sp.noise_std > 0:
            r[hit] = np.maximum(r[hit] + self.rng.normal(0.0, sp.noise_std, int(hit.sum())), 0.0)
        r[~hit | (r > sp.range_max)] = sp.no_return
        return r
