"""A hall (the lab's room twin from sim-assets) around a track: meshes the camera renders and the lidar sees.

The hall files come from the ur-mujoco release (``ur-mujoco fetch-hall``, checked by sha256) or are made with
``tools/convert_hall.py`` from sim-assets (USD -> OBJ + PNG, needs usd-core). They are looked up in, in order:
the ``path`` given, ``$UR_MUJOCO_ASSETS/<name>``, ``~/.local/share/ur-mujoco/<name>``.

A track says where it lies in the hall with ``Track.hall = {"name": "hall_v2", "transform": (x, y, yaw)}``: the pose of
the track frame in the hall floor frame F (as the ``transform`` of sim-isaac's duct layout yaml). ur-mujoco works in the
track frame, so the hall is placed with the inverse transform.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass


def assets_root() -> str:
    """$UR_MUJOCO_ASSETS, else the old $SIM_LITE_ASSETS, else ~/.local/share/ur-mujoco (or the old ~/.local/share/sim-lite
    if only that one exists: installs from before the rename keep working)."""
    env = os.environ.get("UR_MUJOCO_ASSETS") or os.environ.get("SIM_LITE_ASSETS")
    if env:
        return env
    share = os.path.join(os.path.expanduser("~"), ".local", "share")
    new, old = os.path.join(share, "ur-mujoco"), os.path.join(share, "sim-lite")
    return old if os.path.isdir(old) and not os.path.isdir(new) else new


@dataclass
class Hall:
    name: str
    path: str
    meta: dict
    transform: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Pose (x, y, yaw) of the track frame in the hall frame F."""

    @classmethod
    def load(cls, name: str = "hall_v2", path: str | None = None, transform=(0.0, 0.0, 0.0)) -> "Hall":
        d = path or os.path.join(assets_root(), name)
        f = os.path.join(d, "hall.json")
        if not os.path.isfile(f):
            raise FileNotFoundError(
                f"no hall files at {d}. Download them once: ur-mujoco fetch-hall {name}  (or make them from sim-assets: "
                f"pip install usd-core && python tools/convert_hall.py <sim-assets folder> --hall {name}; "
                "UR_MUJOCO_ASSETS sets the folder)")
        with open(f) as fh:
            meta = json.load(fh)
        return cls(name=name, path=os.path.abspath(d), meta=meta, transform=tuple(float(v) for v in transform))

    def body_pose(self) -> tuple[float, float, float]:
        """Pose (x, y, yaw) of the hall frame F in the track frame (inverse of ``transform``)."""
        x, y, yaw = self.transform
        c, s = math.cos(yaw), math.sin(yaw)
        return -(c * x + s * y), -(-s * x + c * y), -yaw

    def mjcf_assets(self) -> list[str]:
        out = []
        for key, m in self.meta["materials"].items():
            r, g, b, a = m["rgba"]
            if m.get("texture"):
                out.append(f'    <texture name="hall_{key}" type="2d" file="{os.path.join(self.path, m["texture"])}"/>')
                out.append(f'    <material name="hall_{key}" texture="hall_{key}" rgba="{r} {g} {b} {a}" specular="0.1"/>')
            else:
                out.append(f'    <material name="hall_{key}" rgba="{r} {g} {b} {a}" specular="0.1"/>')
        for m in self.meta["meshes"]:
            out.append(f'    <mesh name="hall_{m["material"]}" file="{os.path.join(self.path, m["file"])}" inertia="shell"/>')
        return out

    def mjcf_body(self) -> list[str]:
        x, y, yaw = self.body_pose()
        out = [f'    <body name="hall" pos="{x:.10g} {y:.10g} 0" euler="0 0 {yaw:.10g}">',
               '      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>']   # static; not computed from flat meshes
        for m in self.meta["meshes"]:
            out.append(f'      <geom type="mesh" mesh="hall_{m["material"]}" material="hall_{m["material"]}" '
                       'group="2" contype="0" conaffinity="0"/>')
        out.append('    </body>')
        return out
