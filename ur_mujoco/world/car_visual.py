"""What the car looks like (render only; contacts and lidar use its box): the UNICORN_5 car from sim-assets, converted by
``tools/convert_car.py`` (decimated, colours from its materials) and installed with ``ur-mujoco fetch-car``.
Front wheels steer with the car's wheel angle; all wheels spin with the wheel speed.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .hall import assets_root

WHEELS = ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")


@dataclass
class CarVisual:
    name: str
    path: str
    meta: dict

    @classmethod
    def load(cls, name: str = "car_unicorn_5", path: str | None = None) -> "CarVisual":
        d = path or os.path.join(assets_root(), name)
        f = os.path.join(d, "car.json")
        if not os.path.isfile(f):
            raise FileNotFoundError(f"no car files at {d}. Download them once: ur-mujoco fetch-car  (or make them from "
                                    "sim-assets: pip install -e '.[tools]' && python tools/convert_car.py <sim-assets folder>)")
        with open(f, encoding="utf-8") as fh:
            return cls(name=name, path=os.path.abspath(d), meta=json.load(fh))

    @classmethod
    def find(cls, name: str = "car_unicorn_5") -> "CarVisual | None":
        try:
            return cls.load(name)
        except FileNotFoundError:
            return None

    @property
    def wheel_radius(self) -> float:
        return float(self.meta.get("wheel_radius", 0.0525))

    def mjcf_assets(self) -> list[str]:
        out = []
        for key, m in self.meta["materials"].items():
            r, g, b, a = m["rgba"]
            metal = float(m.get("metallic", 0.0))
            spec = 0.15 + 0.6 * metal
            shin = 1.0 - 0.8 * float(m.get("roughness", 0.5))
            tex = ""
            if m.get("texture"):
                out.append(f'    <texture name="car_{key}" type="2d" file="{os.path.join(self.path, m["texture"])}"/>')
                tex = f' texture="car_{key}"'
            out.append(f'    <material name="car_{key}"{tex} rgba="{r} {g} {b} {a}" specular="{spec:.2f}" shininess="{shin:.2f}" reflectance="{0.15 * metal:.2f}"/>')
        for p in self.meta["parts"]:
            out.append(f'    <mesh name="car_{p["part"]}_{p["material"]}" file="{os.path.join(self.path, p["file"])}" inertia="shell"/>')
        return out

    def mjcf_car(self, k: int) -> list[str]:
        """Lines inside body ``car<k>``: the body parts and one child body per wheel (joints steer / spin)."""
        out = []
        for p in self.meta["parts"]:
            if p["part"] == "body":
                out.append(f'      <geom type="mesh" mesh="car_body_{p["material"]}" material="car_{p["material"]}" group="4" '
                           'contype="0" conaffinity="0" mass="0"/>')
        for w in WHEELS:
            parts = [p for p in self.meta["parts"] if p["part"] == w]
            if not parts:
                continue
            cx, cy, cz = parts[0]["centre"]
            out.append(f'      <body name="car{k}_{w}" pos="{cx:.5f} {cy:.5f} {cz:.5f}">')
            out.append('        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>')
            if w.startswith("f"):
                out.append(f'        <joint name="car{k}_{w}_steer" type="hinge" axis="0 0 1"/>')
            out.append(f'        <joint name="car{k}_{w}_spin" type="hinge" axis="0 1 0"/>')
            for p in parts:
                out.append(f'        <geom type="mesh" mesh="car_{w}_{p["material"]}" material="car_{p["material"]}" group="4" '
                           'contype="0" conaffinity="0" mass="0"/>')
            out.append('      </body>')
        return out
