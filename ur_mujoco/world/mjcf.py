"""MuJoCo model of a track with cars: walls, floor, and one box per car.

MuJoCo is used for geometry only: ray casting (lidar), contacts (walls, other cars) and, later, rendering. The cars are
moved by the single-track model; each car body has a free joint whose pose ur-mujoco writes before every query, and
MuJoCo never integrates anything.

Geom groups: 0 walls, 1 car boxes, 2 hall, 3 floor, 4 looks only (duct tubes, car meshes), 5 duct capsules. Rays see
0, 1, 2 and 5; the camera draws 0-4 (with car meshes installed, 4 instead of the car boxes). Contacts: car-wall, car-car.
"""
from __future__ import annotations

import math

from .track import Track

CAR_LENGTH = 0.49
CAR_WIDTH = 0.31
CAR_HEIGHT = 0.185
CAR_REAR_OVERHANG = 0.053
"""The car box: the outline of the UNICORN_5 car (sim-assets, wheels included) from the floor up, reaching from 0.053 m
behind to 0.437 m ahead of the rear axle."""

BASE_LINK_HEIGHT = 0.0525
"""base_link (rear-axle centre, the car's reference) is at wheel-centre height: sensor mounts are measured from it."""

DETECTION_BOX_SIZE = (0.130, 0.1265, 0.205)
DETECTION_BOX_CENTRE = (0.0, 0.0, BASE_LINK_HEIGHT + 0.066 + 0.1025)
"""The RoboRacer detection box (sim-assets car/devices/detection_box, 130 x 126.5 x 205 mm) standing over the rear axle,
0.066-0.266 m above base_link (0.119-0.319 m above the floor; racing-isaac-sim 2026-11-29). It is part of the car for
contacts and for other cars' lidars: RoboRacer asks every car to fill at least 12 x 12 cm in every horizontal slice
10-30 cm above the floor."""


def _f(v: float) -> str:
    return f"{float(v):.10g}"


def build_mjcf(track: Track, num_cars: int = 1, hall=None, camera=None, car_visual=None) -> str:
    """MJCF xml of the track and ``num_cars`` cars (bodies ``car0``, ``car1``, ...).

    ``hall``: a :class:`~ur_mujoco.world.hall.Hall` to put around the track; ``camera``: a
    :class:`~ur_mujoco.sensors.CameraSpec` to mount on every car (cameras ``car0_cam``, ...); ``car_visual``: a
    :class:`~ur_mujoco.world.car_visual.CarVisual` to draw the cars with. Every car also has a chase camera ``car<k>_chase``.
    """
    from .duct_visual import mjcf as duct_mjcf
    import os
    duct_assets, duct_body = duct_mjcf(track.duct_runs, track.duct_diameter) if track.duct_runs else ([], [])
    weave = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "textures", "duct_weave.png")
    duct_assets = [a.replace("{weave}", weave) for a in duct_assets]
    lines = ['<mujoco model="ur-mujoco">',
             '  <compiler angle="radian"/>',
             '  <option gravity="0 0 0"/>',
             '  <visual>',
             '    <global offwidth="1280" offheight="720"/>',
             '    <headlight ambient=".45 .45 .45" diffuse=".35 .35 .35" specular=".1 .1 .1"/>',
             '    <quality shadowsize="4096"/>',
             '  </visual>',
             '  <asset>',
             '    <texture name="sky" type="skybox" builtin="gradient" rgb1=".75 .82 .9" rgb2=".35 .4 .45" width="256" height="256"/>',
             '    <texture name="grid" type="2d" builtin="checker" rgb1=".55 .55 .55" rgb2=".5 .5 .5" width="512" height="512"/>',
             '    <material name="floor" texture="grid" texrepeat="1 1" texuniform="true"/>',
             '    <material name="wall" rgba=".85 .85 .88 1"/>',
             '    <material name="duct" rgba=".95 .78 .1 1"/>',
             '    <material name="car" rgba=".1 .3 .9 1"/>']
    if hall is not None:
        lines += hall.mjcf_assets()
    lines += duct_assets
    if car_visual is not None:
        lines += car_visual.mjcf_assets()
    lines += ['  </asset>',
              '  <worldbody>',
              '    <light name="sun" directional="true" pos="0 0 10" dir="0.2 0.3 -1" diffuse=".55 .55 .53" specular=".2 .2 .2" castshadow="false"/>']
    xmin, ymin, xmax, ymax = track.bounds(2.0)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    if hall is None:                                       # the hall has its own floor
        lines.append(f'    <geom name="floor" type="plane" pos="{_f(cx)} {_f(cy)} 0" size="{_f(0.5 * (xmax - xmin))} {_f(0.5 * (ymax - ymin))} 0.1" '
                     'material="floor" group="3" contype="0" conaffinity="0"/>')
    else:
        lines += hall.mjcf_body()
    h = 0.5 * track.wall_height
    for i, (bx, by, hx, hy, yaw) in enumerate(track.boxes):
        lines.append(f'    <geom name="wall{i}" type="box" pos="{_f(bx)} {_f(by)} {_f(h)}" size="{_f(hx)} {_f(hy)} {_f(h)}" '
                     f'euler="0 0 {_f(yaw)}" material="wall" group="0" contype="1" conaffinity="0"/>')
    cap_group = 5 if duct_body else 0                     # drawn as tubes when the duct axes are known
    for i, (x0, y0, x1, y1, r) in enumerate(track.capsules):
        lines.append(f'    <geom name="duct{i}" type="capsule" fromto="{_f(x0)} {_f(y0)} {_f(r)} {_f(x1)} {_f(y1)} {_f(r)}" size="{_f(r)}" '
                     f'material="duct" group="{cap_group}" contype="1" conaffinity="0"/>')
    lines += duct_body
    if hall is not None:                                   # ceiling lights over the track
        lx0, ly0, lx1, ly1 = track.bounds(0.0)
        for i, (fx, fy) in enumerate(((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))):
            lines.append(f'    <light name="ceiling{i}" pos="{_f(lx0 + fx * (lx1 - lx0))} {_f(ly0 + fy * (ly1 - ly0))} 4.5" dir="0 0 -1" '
                         'directional="false" diffuse=".35 .34 .32" specular=".1 .1 .1" attenuation="1 0.02 0" cutoff="80" castshadow="false"/>')
    half_l = 0.5 * CAR_LENGTH
    off = half_l - CAR_REAR_OVERHANG                       # box centre ahead of base_link
    for k in range(num_cars):
        lines += [f'    <body name="car{k}" pos="0 0 0">',
                  '      <freejoint/>',
                  f'      <geom name="car{k}" type="box" pos="{_f(off)} 0 {_f(0.5 * CAR_HEIGHT)}" '
                  f'size="{_f(half_l)} {_f(0.5 * CAR_WIDTH)} {_f(0.5 * CAR_HEIGHT)}" material="car" group="1" contype="2" conaffinity="3" mass="1"/>',
                  f'      <geom name="car{k}_detection_box" type="box" pos="{_f(DETECTION_BOX_CENTRE[0])} {_f(DETECTION_BOX_CENTRE[1])} {_f(DETECTION_BOX_CENTRE[2])}" '
                  f'size="{_f(0.5 * DETECTION_BOX_SIZE[0])} {_f(0.5 * DETECTION_BOX_SIZE[1])} {_f(0.5 * DETECTION_BOX_SIZE[2])}" material="car" group="1" '
                  'contype="2" conaffinity="3" mass="0.1"/>']
        if car_visual is not None:
            lines += car_visual.mjcf_car(k)
        if camera is not None:
            mx, my, mz = camera.mount
            cp = math.radians(camera.pitch_deg)               # pitched down: the image's up axis leans forward
            lines.append(f'      <camera name="car{k}_cam" pos="{_f(mx)} {_f(my)} {_f(BASE_LINK_HEIGHT + mz)}" '
                         f'xyaxes="0 -1 0 {_f(math.sin(cp))} 0 {_f(math.cos(cp))}" fovy="{_f(math.degrees(camera.vfov))}"/>')
        p = math.radians(16.0)                             # chase camera: 1.0 m behind, 0.45 m up, 16 deg down
        lines.append(f'      <camera name="car{k}_chase" pos="-1.0 0 0.45" xyaxes="0 -1 0 {_f(math.sin(p))} 0 {_f(math.cos(p))}" fovy="50"/>')
        lines.append('    </body>')
    lines += ['  </worldbody>', '</mujoco>']
    return "\n".join(lines)


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    """(w, x, y, z) of a rotation about z."""
    return math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)
