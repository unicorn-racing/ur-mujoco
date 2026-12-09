"""Camera on the car, rendered by MuJoCo (OpenGL).

Rendering needs an OpenGL context: on a Linux machine without a display set ``MUJOCO_GL=egl`` (GPU) or ``MUJOCO_GL=osmesa``
(software) before importing mujoco or ur_mujoco; on macOS and on a desktop the default works.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CameraSpec:
    name: str
    width: int = 640
    height: int = 480
    rate_hz: float = 25.0
    focal_length_mm: float = 5.0
    horizontal_aperture_mm: float = 20.955
    near: float = 0.01                 # m (sim-isaac 0.05 clips the floor at the bottom of the 115 deg view)
    far: float = 100.0
    mount: tuple[float, float, float] = (0.066, 0.0, 0.24)       # (x, y, z) from base_link [m]
    pitch_deg: float = 10.0                                       # looking forward, tilted down by this angle

    @property
    def hfov(self) -> float:
        return 2.0 * math.atan(0.5 * self.horizontal_aperture_mm / self.focal_length_mm)

    @property
    def vfov(self) -> float:
        return 2.0 * math.atan(0.5 * self.horizontal_aperture_mm * self.height / self.width / self.focal_length_mm)

    def intrinsics(self) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy) in pixels (square pixels, centred principal point)."""
        f = self.width * self.focal_length_mm / self.horizontal_aperture_mm
        return f, f, 0.5 * self.width, 0.5 * self.height

    def with_(self, **kw) -> "CameraSpec":
        return replace(self, **kw)


FRONT = CameraSpec("front")
"""The car's front camera: 640 x 480, 25 Hz, focal length 5 mm on a 20.955 mm horizontal aperture (about 129 deg
horizontal, 115 deg vertical field of view; sim-isaac UNICORN_5's lens). **Mount: provisional** - the real camera is
moving onto the front face of the detection box, looking forward and down so the car's own front and front wheels are in
the image. Until it is measured on the car, ur-mujoco uses the place racing-isaac-sim chose in Isaac (2026-11-29):
(0.066, 0, 0.24) m from base_link (on the box face, 2.6 cm below its top), 10 deg down. Replace with the measured mount."""

CAMERAS = {"front": FRONT}
