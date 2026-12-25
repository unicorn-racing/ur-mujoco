"""Tracks: the walls a car can hit and a lidar can see, in the map frame (x, y in metres, z up).

A :class:`Track` holds two kinds of wall pieces, both standing on the floor:

* boxes ``(cx, cy, half_x, half_y, yaw)`` with a common height, e.g. the occupied cells of a map_server map;
* capsules ``(x0, y0, x1, y1, radius)`` lying on the floor (axis at z = radius), e.g. the flex ducts of a duct track.

Loaders:

* :meth:`Track.from_map_yaml` - an occupancy-grid map in the map_server file format (``<name>.yaml`` + image), as f1tenth_gym uses; no ROS needed.
  Occupied cells (``(255 - value) / 255 > occupied_thresh``, unknown = free) become boxes; runs of cells are merged into
  rectangles, so the walls cover exactly the occupied cells.
* :meth:`Track.from_duct_layout` - a duct ``track.json`` (``runs`` = duct axes, optional ``centerline``), as in sim-isaac.
* :meth:`Track.from_polylines` - walls along polylines with a thickness.
* :func:`builtin` - the tracks shipped with ur-mujoco (``"f"``, ``"hall_oval_v1"``).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tracks")


@dataclass
class Track:
    name: str
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))
    """(N, 5): centre x, centre y, half size x, half size y, yaw [m, m, m, m, rad]."""
    capsules: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))
    """(M, 5): x0, y0, x1, y1, radius [m]; lying on the floor."""
    wall_height: float = 0.3
    """Height of the boxes [m]."""
    centerline: np.ndarray | None = None
    """(K, 2) closed centre line of the lane, if known."""
    start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Default start (x, y, yaw) of the car's rear-axle centre."""
    duct_runs: list | None = None
    """Duct axes ``[(points (K, 2), closed), ...]`` and :attr:`duct_diameter`, for drawing the ducts (duct tracks only)."""
    duct_diameter: float = 0.4
    hall: dict | None = None
    """Where the track lies in a hall: ``{"name": "hall_v2", "transform": (x, y, yaw)}`` (track frame in the hall frame)."""

    # ------------------------------------------------------------------ loaders
    @classmethod
    def from_map_yaml(cls, yaml_path: str, wall_height: float = 0.3, start_pose=None) -> "Track":
        import yaml
        from PIL import Image

        with open(yaml_path, encoding="utf-8") as f:
            meta = yaml.safe_load(f)
        img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), meta["image"])
        img = np.asarray(Image.open(img_path).convert("L"), dtype=np.float64)
        p = img / 255.0 if meta.get("negate", 0) else (255.0 - img) / 255.0
        occ = (p > float(meta.get("occupied_thresh", 0.65)))[::-1]          # row 0 at the bottom (y up)
        res = float(meta["resolution"])
        ox, oy, oyaw = (list(meta.get("origin", [0, 0, 0])) + [0, 0, 0])[:3]
        rects = occupied_rectangles(occ)                                      # (r0, c0, r1, c1) inclusive-exclusive
        c, s = math.cos(oyaw), math.sin(oyaw)
        boxes = []
        for r0, c0, r1, c1 in rects:
            lx, ly = 0.5 * (c0 + c1) * res, 0.5 * (r0 + r1) * res              # centre in the image's own frame
            boxes.append((ox + c * lx - s * ly, oy + s * lx + c * ly, 0.5 * (c1 - c0) * res, 0.5 * (r1 - r0) * res, oyaw))
        name = os.path.splitext(os.path.basename(yaml_path))[0]
        t = cls(name=name, boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 5), wall_height=wall_height)
        t.occupancy, t.resolution, t.origin = occ, res, (ox, oy, oyaw)
        if start_pose is not None:
            t.start_pose = tuple(float(v) for v in start_pose)
        return t

    @classmethod
    def from_duct_layout(cls, track_json: str, segment: float = 0.3, start_s: float = 0.0) -> "Track":
        """Ducts as chains of capsules (``segment`` long, radius = duct radius), as sim-isaac's collision shapes."""
        with open(track_json, encoding="utf-8") as f:
            d = json.load(f)
        radius = 0.5 * float(d.get("duct", {}).get("diameter", 0.4))
        caps, runs = [], []
        for run in d["runs"]:
            runs.append((np.asarray(run["points"], dtype=np.float64), bool(run.get("closed"))))
            pts = np.asarray(run["points"], dtype=np.float64)
            if run.get("closed") and np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
                pts = np.vstack([pts, pts[:1]])
            pts = resample_polyline(pts, segment)
            for a, b in zip(pts[:-1], pts[1:]):
                caps.append((a[0], a[1], b[0], b[1], radius))
        name = os.path.basename(track_json).split(".")[0]
        t = cls(name=name, capsules=np.asarray(caps, dtype=np.float64).reshape(-1, 5), duct_runs=runs, duct_diameter=2 * radius)
        if d.get("centerline"):
            t.centerline = np.asarray(d["centerline"], dtype=np.float64)
            t.start_pose = pose_on_polyline(t.centerline, start_s)
        return t

    @classmethod
    def from_polylines(cls, walls, thickness: float = 0.05, wall_height: float = 0.3, name: str = "polylines",
                       centerline=None, start_pose=(0.0, 0.0, 0.0)) -> "Track":
        """One box per polyline segment, centred on the segment."""
        boxes = []
        for w in walls:
            w = np.asarray(w, dtype=np.float64)
            for a, b in zip(w[:-1], w[1:]):
                d = b - a
                L = float(np.hypot(*d))
                if L < 1e-9:
                    continue
                boxes.append((0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * L + 0.5 * thickness, 0.5 * thickness, math.atan2(d[1], d[0])))
        return cls(name=name, boxes=np.asarray(boxes).reshape(-1, 5), wall_height=wall_height,
                   centerline=None if centerline is None else np.asarray(centerline, float), start_pose=tuple(start_pose))

    # ------------------------------------------------------------------ helpers
    def bounds(self, margin: float = 1.0) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) of all walls plus a margin."""
        pts = []
        if len(self.boxes):
            b = self.boxes
            c, s = np.cos(b[:, 4]), np.sin(b[:, 4])
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                pts.append(np.stack([b[:, 0] + sx * b[:, 2] * c - sy * b[:, 3] * s, b[:, 1] + sx * b[:, 2] * s + sy * b[:, 3] * c], -1))
        if len(self.capsules):
            r = self.capsules[:, 4:5]
            pts += [self.capsules[:, :2] - r, self.capsules[:, :2] + r, self.capsules[:, 2:4] - r, self.capsules[:, 2:4] + r]
        p = np.vstack(pts) if pts else np.zeros((1, 2))
        return (float(p[:, 0].min() - margin), float(p[:, 1].min() - margin), float(p[:, 0].max() + margin), float(p[:, 1].max() + margin))

def builtin(name: str) -> Track:
    """Tracks shipped with ur-mujoco: ``"f"`` (the racing stack's map f) and ``"hall_oval_v1"`` (duct oval)."""
    if name == "f":
        t = Track.from_map_yaml(os.path.join(DATA_DIR, "f", "f.yaml"))
        t.centerline = np.loadtxt(os.path.join(DATA_DIR, "f", "f_centerline.csv"), delimiter=",")[:, :2]
        t.start_pose = pose_on_polyline(t.centerline, 0.0)
        return t
    if name == "hall_oval_v1":
        import yaml
        t = Track.from_duct_layout(os.path.join(DATA_DIR, "hall_oval_v1", "hall_oval_v1.track.json"))
        with open(os.path.join(DATA_DIR, "hall_oval_v1", "hall_oval_v1.yaml"), encoding="utf-8") as f:
            place = yaml.safe_load(f)
        tr = place["transform"]
        t.hall = {"name": place["hall"], "transform": (tr["x"], tr["y"], math.radians(tr["yaw_deg"]))}
        return t
    raise ValueError(f"unknown track {name!r}: use 'f' or 'hall_oval_v1'")


def occupied_rectangles(occ: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Cover the True cells of a 2D grid exactly with rectangles (r0, c0, r1, c1), end-exclusive.

    Runs along each row; a run continues the rectangle above it when it has the same columns.
    """
    open_rects: dict[tuple[int, int], int] = {}          # (c0, c1) -> start row
    out = []
    H, W = occ.shape
    for r in range(H + 1):
        runs = set()
        if r < H:
            row = np.concatenate([[False], occ[r], [False]])
            d = np.flatnonzero(np.diff(row.astype(np.int8)))
            runs = set(zip(d[0::2].tolist(), d[1::2].tolist()))
        for key in list(open_rects):
            if key not in runs:
                out.append((open_rects.pop(key), key[0], r, key[1]))
        for key in runs:
            open_rects.setdefault(key, r)
    return out


def resample_polyline(pts: np.ndarray, spacing: float) -> np.ndarray:
    """Points every ``spacing`` along a polyline (end kept)."""
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(1, int(math.ceil(s[-1] / spacing)))
    q = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], -1)


def pose_on_polyline(pts: np.ndarray, s_query: float) -> tuple[float, float, float]:
    """(x, y, heading) at arc length ``s_query`` along a closed polyline."""
    p = np.vstack([pts, pts[:1]]) if np.linalg.norm(pts[0] - pts[-1]) > 1e-9 else pts
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    q = s_query % s[-1]
    i = int(np.clip(np.searchsorted(s, q, side="right") - 1, 0, len(seg) - 1))
    w = (q - s[i]) / max(seg[i], 1e-12)
    a, b = p[i], p[i + 1]
    x, y = a + w * (b - a)
    return float(x), float(y), float(math.atan2(b[1] - a[1], b[0] - a[0]))
