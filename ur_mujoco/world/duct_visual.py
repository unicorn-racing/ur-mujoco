"""What a duct looks like (render only; contacts and the lidar use the capsule chain): a fabric tube that bulges a little
between its hoops, with dark hoop bands every 10 cm. Ported from sim-isaac ``unicorn_sim/worlds/duct/geometry.py``
(``tube_mesh``, ``rib_mesh``, commit c2caa53) with per-vertex texture coordinates (MuJoCo inline meshes) instead of
per-face ones; colours from sim-isaac's duct (fabric (0.78, 0.60, 0.05), hoops (0.03, 0.03, 0.03)).
"""
from __future__ import annotations

import math

import numpy as np

CLOTH_RGB = (0.78, 0.60, 0.05)
HOOP_RGB = (0.03, 0.03, 0.03)


def _stations(points, closed: bool, spacing: float) -> np.ndarray:
    """(N, 3) x, y, heading every ``spacing`` along the axis (closed: no duplicate end station)."""
    p = np.asarray(points, dtype=np.float64)
    if closed and np.linalg.norm(p[0] - p[-1]) > 1e-9:
        p = np.vstack([p, p[:1]])
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(math.ceil(s[-1] / spacing)))
    q = np.linspace(0.0, s[-1], n + 1)
    xy = np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], -1)
    if closed:
        xy = xy[:-1]
        d = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
    else:
        d = np.gradient(xy, axis=0)
    return np.column_stack([xy, np.arctan2(d[:, 1], d[:, 0])])


def tube(points, closed: bool, diameter: float = 0.4, spacing: float = 0.05, n_around: int = 20, bulge: float = 0.008,
         period: float = 0.1, uv_tile: float = 0.04):
    """Vertices (V, 3), triangles (F, 3) facing outwards, texture coordinates (V, 2) in units of ``uv_tile`` metres."""
    st = _stations(points, closed, spacing)
    if closed:
        st = np.vstack([st, st[:1]])                       # repeat the first ring at the end: the texture seam
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(st[:, :2], axis=0).T))])
    r0 = 0.5 * diameter
    r = r0 + bulge * np.sin(np.pi * ((s / period) % 1.0)) ** 2
    ang = np.linspace(0.0, 2.0 * np.pi, n_around + 1)      # last column repeats the first: the seam around
    nx, ny = -np.sin(st[:, 2]), np.cos(st[:, 2])
    ca, sa = np.cos(ang), np.sin(ang)
    v = np.stack([st[:, 0:1] + r[:, None] * ca * nx[:, None], st[:, 1:2] + r[:, None] * ca * ny[:, None],
                  r0 + r[:, None] * sa[None, :]], -1).reshape(-1, 3)
    m = n_around + 1
    i, j = np.meshgrid(np.arange(len(st) - 1), np.arange(n_around), indexing="ij")
    a, b, c, d = i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j
    f = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    uv = np.stack(np.meshgrid(s / uv_tile, ang * r0 / uv_tile, indexing="ij")[::-1], -1).reshape(-1, 2)
    return v, _outwards(v, f, st, r0), uv


def hoops(points, closed: bool, diameter: float = 0.4, period: float = 0.1, width: float = 0.006, proud: float = 0.004,
          n_around: int = 20):
    """Thin dark bands every ``period``, ``proud`` outside the tube: vertices (V, 3), triangles (F, 3)."""
    st = _stations(points, closed, period)
    r = 0.5 * diameter + proud
    ang = np.linspace(0.0, 2.0 * np.pi, n_around, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    vs, fs = [], []
    for k, (x, y, h) in enumerate(st):
        tx, ty, nx, ny = math.cos(h), math.sin(h), -math.sin(h), math.cos(h)
        for off in (-0.5 * width, 0.5 * width):
            vs.append(np.stack([x + off * tx + r * ca * nx, y + off * ty + r * ca * ny, 0.5 * diameter + r * sa], -1))
        base, j = 2 * k * n_around, np.arange(n_around)
        a, b = base + j, base + (j + 1) % n_around
        c, d = b + n_around, a + n_around
        fs.append(np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)]))
    v = np.concatenate(vs)
    return v, _outwards(v, np.concatenate(fs), st, 0.5 * diameter)


def _outwards(v, f, st, zc):
    """Wind the triangles so they face away from the duct axis (which way depends on the run's direction)."""
    t = v[f[:200]]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    c = t.mean(axis=1)
    k = np.argmin(np.hypot(st[:, 0][None, :] - c[:, 0:1], st[:, 1][None, :] - c[:, 1:2]), axis=1)
    out = c - np.column_stack([st[k, 0], st[k, 1], np.full(len(c), zc)])
    return f if np.sum(np.einsum("ij,ij->i", n, out)) > 0 else f[:, ::-1].copy()


def _arr(a, fmt):
    return " ".join(fmt % x for x in np.asarray(a).reshape(-1))


def mjcf(runs, diameter: float) -> tuple[list[str], list[str]]:
    """(asset lines, worldbody lines) for the ducts of a track: tube and hoop meshes per run, render-only (group 4)."""
    assets = ['    <texture name="duct_weave" type="2d" file="{weave}"/>',
              f'    <material name="duct_cloth" texture="duct_weave" rgba="{CLOTH_RGB[0]} {CLOTH_RGB[1]} {CLOTH_RGB[2]} 1" specular="0.05" shininess="0.1"/>',
              f'    <material name="duct_hoop" rgba="{HOOP_RGB[0]} {HOOP_RGB[1]} {HOOP_RGB[2]} 1" specular="0.3" shininess="0.4"/>']
    body = []
    for k, (pts, closed) in enumerate(runs):
        v, f, uv = tube(pts, closed, diameter)
        assets.append(f'    <mesh name="duct_tube{k}" vertex="{_arr(v, "%.4f")}" face="{_arr(f, "%d")}" texcoord="{_arr(uv, "%.4f")}" inertia="shell"/>')
        hv, hf = hoops(pts, closed, diameter)
        assets.append(f'    <mesh name="duct_hoops{k}" vertex="{_arr(hv, "%.4f")}" face="{_arr(hf, "%d")}" inertia="shell"/>')
        body.append(f'    <geom type="mesh" mesh="duct_tube{k}" material="duct_cloth" group="4" contype="0" conaffinity="0"/>')
        body.append(f'    <geom type="mesh" mesh="duct_hoops{k}" material="duct_hoop" group="4" contype="0" conaffinity="0"/>')
    return assets, body
