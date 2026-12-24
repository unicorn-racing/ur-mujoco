"""Driving without a map: choose the steering arc that stays furthest away from the obstacle points around the car.

Input: points (N, M, 2) in the car frame (LiDAR hits, or road edges found in a depth picture). Runs for N cars at once (torch).
"""
import torch


def clearest_arc(points, valid, reach=1.4, arcs=41, bend=1.0, enough=0.6):
    """Steering curvature (N) [1/m] and how far [m] that arc is free. points of walls or road edges, valid (N, M) bool.
    reach: length of the arcs [m]. bend: tightest curvature [1/m]. enough: more clearance than this does not count [m]."""
    curvature = torch.linspace(-bend, bend, arcs, device=points.device)
    way = torch.arange(0.15, reach + 0.01, 0.1, device=points.device)
    a = curvature[:, None] * way
    small = a.abs() < 1e-3
    safe = torch.where(small, 1.0, curvature[:, None])
    x = torch.where(small, way, torch.sin(a) / safe)
    y = torch.where(small, a * way / 2, (1 - torch.cos(a)) / safe)
    path = torch.stack([x, y], -1)                                                         # (A, S, 2) points along every arc
    gap = torch.cdist(path.reshape(1, -1, 2).expand(len(points), -1, -1), torch.where(valid[..., None], points, 1e3))
    gap = gap.amin(2).view(len(points), arcs, len(way)).clamp(max=enough)
    gap = torch.cummin(gap, 2).values                                                      # behind a wall nothing is free any more
    value = gap.mean(2) - 0.002 * curvature.abs()
    best = value.argmax(1)
    # a parabola through the best arc and its neighbours gives a value between the arcs
    b = best.clamp(1, arcs - 2)
    left, mid, right = (value.gather(1, (b + k)[:, None])[:, 0] for k in (-1, 0, 1))
    shift = ((left - right) / (2 * (left - 2 * mid + right)).clamp(max=-1e-6)).clamp(-1, 1)
    free = (gap[torch.arange(len(points)), best] > 0.1).sum(1) * 0.1
    return curvature[b] + shift * (curvature[1] - curvature[0]), free


def scan_points(scan, spec):
    """2D LiDAR ranges (N, 361) -> points in the car frame, and which beams hit something."""
    angle = torch.deg2rad(torch.linspace(-spec["fov"] / 2, spec["fov"] / 2, spec["columns"], device=scan.device))
    xy = torch.stack([spec["xyz"][0] + scan * torch.cos(angle), scan * torch.sin(angle)], -1)
    return xy, scan < spec["max"] - 0.1
