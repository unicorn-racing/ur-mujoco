"""Top-down pictures of a run (needs matplotlib and pillow): walls, cars, the ego car's scan."""
from __future__ import annotations

import math

import numpy as np

from .world import CAR_LENGTH, CAR_REAR_OVERHANG, CAR_WIDTH


def draw_topdown(env, obs, size_px: int = 480, scan: bool = True) -> np.ndarray:
    """RGB image (H, W, 3) of the track, the cars and the ego scan."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    t = env.track
    xmin, ymin, xmax, ymax = t.bounds(0.5)
    w, h = xmax - xmin, ymax - ymin
    fig = plt.figure(figsize=(size_px / 100 * w / max(w, h), size_px / 100 * h / max(w, h)), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal"); ax.axis("off")
    for bx, by, hx, hy, yaw in t.boxes:
        c, s = math.cos(yaw), math.sin(yaw)
        pts = [(bx + sx * hx * c - sy * hy * s, by + sx * hx * s + sy * hy * c) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        ax.add_patch(Polygon(pts, closed=True, color="0.25", lw=0))
    for x0, y0, x1, y1, r in t.capsules:
        ax.plot([x0, x1], [y0, y1], color="#f2c21a", lw=max(1.0, 2 * r / w * size_px * 0.72), solid_capstyle="round")
    if t.centerline is not None:
        c = np.vstack([t.centerline, t.centerline[:1]])
        ax.plot(c[:, 0], c[:, 1], color="0.75", lw=0.6, ls="--")
    xs, ys, ths = obs["poses_x"], obs["poses_y"], obs["poses_theta"]
    e = obs["ego_idx"]
    if scan and np.size(obs["scans"]) and env.lidar is not None:
        sp = env.lidar.spec
        r = obs["scans"][e]
        ok = np.isfinite(r) & (r < sp.range_max)
        a = ths[e] + sp.angles()
        mx = xs[e] + math.cos(ths[e]) * sp.mount[0]
        my = ys[e] + math.sin(ths[e]) * sp.mount[0]
        ax.scatter(mx + r[ok] * np.cos(a[ok]), my + r[ok] * np.sin(a[ok]), s=2.0, color="#e5484d", lw=0, zorder=4)
    for k in range(len(xs)):
        c, s = math.cos(ths[k]), math.sin(ths[k])
        f, b, hw = CAR_LENGTH - CAR_REAR_OVERHANG, -CAR_REAR_OVERHANG, 0.5 * CAR_WIDTH
        pts = [(xs[k] + px * c - py * s, ys[k] + px * s + py * c) for px, py in ((f, hw), (b, hw), (b, -hw), (f, -hw))]
        ax.add_patch(Polygon(pts, closed=True, color="#2f6fed" if k == e else "#7a7a7a", lw=0, zorder=5))
    ax.text(xmin + 0.02 * w, ymax - 0.04 * h, f"t {obs['time']:.2f} s  v {obs['linear_vels_x'][e]:.1f} m/s", fontsize=8)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def save_gif(frames, path: str, fps: int = 20) -> None:
    from PIL import Image
    ims = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True)
