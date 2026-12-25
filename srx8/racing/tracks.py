"""Make a track folder for Env(track=...), racing.run(track=...) and the examples.

    python -m racing.tracks random OUT --seed 3 [--hills 0.3] [--bank 8] [--size 24 12] [--width 1.0] [--bridges]
    python -m racing.tracks file   OUT my_track.json        editor track (x y z yaw pitch bank), or a CSV: x,y[,z[,bank_deg]]
    python -m racing.tracks map    OUT map.yaml             occupancy map of a real track with an inner and an outer wall
    python -m racing.tracks join   OUT TRACK TRACK ...      several tracks side by side in one world, for training on all of them at once
    python -m racing.tracks show   OUT picture.png

OUT gets centerline.json (point every 2 cm), road_top.obj, sides.obj, deck_tex.png. The car files stay in ASSETS.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

DS = 0.02                                   # distance of the centre-line points, m
THICK = 0.04                                # deck thickness, m


def smooth(a, sigma):
    """Gaussian smoothing on a closed curve, sigma in points."""
    f = np.fft.rfft(a, axis=0)
    k = np.exp(-2 * (np.pi * np.fft.rfftfreq(len(a)) * sigma) ** 2)
    return np.fft.irfft(f * (k if a.ndim == 1 else k[:, None]), len(a), axis=0)


def centerline(xyz, bank=None, width=1.0):
    """Closed curve (n,3) and bank angle [rad, > 0: right edge higher] -> the dictionary Env reads."""
    xyz = np.asarray(xyz, float)
    if np.linalg.norm(xyz[0] - xyz[-1]) < 1e-6:
        xyz, bank = xyz[:-1], None if bank is None else np.asarray(bank)[:-1]
    bank = np.zeros(len(xyz)) if bank is None else np.asarray(bank, float)
    p = np.vstack([xyz, xyz[:1]])
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    curve, tilt = CubicSpline(t, p, bc_type="periodic"), CubicSpline(t, np.r_[bank, bank[0]], bc_type="periodic")
    fine = np.linspace(0, t[-1], 20 * len(p) + 20001)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve(fine), axis=0), axis=1))]
    n = int(round(length[-1] / DS))
    s = np.arange(n) * length[-1] / n
    u = np.interp(s, length, fine)
    q, d1, d2 = curve(u), curve(u, 1), curve(u, 2)
    flat = np.hypot(d1[:, 0], d1[:, 1])
    q[:, 2] -= q[:, 2].min()
    return dict(ds=float(length[-1] / n), width=float(width), thickness=THICK, bank_convention="bank>0: right edge higher",
                s=s.tolist(), x=q[:, 0].tolist(), y=q[:, 1].tolist(), z=q[:, 2].tolist(), yaw=np.arctan2(d1[:, 1], d1[:, 0]).tolist(),
                pitch=np.arctan2(d1[:, 2], flat).tolist(), bank=tilt(u).tolist(), kap=((d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / flat ** 3).tolist())


def frames(c):
    """Rotation matrices of the road surface along the centre line: columns forward, left, up (same as model.Line.pose)."""
    a, b, g = np.array(c["yaw"]), -np.array(c["pitch"]), -np.array(c["bank"])
    o, i = np.zeros(len(a)), np.ones(len(a))
    m = lambda *r: np.array(r).transpose(2, 0, 1)
    Rz = m([np.cos(a), -np.sin(a), o], [np.sin(a), np.cos(a), o], [o, o, i])
    Ry = m([np.cos(b), o, np.sin(b)], [o, i, o], [-np.sin(b), o, np.cos(b)])
    Rx = m([i, o, o], [o, np.cos(g), -np.sin(g)], [o, np.sin(g), np.cos(g)])
    return Rz @ Ry @ Rx


def strip(rows, flip=False):
    """Triangles between neighbouring rows of a closed ribbon: rows (n, m, 3)."""
    n, m = rows.shape[:2]
    i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    a, b = i * m + j, ((i + 1) % n) * m + j
    f = np.concatenate([np.stack([a, b + 1, b], -1), np.stack([a, a + 1, b + 1], -1)]).reshape(-1, 3)
    return f[:, ::-1] if flip else f


def posts(c, every=1.5, size=0.05, lowest=0.1):
    """Legs under the deck, in pairs, where the road is higher than `lowest`: (vertices, faces). None stands on a road below."""
    from scipy.spatial import cKDTree
    P, R, half = np.stack([c["x"], c["y"], c["z"]], 1), frames(c), c["width"] / 2
    i = np.arange(0, len(P), max(1, round(every / c["ds"])))
    feet = np.concatenate([P[i] + R[i, :, 1] * side * (half - size) - R[i, :, 2] * c["thickness"] for side in (1, -1)])
    feet = feet[feet[:, 2] > lowest - c["thickness"]]
    near = cKDTree(P[:, :2]).query_ball_point(feet[:, :2], half + 0.15)
    feet = np.array([q for q, n in zip(feet, near) if not (P[n, 2] < q[2] - 0.2).any()]).reshape(-1, 3)
    corner = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2
    v = np.concatenate([np.concatenate([np.c_[q[:2] + corner, np.full(4, z)] for z in (0, q[2])]) for q in feet]) if len(feet) else np.zeros((0, 3))
    side = np.array([[k, (k + 1) % 4, (k + 1) % 4 + 4] for k in range(4)] + [[k, (k + 1) % 4 + 4, k + 4] for k in range(4)])
    return v, (side + 8 * np.arange(len(feet))[:, None, None]).reshape(-1, 3)


def write_meshes(out, c, across=9, every=2):
    P, R = np.stack([c["x"], c["y"], c["z"]], 1), frames(c)
    pick = np.arange(0, len(P), every)
    P, R, s = P[pick], R[pick], np.array(c["s"])[pick]
    y = np.linspace(c["width"] / 2, -c["width"] / 2, across)                       # left edge first
    top = P[:, None] + R[:, None, :, 1] * y[None, :, None]
    f = strip(top, flip=True)
    n = np.cross(top.reshape(-1, 3)[f[:, 1]] - top.reshape(-1, 3)[f[:, 0]], top.reshape(-1, 3)[f[:, 2]] - top.reshape(-1, 3)[f[:, 0]])
    if n[:, 2].mean() < 0:
        f = f[:, ::-1]
    # texture: u across, v along in metres. The last row meets v = 0 again, so give the seam its own row of vertices.
    laps = max(1, round(s[-1] + s[1]))
    v = np.r_[s, s[-1] + s[1]] * laps / (s[-1] + s[1])
    uv = np.stack(np.meshgrid(v, np.linspace(0, 1, across), indexing="ij"), -1).reshape(-1, 2)[:, ::-1]
    verts = np.vstack([top.reshape(-1, 3), top[0]])
    last = (f.max(1) >= (len(P) - 1) * across) & (f.min(1) < across)
    f[last] = np.where(f[last] < across, f[last] + len(P) * across, f[last])
    with open(out / "road_top.obj", "w") as o:
        o.writelines("v %.5f %.5f %.5f\n" % tuple(q) for q in verts)
        o.writelines("vt %.5f %.5f\n" % tuple(q) for q in uv)
        o.writelines("f %d/%d %d/%d %d/%d\n" % tuple(np.repeat(t + 1, 2)) for t in f)
    down = R[:, :, 2] * c["thickness"]
    left, right = top[:, 0], top[:, -1]
    ring = np.stack([left, left - down, right - down, right], 1)                    # outside faces of the deck
    g = strip(ring)
    a, b, d = ring.reshape(-1, 3)[g[0]]
    if np.dot(np.cross(b - a, d - a), R[0, :, 1]) < 0:                              # first quad is the left side: it must face left
        g = g[:, ::-1]
    legs, feet = posts(c)
    with open(out / "sides.obj", "w") as o:
        o.writelines("v %.5f %.5f %.5f\n" % tuple(q) for q in np.vstack([ring.reshape(-1, 3), legs]))
        o.writelines("f %d %d %d\n" % tuple(t + 1) for t in np.vstack([g, feet + 4 * len(ring)]))


def texture(path):
    """Asphalt with white edge lines and a dashed centre line, 1 m of road."""
    from PIL import Image
    a = np.full((512, 512, 3), (48, 50, 58), np.int16) + np.random.default_rng(0).integers(-4, 5, (512, 512, 1))
    a[:, :18], a[:, -18:] = 235, 235
    a[:256, 252:260] = 225
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(path)


def write(out, xyz, bank=None, width=1.0, lift=0.0):
    """lift: height of the lowest point of the road above the floor. A depth camera needs some (0.1 m) to see where the road ends."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = centerline(xyz, bank, width)
    c["z"] = [z + lift for z in c["z"]]
    (out / "centerline.json").write_text(json.dumps(c))
    write_meshes(out, c)
    texture(out / "deck_tex.png")
    k = np.abs(c["kap"]).max()
    info = dict(length_m=round(c["ds"] * len(c["x"]), 1), tightest_radius_m=round(1 / max(k, 1e-6), 2), height_m=round(max(c["z"]) - lift, 2),
                steepest_deg=round(math.degrees(np.abs(c["pitch"]).max()), 1), most_bank_deg=round(math.degrees(np.abs(c["bank"]).max()), 1), width_m=width)
    print(json.dumps(info))
    return info


def join(out, folders, gap=2.0):
    """Several tracks side by side in one world. Every car stays on its own loop (centerline.json "loops"); starts are spread over all tracks."""
    out, C = Path(out), [json.loads((Path(f) / "centerline.json").read_text()) for f in folders]
    out.mkdir(parents=True, exist_ok=True)
    cols, cell = math.ceil(math.sqrt(len(C))), [max(np.ptp(c[k]) for c in C) + max(c["width"] for c in C) + gap for k in "xy"]
    all_, loops, first = {k: [] for k in ("s", "x", "y", "z", "yaw", "pitch", "bank", "kap")}, [], 0
    text = {f: [[], [], []] for f in ("road_top.obj", "sides.obj")}
    count = {f: [0, 0] for f in text}
    for i, (c, folder) in enumerate(zip(C, folders)):
        move = [(np.array([i % cols, i // cols][a]) - (cols - 1) / 2) * cell[a] - (min(c[k]) + max(c[k])) / 2 for a, k in enumerate("xy")]
        for k in all_:
            all_[k] += (np.array(c[k]) + (move["xy".index(k)] if k in "xy" else 0)).tolist()
        loops.append([first, len(c["x"])])
        first += len(c["x"])
        for f in text:
            nv, nt = count[f]
            for line in (Path(folder) / f).read_text().splitlines():
                key, *w = line.split()
                if key == "v":
                    text[f][0].append("v %.5f %.5f %s" % (float(w[0]) + move[0], float(w[1]) + move[1], w[2]))
                elif key == "vt":
                    text[f][1].append(line)
                elif key == "f":
                    text[f][2].append("f " + " ".join("/".join(str(int(x) + (nv, nt)[j]) for j, x in enumerate(q.split("/"))) for q in w))
            count[f] = [len(text[f][0]), len(text[f][1])]
    for f, parts in text.items():
        (out / f).write_text("\n".join(l for p in parts for l in p) + "\n")
    (out / "centerline.json").write_text(json.dumps(dict(C[0], ds=float(np.mean([c["ds"] for c in C])), loops=loops, widths=[c["width"] for c in C], **all_)))
    texture(out / "deck_tex.png")
    print(json.dumps(dict(tracks=len(C), length_m=round(sum(len(c["x"]) * c["ds"] for c in C), 1))))


# ---- where a centre line comes from
def random_curve(seed, size=(24.0, 12.0), hills=0.0, bank_deg=0.0, width=1.0, min_radius=0.9):
    """A closed track that never crosses itself: smooth random star shape, rejected until it is wide enough everywhere."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 1500, endpoint=False)
    for _ in range(5000):
        k = np.arange(2, 8)
        r = 1 + sum(a * np.cos(i * t + p) for i, a, p in zip(k, rng.normal(0, 0.42, len(k)) / k ** 0.6, rng.uniform(0, 2 * np.pi, len(k))))
        if r.min() < 0.25:
            continue
        xy = np.stack([r * np.cos(t), r * np.sin(t)], 1)
        xy = (xy - xy.min(0)) / np.ptp(xy, axis=0) * np.subtract(size, width)
        c = centerline(np.c_[xy, 0 * t])
        if np.abs(c["kap"]).max() > 1 / min_radius:
            continue
        p, s = np.stack([c["x"], c["y"]], 1)[::5], np.array(c["s"])[::5]
        a, b = cKDTree(p).query_pairs(width + 0.4, output_type="ndarray").T
        gap = np.abs(s[a] - s[b])
        if (np.minimum(gap, len(c["x"]) * c["ds"] - gap) > 2.5 * width + 1).any():
            continue                                                               # two parts of the road too close
        z = sum(rng.normal() / i * np.cos(i * t + rng.uniform(0, 6.3)) for i in (1, 2, 3, 4))
        z = (z - z.min()) / np.ptp(z) * hills
        kap = np.interp(np.linspace(0, 1, len(t), endpoint=False), np.linspace(0, 1, len(c["kap"]), endpoint=False), c["kap"])
        return np.c_[xy, z], np.radians(bank_deg) * np.clip(smooth(kap, 25) * min_radius * 1.3, -1, 1)
    raise RuntimeError("no valid track found: make the size bigger or the width smaller")


def random_bridges(seed, size=(20.0, 12.0), hills=0.6, bank_deg=0.0, width=1.0, min_radius=0.9, clear=0.5, steepest=11.0):
    """A closed track that crosses over itself on bridges. clear: least height between two roads, m."""
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 1500, endpoint=False)
    for _ in range(40000):
        k = np.arange(1, 5)                                                        # few waves: roads that cross, not wiggle
        a = rng.normal(0, 1, (2, 2, len(k))) / k ** 1.5
        xy = np.stack([(a[d, 0, :, None] * np.cos(k[:, None] * t) + a[d, 1, :, None] * np.sin(k[:, None] * t)).sum(0) for d in (0, 1)], 1)
        xy = (xy - xy.min(0)) / np.ptp(xy, axis=0) * np.subtract(size, width)
        d1, d2 = np.gradient(xy, t, axis=0), np.gradient(np.gradient(xy, t, axis=0), t, axis=0)
        if (np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3)[3:-3].max() > 1 / min_radius:
            continue
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T))]
        length, s = s[-1], s[:-1]
        i, j = cKDTree(xy).query_pairs(width + 0.4, output_type="ndarray").T
        gap = np.abs(s[i] - s[j])
        far = np.minimum(gap, length - gap) > 2.5 * width + 1
        i, j = np.minimum(i, j)[far], np.maximum(i, j)[far]
        if not len(i):
            continue                                                               # no crossing at all
        # one place per crossing: the closest pair, then everything around it is taken out
        crossings, left, near = [], np.ones(len(i), bool), np.hypot(*(xy[i] - xy[j]).T)
        while left.any():
            m = np.flatnonzero(left)[near[left].argmin()]
            crossings.append((i[m], j[m], near[m]))
            left &= (np.abs(s[i] - s[i[m]]) > 2.5) | (np.abs(s[j] - s[j[m]]) > 2.5)
        if len(crossings) > 6 or max(c[2] for c in crossings) > 0.1:                # two roads side by side, not a crossing
            continue
        up = rng.random(len(crossings)) < 0.5
        at = np.array([v for (a_, b_, _), u in zip(crossings, up) for v in ((s[a_], clear + 0.1 if u else 0), (s[b_], 0 if u else clear + 0.1))])
        at = at[at[:, 0].argsort()]
        if np.diff(np.r_[at[:, 0], at[0, 0] + length]).min() < 2.5:
            continue
        z = PchipInterpolator(np.r_[at[-3:, 0] - length, at[:, 0], at[:3, 0] + length], np.r_[at[-3:, 1], at[:, 1], at[:3, 1]])(s) if len(at) > 2 else \
            (clear + 0.1) / 2 * (1 + np.cos((s - at[at[:, 1].argmax(), 0]) / length * 2 * np.pi))
        wave = sum(rng.normal() / q * np.cos(q * t + rng.uniform(0, 6.3)) for q in (1, 2, 3))
        even = np.linspace(0, length, len(s), endpoint=False)                      # smooth over metres, not over curve points
        z = np.interp(s, even, smooth(np.interp(even, s, z + (wave - wave.min()) / np.ptp(wave) * max(hills - clear, 0)), 0.5 / length * len(s)), period=length)
        if np.abs(z[i] - z[j]).min() < clear - 0.08 or np.degrees(np.arctan(np.abs(np.gradient(z, s)[3:-3]).max())) > steepest:
            continue
        c = centerline(np.c_[xy, z])
        kap = np.interp(s, c["s"], smooth(np.array(c["kap"]), 25))
        return np.c_[xy, z], np.radians(bank_deg) * np.clip(kap * min_radius * 1.3, -1, 1)
    raise RuntimeError("no valid track found: make the size bigger")


def read_file(path):
    """(xyz, bank, width) from an editor JSON or a CSV."""
    path = Path(path)
    if path.suffix == ".json":
        c = json.loads(path.read_text(encoding="utf-8"))
        return np.stack([c["x"], c["y"], c["z"]], 1), np.array(c.get("bank", [0] * len(c["x"]))), float(c.get("width", 1))
    rows = [r.replace(";", ",").split(",") for r in path.read_text(encoding="utf-8").splitlines() if r.strip() and not r.lstrip().startswith(("#", "x"))]
    a = np.array([[float(v) for v in r if v.strip()] for r in rows])
    return np.c_[a[:, :2], a[:, 2] if a.shape[1] > 2 else np.zeros(len(a))], np.radians(a[:, 3]) if a.shape[1] > 3 else None, 1.0


def read_map(path):
    """Centre line of the ring-shaped free space of a ROS map (.yaml + image). Returns (xyz, None, width): the middle between the walls."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import yaml
    from PIL import Image
    from scipy import ndimage as nd
    path = Path(path)
    y = yaml.safe_load(path.read_text(encoding="utf-8"))
    res, origin = float(y["resolution"]), y["origin"]
    a = np.array(Image.open(path.parent / y["image"]).convert("L"))[::-1] / 255.0                    # row 0 = lowest y
    occupied = a if y.get("negate", 0) else 1 - a
    lab, n = nd.label(occupied < y["free_thresh"])
    free = lab == 1 + np.argmax(nd.sum_labels(np.ones_like(a), lab, np.arange(1, n + 1)))
    lab, n = nd.label(np.pad(~free, 1, constant_values=True))                                                # 1 = outside, others = islands
    lab = lab[1:-1, 1:-1]
    outside = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    size = nd.sum_labels(np.ones_like(a), lab, np.arange(n + 1))
    size[outside], size[0] = 0, 0                                                                          # label 0 is the road itself
    if size.max() * res ** 2 < 0.5:
        raise SystemExit("this map has no closed track: no inner wall with an area of 0.5 m2 or more was found")
    inner = nd.distance_transform_edt(lab != np.argmax(size)) * res
    outer = nd.distance_transform_edt(~np.isin(lab, outside)) * res
    line = max(plt.contour(inner - outer, levels=[0]).allsegs[0], key=len)
    plt.close("all")
    ij = np.clip(np.round(line).astype(int), 0, np.array(a.shape)[::-1] - 1)
    width = float(np.percentile((inner + outer)[ij[:, 1], ij[:, 0]], 5))
    if width < 0.45:
        raise SystemExit(f"this map has no closed track: the gap between the inner and the outer wall is only {width:.2f} m somewhere")
    keep = np.linspace(0, len(line) - 1, max(40, int(len(line) * res / 0.1)), endpoint=False).astype(int)
    raw = (line[keep] + 0.5) * res + origin[:2]
    for sigma in np.arange(0.25, 3, 0.05):                                                                   # smooth just enough for a drivable radius
        xy = smooth(raw, sigma / 0.1)
        radius = 1 / np.abs(centerline(np.c_[xy, 0 * xy[:, 0]])["kap"]).max()
        if radius > 0.8:
            break
    width = min(width - 2 * np.linalg.norm(xy - raw, axis=1).max(), 1.9 * radius)                            # stay between the walls, and no fold inside the corners
    return np.c_[xy, 0 * xy[:, 0]], None, round(width, 2)


def show(folder, picture):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = json.loads((Path(folder) / "centerline.json").read_text())
    R, P = frames(c), np.stack([c["x"], c["y"], c["z"]], 1)
    fig, ax = plt.subplots(figsize=(9, 6))
    for s in (1, -1):
        e = P + s * c["width"] / 2 * R[:, :, 1]
        ax.plot(e[:, 0], e[:, 1], color="0.55", lw=1)
    h = ax.scatter(P[::10, 0], P[::10, 1], c=P[::10, 2], s=6, cmap="viridis")
    ax.annotate("start", P[0, :2], P[60, :2] + [0, .6], arrowprops=dict(arrowstyle="->"))
    fig.colorbar(h, label="height [m]", shrink=.7)
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=f"{len(P) * c['ds']:.0f} m, width {c['width']} m")
    fig.tight_layout()
    fig.savefig(picture, dpi=110)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("kind", choices=("random", "file", "map", "join", "show"))
    a.add_argument("out")
    a.add_argument("source", nargs="*")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--size", type=float, nargs=2, default=(24, 12))
    a.add_argument("--hills", type=float, default=0, help="height difference [m]")
    a.add_argument("--bank", type=float, default=0, help="bank in the tightest corners [deg]")
    a.add_argument("--bridges", action="store_true", help="the road crosses over itself")
    a.add_argument("--lift", type=float, default=0, help="raise the whole road above the floor [m], for depth driving without walls")
    a.add_argument("--width", type=float, help="road width [m]")
    a = a.parse_args()
    if a.kind == "random":
        write(a.out, *(random_bridges if a.bridges else random_curve)(a.seed, a.size, a.hills, a.bank, a.width or 1.0), a.width or 1.0, a.lift)
    elif a.kind == "join":
        join(a.out, a.source)
    elif a.kind == "show":
        show(a.out, a.source[0] if a.source else "track.png")
    else:
        xyz, bank, width = (read_map if a.kind == "map" else read_file)(a.source[0])
        write(a.out, xyz, bank, a.width or width, a.lift)
