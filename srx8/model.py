"""MJCF of the car on a test world. Geom groups: 0 road (wheel rays), 1 hull, 2 car visual, 3 walls / deck sides, 4 visual only, 5 floor."""
import json, math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from race import TARGET

ROAD, HULL, CAR, WALL, VIS, FLOOR = range(6)
PAINT = (".10 .45 .85 1", ".80 .12 .14 1", ".12 .60 .30 1", ".55 .25 .70 1", ".85 .85 .88 1")  # rivals
RAY_GROUPS = (ROAD, WALL, FLOOR)                                   # ranging sensors: everything solid except the own car


def build(folder, world="track", *, track=None, rivals=0, car_visual=True, light=(.8, .5), marks=False):
    """world: "track" = my_track_v2 (128 m, banks, bridge); "blocks" = walls and boxes on a plane; "bump" = plane with a 6 mm bump; "flat";
    "track_wall" = the track with 25 cm walls on both road edges. track: folder of another track (racing/tracks.py), default the one in folder.
    rivals: how many other cars to draw (bodies rival1, rival2, ...; the sensors place them)."""
    folder = Path(folder).resolve(); track = Path(track or folder).resolve(); root = ET.parse(folder / "srx_rl.xml").getroot(); add = ET.SubElement
    root.find("compiler").set("meshdir", str(folder)); root.find("compiler").set("texturedir", str(folder))
    asset, wb = root.find("asset"), root.find("worldbody"); car = wb.find("body")
    wheels = np.array(json.loads((folder / "params.json").read_text())["wheel"])
    add(car, "camera", name="chase", pos="-0.75 0 0.52", xyaxes="0 -1 0 0.42 0 0.9", fovy="55")       # only for videos
    vis = add(root, "visual"); add(vis, "headlight", ambient=f"{light[1]} " * 3, diffuse="0 0 0", specular="0 0 0")
    add(vis, "global", offwidth="1920", offheight="1080"); add(vis, "quality", shadowsize="8192")
    for g in car.findall("geom"):
        if g.get("name") == "hull": g.set("group", str(HULL)); continue
        if not car_visual: car.remove(g); continue
        g.set("group", str(CAR))
    for i in range(1, rivals + 1):
        b = add(wb, "body", name=f"rival{i}", mocap="true", pos=f"0 0 {-5 - i}")
        add(b, "geom", name=f"target@{i}", type="box", pos=" ".join(map(str, TARGET[0])), size=" ".join(map(str, TARGET[1])), rgba=PAINT[(i - 1) % len(PAINT)], group=str(CAR), contype="0", conaffinity="0")
        for g in car.findall("geom"):
            if g.get("group") == str(CAR): add(b, "geom", **dict(g.attrib, name=f"{g.get('name')}@{i}", rgba=PAINT[(i - 1) % len(PAINT)] if "gold" in g.get("name") else g.get("rgba")))
    add(asset, "texture", type="skybox", builtin="gradient", width="256", height="1536", rgb1=".32 .56 .72", rgb2=".76 .87 .93")
    add(wb, "light", directional="true", pos="0 0 10", dir="-0.505 0.505 -0.707", diffuse=f"{light[0]} " * 3, castshadow="true")
    def geom(name, group, rgba="1 1 1 1", solid=False, **k):
        return add(wb, "geom", name=name, group=str(group), rgba=rgba, contype=str(int(solid)), conaffinity=str(int(solid)), **k)
    def box(name, p, h, rgba, group=WALL):
        geom(name, group, rgba, group == WALL, type="box", pos=" ".join(map(str, p)), size=" ".join(map(str, h)))
    if world in ("track", "track_wall"):
        if world == "track_wall":
            for i, (v, f) in enumerate(walls(track)):
                add(asset, "mesh", name=f"wall{i}", vertex=" ".join(f"{x:.4f}" for x in v.ravel()), face=" ".join(map(str, f.ravel())), inertia="shell"); geom(f"wall{i}", WALL, ".9 .92 .94 1", type="mesh", mesh=f"wall{i}")
        add(asset, "texture", name="deck", type="2d", file=str(track / "deck_tex.png")); add(asset, "material", name="deck", texture="deck")
        add(asset, "texture", name="grid", type="2d", builtin="checker", rgb1=".62 .62 .58", rgb2=".52 .52 .49", width="512", height="512")
        add(asset, "material", name="grid", texture="grid", texrepeat="60 60")
        add(asset, "mesh", name="road", file=str(track / "road_top.obj"), inertia="shell"); add(asset, "mesh", name="sides", file=str(track / "sides.obj"), inertia="shell")   # shell: a flat track has no volume
        geom("road", ROAD, type="mesh", mesh="road", material="deck"); geom("sides", WALL, ".72 .62 .48 1", type="mesh", mesh="sides")
        geom("floor", FLOOR, type="plane", size="60 60 .1", pos="0 0 -0.002", material="grid")
    elif world == "bump":
        x = np.linspace(-2, 14, 801); z = .006 * np.exp(-((x - 2.5) / .19) ** 2); top = float(np.ptp(z)) + 1e-3
        el = np.tile((z - z.min()) / top, (3, 1))
        add(asset, "hfield", name="road", nrow="3", ncol="801", size=f"8 7 {top} .1", elevation=" ".join(f"{v:.7f}" for v in el.ravel()))
        geom("road", ROAD, ".22 .27 .31 1", type="hfield", hfield="road", pos="6 0 0")
    else:
        geom("road", ROAD, ".22 .27 .31 1", type="plane", size="60 60 .1")
    if world == "blocks":
        for i, x in enumerate([-1, 11]): box(f"end{i}", [x, 2, .38], [.08, 4, .38], ".9 .92 .94 1")
        for j, y in enumerate([-.85, 5]):
            for i in range(20): box(f"wall{j}_{i}", [-.75 + i * .5, y, .22], [.25, .09, .22], ".94 .3 .12 1" if i % 2 else ".9 .92 .97 1")
        for i, (x, y) in enumerate([(1.6, .69), (2.95, .13), (3.7, 1), (2.7, 2.45), (5, 2.5), (4, 4.2), (6, 3.38), (7.6, 4.5)]):
            box(f"block{i}", [x, y, .31], [.12, .12, .31], ".02 .59 .76 1")
    if marks:                                                         # thin lines every metre, only for videos
        for i in range(-4, 23): box(f"mx{i}", [i, 0, .0015], [.012, 12, .001], ".5 .56 .62 1", VIS)
        for i in range(-12, 13): box(f"my{i}", [9, i, .0015], [13, .012, .001], ".5 .56 .62 1", VIS)
        if world == "bump": box("bump_mark", [2.5, 0, .0065], [.02, 7, .001], ".95 .6 .1 1", VIS)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.vis.map.znear = .008 / m.stat.extent; m.vis.map.zfar = 60 / m.stat.extent
    return m


def walls(folder, height=.25, thick=.02, every=5):
    """Left and right wall of the closed track, standing on the (banked) road edge: [(vertices, faces), ...]."""
    return [w for lo, ln in Line(folder, "track").loops for w in _loop_walls(folder, lo, ln, height, thick, every)]


def _loop_walls(folder, lo, ln, height, thick, every):
    L = Line(folder, "track"); out = []; I = np.arange(lo, lo + ln, every); half = L.half[I][:, None]; R = np.zeros((len(I), 9))
    for k, i in enumerate(I): mujoco.mju_quat2Mat(R[k], L.pose(i, (0, 0, 0))[3:])
    R = R.reshape(-1, 3, 3); side, up, n = R[:, :, 1], R[:, :, 2], len(I)
    for s in (1, -1):
        v = np.stack([L.p[I] + side * s * (half + a) + up * b for a, b in ((0, -.01), (0, height), (thick, height), (thick, -.01))], 1).reshape(-1, 3); k = np.arange(n)[:, None] * 4; m = ((np.arange(n) + 1) % n)[:, None] * 4; c = np.arange(4)[None]; d = (c + 1) % 4
        f = np.concatenate([np.stack([k + c, k + d, m + d], -1), np.stack([k + c, m + d, m + c], -1)]).reshape(-1, 3); out.append((v, f if s > 0 else f[:, ::-1]))
    return out


def beams(spec):
    f = spec["fov"]; a = np.radians(np.linspace(-f / 2, f / 2, spec["columns"], endpoint=f < 360)); a, e = np.meshgrid(a, np.radians(spec["elevations"]))
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)


class Line:
    """Centre line and start poses. A straight line along x for the non-track worlds."""
    def __init__(self, folder, world):
        self.track = world in ("track", "track_wall")
        if self.track:
            c = json.loads((Path(folder) / "centerline.json").read_text()); self.ds = float(c["ds"]); self.width = float(c["width"])
            self.p = np.stack([c["x"], c["y"], c["z"]], 1); self.yaw, self.pitch, self.bank = (np.array(c[k]) for k in ("yaw", "pitch", "bank"))
        else:
            self.ds, self.width = .02, 1.; x = np.arange(500) * .02; self.p = np.stack([x, 0 * x, 0 * x], 1); self.yaw = self.pitch = self.bank = 0 * x
        self.n = len(self.p); self.loops = c.get("loops") if self.track else None                # several tracks in one world: [[first point, number of points], ...] (racing/tracks.py join)
        self.loops = self.loops or [[0, self.n]]; self.lo, self.ln = (np.concatenate([np.full(k, v, np.int32) for v, k in ((l[a], l[1]) for l in self.loops)]) for a in (0, 1))
        self.half = np.concatenate([np.full(l[1], w / 2) for l, w in zip(self.loops, c.get("widths", [self.width] * len(self.loops)) if self.track else [self.width])])   # half road width at every point
        self.length = self.n * self.ds

    def pose(self, i, com):
        cz, sz, cy, sy, cx, sx = [f(v) for v in (self.yaw[i], -self.pitch[i], -self.bank[i]) for f in (math.cos, math.sin)]
        R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel())
        return np.r_[self.p[i] - R @ np.array([com[0], com[1], 0.0]), q]
