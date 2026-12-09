"""Convert the car from sim-assets (USD) into the meshes ur-mujoco draws (OBJ, decimated) with its wheels as parts.

    pip install -e ".[tools]"      # usd-core, fast-simplification
    python tools/convert_car.py <sim-assets checkout> [--car UNICORN_5] [--triangles 40000] [--out DIR]

Writes ``DIR/car_<car>/`` (default DIR: ``$UR_MUJOCO_ASSETS`` or ``~/.local/share/ur-mujoco``):

* ``meshes/body_<material>.obj``: the chassis and everything on it, merged per material;
* ``meshes/<fl|fr|rl|rr>_wheel.obj``: each wheel, relative to its centre (so ur-mujoco can steer and spin it);
* ``car.json``: parts, wheel centres, materials (colour), outline, and where it came from;
* ``NOTICE``: what is in the folder and under which terms.

Third-party CAD: the camera (SENSING SG2), Livox Mid-360 and ASUS NUC 14 Pro meshes of sim-assets have no confirmed
permission to redistribute (sim-assets NOTICE.md). By default they are left out and replaced by plain stand-ins made
here (a box for the NUC and the camera, a cylinder for the Mid-360) with their outline and main colour; ``--third-party``
keeps the original meshes, for local use only.

Frame: ur-mujoco's car frame, x forward, y left, z up, origin on the floor under the rear-axle centre (``base_link`` is
``WHEEL_RADIUS`` above it). The USD's base_link is moved with sim-isaac's UNICORN_5 constants below. Meshes are welded
and decimated to about ``--triangles`` in total (the CAD of the NUC, camera and lidar alone has ~500k), colours only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess

import numpy as np

# sim-isaac unicorn_sim/vehicles/UNICORN_5.py (c2caa53)
REAR_AXLE_X, AXLE_Z, WHEEL_RADIUS = -0.166, -0.036, 0.0525
WHEELS = ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")
# the RoboRacer detection box (sim-assets car/devices/detection_box), over the rear axle with its bottom 0.066 m above
# base_link (racing-isaac-sim 2026-11-29); its USD spans (0, 0, 0)-(130, 126.5, 205) mm
DETECTION_BOX_USD = "car/devices/detection_box/detection_box.usd"
DETECTION_BOX_OFFSET = (-0.065, -0.06325, WHEEL_RADIUS + 0.066)
LOGO_MAX_PX = 1024
# the front camera's provisional mount (ur-mujoco sensors/camera.py FRONT): on the box face, 0.24 m above base_link.
# The camera's stand-in is drawn there, its back on the box face; the real camera is moving there (not measured yet).
CAMERA_MOUNT_X, CAMERA_MOUNT_Z = 0.065, WHEEL_RADIUS + 0.24
DEVICES = {  # path part -> (name, stand-in shape, credit and terms from sim-assets NOTICE.md)
    "/base_link/NUC14PRO_slim/": ("nuc", "box", "ASUS NUC 14 Pro (slim): NUC 14 Pro model (c) ASUSTeK; ASUS public chassis STEP, no redistribution permission stated"),
    "/base_link/lidar/": ("mid360", "cylinder", "Livox Mid-360: Livox Mid-360 3D model (c) Livox; Livox website terms, no redistribution permission"),
    "/base_link/cam/": ("camera", "box", "SENSING SG2-AR0233C-5200-G2A-H100F1A camera: camera model (c) SENSING Technology; all rights reserved"),
}


def _device(path: str):
    for key, val in DEVICES.items():
        if key in path:
            return val
    return None


def _stand_in(shape: str, lo, hi, n: int = 24):
    """A box or an upright cylinder filling the outline (lo, hi): vertices, triangles (outwards)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    if shape == "box":
        v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
        f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        return v, f
    cx, cy, r = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.25 * ((x1 - x0) + (y1 - y0))
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], -1)
    v = np.vstack([np.column_stack([ring, np.full(n, z0)]), np.column_stack([ring, np.full(n, z1)]), [[cx, cy, z0], [cx, cy, z1]]])
    j, k = np.arange(n), (np.arange(n) + 1) % n
    side = np.concatenate([np.stack([j, k, k + n], -1), np.stack([j, k + n, j + n], -1)])
    caps = np.concatenate([np.stack([np.full(n, 2 * n), k, j], -1), np.stack([np.full(n, 2 * n + 1), j + n, k + n], -1)])
    return v, np.concatenate([side, caps])


def default_out() -> str:
    from ur_mujoco.world.hall import assets_root
    return assets_root()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")


def _shader_inputs(mat, UsdShade) -> dict:
    """Inputs of the material's surface shader: UsdPreviewSurface or Omniverse's OmniPBR (MDL)."""
    if not mat:
        return {}
    for out in mat.GetOutputs():
        if out.GetBaseName().split(":")[-1] != "surface":
            continue
        src = out.GetConnectedSource()
        if src:
            sh = UsdShade.Shader(src[0])
            return {i.GetBaseName(): i.Get() for i in sh.GetInputs() if not i.GetConnectedSource()}
    return {}


def material_of(mat, UsdShade, fallback=(0.3, 0.3, 0.3)):
    """(key, rgb, metallic, roughness); the key is the colour, so equal colours merge."""
    ins = _shader_inputs(mat, UsdShade)
    rgb = ins.get("diffuse_color_constant", ins.get("diffuseColor"))
    rgb = [float(v) for v in rgb] if rgb is not None else list(fallback)
    metal = float(ins.get("metallic_constant", ins.get("metallic", 0.0)) or 0.0)
    rough = float(ins.get("reflection_roughness_constant", ins.get("roughness", 0.5)) or 0.5)
    key = "c" + "".join(f"{int(round(255 * min(max(v, 0.0), 1.0))):02x}" for v in rgb) + f"_m{int(round(10 * metal))}"
    return key, rgb, metal, rough


def _weld(v, f, tol=1e-6):
    q = np.round(v / tol).astype(np.int64)
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    f2 = inv.reshape(-1)[f]
    keep = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    return v[idx], f2[keep]


def _decimate(v, f, target):
    if len(f) <= target:
        return v, f
    import fast_simplification
    v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1.0 - target / len(f))
    return np.asarray(v2, np.float64), np.asarray(f2, np.int64)


def _write_obj_uv(path, v, uv):
    """Triangles with their corners not shared: v (3T, 3), uv (3T, 2)."""
    with open(path, "w") as fh:
        fh.write("".join(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in v))
        fh.write("".join(f"vt {a:.5f} {b:.5f}\n" for a, b in uv))
        fh.write("".join(f"f {i}/{i} {i + 1}/{i + 1} {i + 2}/{i + 2}\n" for i in range(1, len(v) + 1, 3)))


def detection_box(assets: str, dst: str, Usd, UsdGeom, UsdShade) -> list[dict]:
    """The detection box as car parts (one per material, logo texture kept); [] if sim-assets has no box."""
    usd = os.path.join(assets, DETECTION_BOX_USD)
    if not os.path.isfile(usd):
        return []
    from PIL import Image
    stage = Usd.Stage.Open(usd)
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    parts = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or "/Visuals/" not in str(prim.GetPath()):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), np.int64)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int64)
        M = np.asarray(cache.GetLocalToWorldTransform(prim), np.float64)
        wp = (pts @ M[:3, :3] + M[3, :3]) * mpu + np.array(DETECTION_BOX_OFFSET)
        st = np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").ComputeFlattened(), np.float64)
        per_vertex = len(st) == len(pts)                    # declared faceVarying, stored per point
        face_mat = [UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]] * len(counts)
        for sub in UsdGeom.Subset.GetAllGeomSubsets(mesh):
            m = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
            for fi in sub.GetIndicesAttr().Get() or []:
                face_mat[int(fi)] = m
        # Drawn as a closed white box of the same size (the USD is an open frame with shelves; the user asked for a
        # closed box, 2026-12-04) with the USD's logo square kept where it is, just in front of its face.
        lo, hi = wp.min(0), wp.max(0)
        groups = {}
        start = 0
        for fi, c in enumerate(counts):
            m = face_mat[fi]
            ins = _shader_inputs(m, UsdShade)
            if ins.get("diffuse_texture") is None:             # white faces: replaced by the closed box below
                if "" not in groups:
                    groups[""] = {"v": [], "uv": [], "mat": m}
                start += c
                continue
            poly = wp[idx[start:start + c]]
            n = np.cross(poly[1] - poly[0], poly[2] - poly[0]); n /= np.linalg.norm(n)
            ax = int(np.argmax(np.abs(n)))
            poly = poly.copy(); poly[:, ax] = (hi if n[ax] > 0 else lo)[ax] + 0.0005 * np.sign(n[ax])
            g = groups.setdefault(str(m.GetPath()), {"v": [], "uv": [], "mat": m})
            for k in range(1, c - 1):
                for tri in ((0, k, k + 1), (0, k + 1, k)):       # both sides
                    for j in tri:
                        g["v"].append(poly[j]); g["uv"].append(st[idx[start + j]] if per_vertex else st[start + j])
            start += c
        bv, bf = _stand_in("box", lo, hi)
        groups[""]["v"] = list(bv[bf.reshape(-1)])
        groups[""]["uv"] = [(0.0, 0.0)] * (3 * len(bf))
        for gk, g in groups.items():
            ins = _shader_inputs(g["mat"], UsdShade)
            name = "detection_box_" + (_safe(g["mat"].GetPath().name).lower() if g["mat"] else "default")
            mat = {"rgba": [float(v) for v in ins.get("diffuse_color_constant", (0.95, 0.95, 0.95))] + [1.0], "metallic": 0.0,
                   "roughness": float(ins.get("reflection_roughness_constant", 0.5) or 0.5)}
            tex = ins.get("diffuse_texture")
            if tex is not None and tex.resolvedPath:
                im = Image.open(tex.resolvedPath).convert("RGBA")
                bg = Image.new("RGBA", im.size, (242, 242, 242, 255)); bg.alpha_composite(im)
                im = bg.convert("RGB")
                im.thumbnail((LOGO_MAX_PX, LOGO_MAX_PX), Image.LANCZOS)
                os.makedirs(os.path.join(dst, "textures"), exist_ok=True)
                im.save(os.path.join(dst, "textures", f"{name}.png"), optimize=True)
                mat = {"rgba": [1.0, 1.0, 1.0, 1.0], "metallic": 0.0, "roughness": 0.6, "texture": f"textures/{name}.png"}
            _write_obj_uv(os.path.join(dst, "meshes", f"body_{name}.obj"), np.asarray(g["v"]), np.asarray(g["uv"]))
            parts.append({"part": "body", "file": f"meshes/body_{name}.obj", "material": name, "centre": [0.0, 0.0, 0.0],
                          "triangles": len(g["v"]) // 3, "_mat": mat})
    return parts


def _write_obj(path, v, f):
    with open(path, "w") as fh:
        fh.write("".join(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in v))
        fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))


def convert(assets: str, car: str, out: str, triangles: int = 40000, third_party: bool = False) -> str:
    from pxr import Usd, UsdGeom, UsdShade

    usd = os.path.join(assets, "car", "vehicles", "UNICORN", f"{car}.usd")
    stage = Usd.Stage.Open(usd)
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    groups: dict[tuple[str, str], dict] = {}
    devices: dict[str, dict] = {}                         # left-out third-party meshes: outline and colour area
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible or img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], np.int64)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], np.int64)
        if not len(pts) or not len(counts):
            continue
        M = np.asarray(cache.GetLocalToWorldTransform(prim), np.float64)
        wp = (pts @ M[:3, :3] + M[3, :3]) * mpu
        wp = wp - np.array([REAR_AXLE_X, 0.0, AXLE_Z]) + np.array([0.0, 0.0, WHEEL_RADIUS])   # -> ur-mujoco car frame
        # material per face: GeomSubsets (family materialBind) override the mesh's own binding
        bind = UsdShade.MaterialBindingAPI(prim)
        face_mat = [bind.ComputeBoundMaterial()[0]] * len(counts)
        for sub in UsdGeom.Subset.GetAllGeomSubsets(mesh):
            m = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
            if m:
                for fi in sub.GetIndicesAttr().Get() or []:
                    face_mat[int(fi)] = m
        flip = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        link = str(prim.GetPath()).split("/")[2]
        part = link if link in WHEELS else "body"
        dev = None if third_party else _device(str(prim.GetPath()))
        cache_m = {}
        start = 0
        for fi, c in enumerate(counts):
            m = face_mat[fi]
            mk = str(m.GetPath()) if m else ""
            if mk not in cache_m:
                cache_m[mk] = material_of(m, UsdShade)
            key, rgb, metal, rough = cache_m[mk]
            if dev is not None:                            # remember its outline and colours, keep no geometry
                d = devices.setdefault(dev[0], {"shape": dev[1], "credit": dev[2], "lo": np.full(3, np.inf), "hi": np.full(3, -np.inf), "col": {}})
                fv = wp[[idx[start + q] for q in range(c)]]
                d["lo"] = np.minimum(d["lo"], fv.min(0)); d["hi"] = np.maximum(d["hi"], fv.max(0))
                d["col"][key] = (d["col"].get(key, (0, rgb, metal, rough))[0] + c, rgb, metal, rough)
                start += c
                continue
            g = groups.setdefault((part, key), {"v": [], "f": [], "rgb": rgb, "metal": metal, "rough": rough})
            for k in range(1, c - 1):
                t = (idx[start], idx[start + k + 1], idx[start + k]) if flip else (idx[start], idx[start + k], idx[start + k + 1])
                g["f"].append([len(g["v"]) + 0, len(g["v"]) + 1, len(g["v"]) + 2])
                g["v"].extend(wp[list(t)])
            start += c
    devices.pop("mid360", None)                            # not drawn at all (the user, 2026-12-04)
    for name, d in sorted(devices.items()):                # stand-ins in the main colour of each left-out mesh
        _, rgb, metal, rough = max(d["col"].values(), key=lambda t: t[0])
        key = "stand_in_" + name
        lo, hi = d["lo"], d["hi"]
        if name == "camera":                               # moved onto the detection box's front face
            size = hi - lo
            lo = np.array([CAMERA_MOUNT_X, -0.5 * size[1], CAMERA_MOUNT_Z - 0.5 * size[2]])
            hi = lo + size
        v, f = _stand_in(d["shape"], lo, hi)
        groups[("body", key)] = {"v": list(v[f.reshape(-1)]), "f": [[3 * i, 3 * i + 1, 3 * i + 2] for i in range(len(f))],
                                 "rgb": rgb, "metal": metal, "rough": rough}
    total = sum(len(g["f"]) for g in groups.values())
    dst = os.path.join(out, f"car_{car.lower()}")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "meshes"))
    meta = {"name": car, "frame": "x forward, y left, z up; origin on the floor under the rear-axle centre",
            "wheel_radius": WHEEL_RADIUS,
            "source": {"repo": "unicorn-racing/sim-assets", "file": f"car/vehicles/UNICORN/{car}.usd",
                       "commit": subprocess.run(["git", "-C", assets, "rev-parse", "--short", "HEAD"], capture_output=True,
                                                text=True).stdout.strip() or "unknown",
                       "sha256": hashlib.sha256(open(usd, "rb").read()).hexdigest(), "triangles_in": int(total)},
            "materials": {}, "parts": []}
    allv = []
    for (part, key), g in sorted(groups.items()):
        v, f = _weld(np.asarray(g["v"], np.float64), np.asarray(g["f"], np.int64))
        f = f[np.argsort(f[:, 0], kind="stable")]
        target = len(f) if part in WHEELS else max(300, int(round(len(f) * triangles / total)))
        v, f = _decimate(v, f, target)
        centre = [0.0, 0.0, 0.0]
        if part in WHEELS:
            c = 0.5 * (v.min(0) + v.max(0))
            centre = [float(c[0]), float(c[1]), WHEEL_RADIUS]
            v = v - np.array(centre)
        name = f"{part}_{key}"
        _write_obj(os.path.join(dst, "meshes", f"{name}.obj"), v, f)
        meta["materials"][key] = {"rgba": g["rgb"] + [1.0], "metallic": g["metal"], "roughness": g["rough"]}
        meta["parts"].append({"part": part, "file": f"meshes/{name}.obj", "material": key, "centre": centre, "triangles": int(len(f))})
        allv.append(v + np.array(centre))
    box_parts = detection_box(assets, dst, Usd, UsdGeom, UsdShade)
    for p in box_parts:
        meta["materials"][p["material"]] = p.pop("_mat")
        meta["parts"].append(p)
    meta["detection_box"] = bool(box_parts)
    allv = np.concatenate(allv)
    meta["outline"] = {"min": allv.min(0).round(4).tolist(), "max": allv.max(0).round(4).tolist()}
    meta["third_party_meshes"] = bool(third_party)
    with open(os.path.join(dst, "car.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(dst, "NOTICE"), "w") as fh:
        fh.write(notice(meta, devices, third_party))
    print(f"{car}: {total} triangles -> {sum(p['triangles'] for p in meta['parts'])} in {len(meta['parts'])} parts -> {dst}")
    print("outline", meta["outline"])
    return dst


def notice(meta: dict, devices: dict, third_party: bool) -> str:
    src = meta["source"]
    lines = [f"car_{meta['name'].lower()}: the {meta['name']} car of sim-assets, converted by ur-mujoco tools/convert_car.py",
             f"Source: unicorn-racing/sim-assets {src['commit']}, {src['file']} (sha256 {src['sha256']}).",
             "", "What is here:",
             "- meshes/body_*.obj, meshes/*_wheel_*.obj: the chassis SRC_dw (body, arms, shocks, knuckles, wheels), made by",
             "  UNICORN Racing (HMCLab, UNIST), MIT License, as in sim-assets; welded, decimated, moved to the car frame."]
    if meta.get("detection_box"):
        lines += ["- meshes/body_detection_box_*.obj, textures/detection_box_*.png: the RoboRacer detection box of sim-assets",
                  "  (car/devices/detection_box, made by UNICORN Racing, MIT) over the rear axle, drawn as a closed box of its size",
                  "  with its logo square; the logo is the UNICORN Racing team logo (scaled down)."]
    if third_party:
        lines += ["- The camera, Livox Mid-360 and ASUS NUC 14 Pro meshes are the manufacturers' CAD, merged into body_*.obj.",
                  "  They are NOT MIT and have no confirmed permission to redistribute: SENSING Technology camera model (all rights",
                  "  reserved), Livox Mid-360 3D model (Livox website terms), ASUS NUC 14 Pro model (no permission stated).",
                  "  This folder is for local use only; do not publish it."]
    else:
        lines += ["- meshes/body_stand_in_*.obj: plain shapes made by convert_car.py (MIT) where sim-assets has third-party CAD",
                  "  that this folder does not contain (the Livox Mid-360 is left out and not drawn):"]
        for name, d in sorted(devices.items()):
            where = " (drawn at the camera's new, provisional mount on the detection box)" if name == "camera" else ""
            lines.append(f"    {name}: a {d['shape']} with the outline and main colour of the {d['credit']}{where}.")
    lines += ["", "Terms of every sim-assets file and where it came from: sim-assets NOTICE.md and PROVENANCE.md",
              "(https://github.com/unicorn-racing/sim-assets).", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("assets")
    ap.add_argument("--car", default="UNICORN_5")
    ap.add_argument("--triangles", type=int, default=40000)
    ap.add_argument("--out", default=default_out())
    ap.add_argument("--third-party", action="store_true", help="keep the camera / Mid-360 / NUC CAD meshes (local use only)")
    a = ap.parse_args()
    convert(a.assets, a.car, a.out, a.triangles, a.third_party)


if __name__ == "__main__":
    main()
