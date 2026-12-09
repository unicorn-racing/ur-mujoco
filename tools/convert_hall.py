"""Convert a hall from sim-assets (USD) into the files ur-mujoco renders and ray-casts (OBJ meshes + PNG textures).

    pip install usd-core
    python tools/convert_hall.py <sim-assets checkout or unpacked archive> [--hall hall_v2] [--out DIR]

Writes ``DIR/<hall>/`` (default DIR: ``$UR_MUJOCO_ASSETS`` or ``~/.local/share/ur-mujoco``):

* ``meshes/<material>.obj``: every visible mesh of that material, in the hall floor frame F (z up, metres), triangles with
  their UVs (corners not shared, so faceVarying UVs survive);
* ``textures/<file>.png``: the albedo (diffuseColor) textures, copied;
* ``hall.json``: materials (texture or colour) and meshes, and where they came from.

Collision proxies (``/root/collision``) are skipped. Normal and roughness maps are not used by MuJoCo. Double-sided meshes
get every triangle in both windings (MuJoCo culls back faces); left-handed meshes are flipped.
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


def default_out() -> str:
    from ur_mujoco.world.hall import assets_root
    return assets_root()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")


def material_info(mat, UsdShade):
    """(rgba, albedo texture path or None) of a UsdPreviewSurface material."""
    if not mat:
        return [0.7, 0.7, 0.7, 1.0], None
    src = mat.GetSurfaceOutput().GetConnectedSource()
    if not src:
        return [0.7, 0.7, 0.7, 1.0], None
    sh = UsdShade.Shader(src[0])
    rgba, tex = [0.7, 0.7, 0.7, 1.0], None
    dc = sh.GetInput("diffuseColor")
    if dc:
        c = dc.GetConnectedSource()
        if c:
            f = UsdShade.Shader(c[0]).GetInput("file")
            if f and f.Get() is not None:
                tex = f.Get().resolvedPath or None
            rgba = [1.0, 1.0, 1.0, 1.0]
        elif dc.Get() is not None:
            rgba = [float(v) for v in dc.Get()] + [1.0]
    op = sh.GetInput("opacity")
    if op and not op.GetConnectedSource() and op.Get() is not None:
        rgba[3] = float(op.Get())
    return rgba, tex


def convert(assets: str, hall: str, out: str) -> str:
    from pxr import Usd, UsdGeom, UsdShade

    usd = os.path.join(assets, hall, f"{hall}_flat.usda")
    stage = Usd.Stage.Open(usd)
    if UsdGeom.GetStageUpAxis(stage) != "Z" or abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-9:
        raise ValueError(f"{usd}: expected Z up and metres")
    dst = os.path.join(out, hall)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "meshes")); os.makedirs(os.path.join(dst, "textures"))
    groups: dict[str, dict] = {}
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    n_mesh = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or "/collision/" in str(prim.GetPath()) + "/":
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible or img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
        if len(pts) == 0 or len(counts) == 0:
            continue
        M = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)     # row vectors: p' = p M
        wp = pts @ M[:3, :3] + M[3, :3]
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        uv = None
        if st and st.HasValue():
            vals = np.asarray(st.ComputeFlattened(), dtype=np.float64)
            interp = st.GetInterpolation()
            if interp == UsdGeom.Tokens.faceVarying and len(vals) == len(idx):
                uv = vals
            elif interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(vals) == len(pts):
                uv = vals[idx]
        if uv is None:
            uv = np.zeros((len(idx), 2))
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        key = _safe(str(mat.GetPath()).replace("/root/", "")) if mat else "default"
        g = groups.setdefault(key, {"v": [], "vt": [], "mat": mat})
        # MuJoCo draws only the front face of a triangle; USD's doubleSided meshes (all of hall_v2) are seen from both
        # sides in Isaac, so they get each triangle twice, once per winding. leftHanded meshes are wound the other way.
        flip = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        windings = [False, True] if mesh.GetDoubleSidedAttr().Get() else [flip]
        start = 0
        for c in counts:                                       # fan triangulation, corners not shared
            for k in range(1, c - 1):
                tri = (start, start + k, start + k + 1)
                for rev in windings:
                    for j in (tri[::-1] if rev else tri):
                        g["v"].append(wp[idx[j]]); g["vt"].append(uv[j])
            start += c
        n_mesh += 1
    commit = subprocess.run(["git", "-C", assets, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"name": hall, "frame": "hall floor frame F: z up, metres, z = 0 is the floor",
            "source": {"repo": "unicorn-racing/sim-assets", "file": f"{hall}/{hall}_flat.usda", "commit": commit or "unknown",
                       "sha256": hashlib.sha256(open(usd, "rb").read()).hexdigest()},
            "materials": {}, "meshes": []}
    for key, g in sorted(groups.items()):
        rgba, tex = material_info(g["mat"], UsdShade)
        if tex:
            name = os.path.basename(tex)
            shutil.copyfile(tex, os.path.join(dst, "textures", name))
            tex = f"textures/{name}"
        v, vt = np.asarray(g["v"]), np.asarray(g["vt"])
        path = os.path.join(dst, "meshes", f"{key}.obj")
        with open(path, "w") as f:
            f.write("".join(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v))
            f.write("".join(f"vt {a:.6f} {b:.6f}\n" for a, b in vt))
            f.write("".join(f"f {i}/{i} {i + 1}/{i + 1} {i + 2}/{i + 2}\n" for i in range(1, len(v) + 1, 3)))
        meta["materials"][key] = {"rgba": rgba, "texture": tex}
        meta["meshes"].append({"file": f"meshes/{key}.obj", "material": key, "triangles": len(v) // 3})
    with open(os.path.join(dst, "hall.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{hall}: {n_mesh} meshes -> {len(groups)} materials, {sum(m['triangles'] for m in meta['meshes'])} triangles -> {dst}")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("assets")
    ap.add_argument("--hall", default="hall_v2")
    ap.add_argument("--out", default=default_out())
    a = ap.parse_args()
    convert(a.assets, a.hall, a.out)


if __name__ == "__main__":
    main()
