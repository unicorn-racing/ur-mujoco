"""Test 2: LiDAR and depth on the GPU against MuJoCo C, same model and poses. LiDAR reference = mj_multiRay, depth and RGB reference = MuJoCo OpenGL.
    python test_sensors.py ASSETS OUT"""
import json, sys
from pathlib import Path
import numpy as np


def pixel_rays(g, q, i, off=.5):
    """Exact planar depth of every pixel centre with mj_multiRay (double precision) on the render model."""
    import mujoco
    m, d2 = g.mc, g.cam.dd; d = mujoco.MjData(m); d.qpos[:7] = q[i]; mujoco.mj_forward(m, d); d.geom_xpos[:] = d2.geom_xpos.numpy()[i]
    if hasattr(d2, "geom_xquat"): [mujoco.mju_quat2Mat(d.geom_xmat[k], x.astype(float)) for k, x in enumerate(d2.geom_xquat.numpy()[i])]
    else: d.geom_xmat[:] = d2.geom_xmat.numpy()[i].reshape(-1, 9)
    c = m.camera("rgb").id; W, H = g.cam.W, g.cam.H; f = H / 2 / np.tan(np.radians(m.cam_fovy[c]) / 2); u, v = np.meshgrid((np.arange(W) + off - W / 2) / f, -(np.arange(H) + off - H / 2) / f)
    D = np.stack([u, v, -np.ones_like(u)], -1).reshape(-1, 3); nr = np.linalg.norm(D, axis=1); D = np.ascontiguousarray((D / nr[:, None]) @ d.cam_xmat[c].reshape(3, 3).T); ids = np.empty(len(D), np.int32); r = np.empty(len(D))
    mujoco.mj_multiRay(m, d, d.cam_xpos[c].copy(), D.ravel(), np.array([1, 0, 1, 1, 1, 1], np.uint8), 1, -1, ids, r, None, len(D), 1e3)
    return np.where(ids < 0, g.cam.far, r / nr).clip(max=g.cam.far).reshape(H, W)


def main():
    import warp as wp
    try: from PIL import Image
    except ImportError: Image = None
    from env import Env
    A, W = Path(sys.argv[1]), Path(sys.argv[2]); W.mkdir(parents=True, exist_ok=True); n = 32; res = (320, 192); rows = {}
    for scene in ("track", "blocks"):
        idx = np.arange(n) * 200 if scene == "track" else np.zeros(n, int); got = {}; kw = dict(scene=scene, res=res, substeps=25, random_start=False)
        g = Env(A, n, physics="warp", sensors=("lidar2d", "lidar3d", "rgb", "depth"), renderer="warp", spp=2, graph=False, **kw); g.reset(idx)
        for t in range(20):
            a = g.expert(2.0); a[:, 0] += .1 * np.sin(t / 3); g.step(a)
        q, v = g.qpos.numpy(), g.vis.numpy(); import sensors as sn; ml = {k: sn.MeshLidar(g.m, g.specs[k], n) for k in ("lidar2d", "lidar3d")}; [x.launch(g.qpos, g.vis) for x in ml.values()]; g._sensors(); wp.synchronize(); got = {k: g.obs[k].cpu().numpy().copy() for k in g.obs}
        c = Env(A, n, physics="cpu", sensors=("lidar2d", "lidar3d", "rgb", "depth"), renderer="egl", lidar="cpu", spp=2, procs=8, **kw); c.reset(idx)
        for i in range(n): c.sim.reset(i, q[i])
        c.sim.qpos[:] = q; c.sim.vis[:, :10] = v; c._upload(); c._sensors(); c._host_scan(); wp.synchronize(); ref = {k: c.obs[k].cpu().numpy().copy() for k in c.obs}
        got.update({k + " (one mesh)": x.out.numpy() for k, x in ml.items()}); ref.update({k + " (one mesh)": ref[k] for k in ml})
        for k in ("lidar2d", "lidar3d", "lidar2d (one mesh)", "lidar3d (one mesh)", "depth"):
            far = (30. if k[0] == "l" else c.cam.far) - .01; a, b = got[k].ravel(), ref[k].ravel(); both = (a < far) & (b < far); e = np.abs(a - b)[both] * 1000
            r = dict(rays=int(a.size), hit=float(both.mean()), hit_disagree=float(((a < far) != (b < far)).mean()), within_1mm=float((e < 1).mean()), p50=float(np.median(e)), p95=float(np.percentile(e, 95)), p99=float(np.percentile(e, 99)), max=float(e.max()))
            rows[f"{scene}/{k}"] = r; print(scene, k, {x: (round(y, 5) if isinstance(y, float) else y) for x, y in r.items()}, flush=True)
        j = list(range(1, n, 4)); ex = np.stack([pixel_rays(g, q, i) for i in j]); far = g.cam.far - .01
        for name, z in (("depth (exact)", got["depth"][j]), ("OpenGL depth (exact)", ref["depth"][j])):
            both = (z < far) & (ex < far); e = np.abs(z - ex)[both] * 1000; r = dict(rays=int(z.size), hit=float(both.mean()), hit_disagree=float(((z < far) != (ex < far)).mean()), within_1mm=float((e < 1).mean()), p50=float(np.median(e)), p95=float(np.percentile(e, 95)), p99=float(np.percentile(e, 99)), max=float(e.max()))
            rows[f"{scene}/{name}"] = r; print(scene, name, {x: (round(y, 5) if isinstance(y, float) else y) for x, y in r.items()}, flush=True)
        print("pose given to OpenGL", np.abs(c.cam.pose[:, :7] - q).max(), "start pose", np.abs(c.cam.pose[:, :7] - c.task.poses[idx]).max())
        a, b = got["rgb"][..., [2, 1, 0]].astype(float), ref["rgb"][..., [2, 1, 0]].astype(float); mse = ((a - b) ** 2).mean((1, 2, 3))
        rows[f"{scene}/rgb"] = dict(mean_abs=float(np.abs(a - b).mean()), psnr=float((10 * np.log10(255 ** 2 / mse)).mean())); print(scene, "rgb", rows[f"{scene}/rgb"], flush=True)
        j = [2, 9, 17, 25]
        if Image: Image.fromarray(np.concatenate([np.concatenate(list(x[j]), 1) for x in (a, b, np.clip(np.abs(a - b) * 3, 0, 255))], 0).astype(np.uint8)).save(W / f"rgb_{scene}.png")
        np.savez_compressed(W / f"depth_{scene}.npz", warp=got["depth"][j], egl=ref["depth"][j])
        c.close()
    (W / "sensors.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__": main()
