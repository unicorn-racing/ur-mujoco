"""Sensors and exchangeable renderers. Input is only (qpos (N,7), vis (N,10) = steer L R, travel x4, spin x4), so any physics can feed them
and swapping the renderer cannot change the physics.
    Camera(kind)  "warp"  MuJoCo Warp ray caster, CUDA graph            "optix" the same scene through OptiX (RT cores), no graph
                  "egl"   MuJoCo OpenGL rasteriser in worker processes, on macOS and Windows with their own OpenGL  (register(...) adds others, e.g. an RTX bridge)
    Lidar(kind)   "mesh"  one merged static mesh (fastest)    "warp"  mjw.rays on the BVH                           "cpu"   mj_multiRay in the thread pool of CpuPhysics
Images: rgb (N,H,W,4) uint8 B G R A, row 0 = top (zero-copy view), depth (N,H,W) float32 m, planar, no return = far."""
import multiprocessing as mp, os, sys, time
from multiprocessing import shared_memory
import numpy as np
import mujoco
import mujoco_warp as mjw
import warp as wp
import model as world
import race
from physics import group_mask

SKY = (.53, .72, .88, 1.)
WHEELS = ("fl", "fr", "rl", "rr")


def car_geoms(m, slot=0):
    """Visual geoms of the own car (slot 0) or of rival number slot, and the wheel each belongs to (-1 = body)."""
    b = m.body("srx" if slot == 0 else f"rival{slot}").id; ids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_group[g] == world.CAR]
    wheel = [WHEELS.index(m.geom(g).name[:2]) if m.geom(g).name[:2] in WHEELS and m.geom(g).name[2] == "_" else -1 for g in ids]
    return ids, wheel


def rivals(m): return sum(m.body(b).name.startswith("rival") for b in range(m.nbody))


@wp.func
def qmul(a: wp.quat, b: wp.quat):   # w x y z
    return wp.quat(a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                   a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


@wp.func
def turn(q: wp.quat, v: wp.vec3): return wp.quat_rotate(wp.quat(q[1], q[2], q[3], q[0]), v)


@wp.kernel
def place_geoms(K: int, slot: wp.array[int], qpos: wp.array2d[float], vis: wp.array2d[float], ids: wp.array[int], wheel: wp.array[int], hub: wp.array[wp.vec3],
                lpos: wp.array[wp.vec3], lquat: wp.array[wp.quat], xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat]):
    me, g = wp.tid(); w = race.other(me, slot[g], K); i = wheel[g]; p = lpos[g]; q = lquat[g]
    if i >= 0:
        a = float(0.0)
        if i < 2: a = vis[w, i]
        s = wp.quat(wp.cos(0.5 * a), 0.0, 0.0, wp.sin(0.5 * a)); b = 0.5 * vis[w, 6 + i]; r = qmul(s, wp.quat(wp.cos(b), 0.0, wp.sin(b), 0.0))
        p = hub[i] + wp.vec3(0.0, 0.0, vis[w, 2 + i]) + turn(r, p - hub[i]); q = qmul(r, q)
    B = wp.quat(qpos[w, 3], qpos[w, 4], qpos[w, 5], qpos[w, 6])
    xpos[me, ids[g]] = wp.vec3(qpos[w, 0], qpos[w, 1], qpos[w, 2]) + turn(B, p); xquat[me, ids[g]] = wp.normalize(qmul(B, q))


@wp.kernel
def quat_to_mat(ids: wp.array[int], q: wp.array2d[wp.quat], R: wp.array2d[wp.mat33]):   # MuJoCo Warp before 4.1 keeps geom_xmat
    w, g = wp.tid(); i = ids[g]; a = q[w, i]; R[w, i] = wp.quat_to_matrix(wp.quat(a[1], a[2], a[3], a[0]))


@wp.kernel
def place_cams(qpos: wp.array2d[float], lpos: wp.array[wp.vec3], lmat: wp.array[wp.mat33], xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33]):
    w, c = wp.tid(); B = wp.quat(qpos[w, 4], qpos[w, 5], qpos[w, 6], qpos[w, 3])
    xpos[w, c] = wp.vec3(qpos[w, 0], qpos[w, 1], qpos[w, 2]) + wp.quat_rotate(B, lpos[c]); xmat[w, c] = wp.quat_to_matrix(B) @ lmat[c]


@wp.kernel
def depth_out(z: wp.array2d[float], off: int, W: int, near: float, far: float, out: wp.array3d[float]):
    w, v, u = wp.tid(); q = z[w, off + v * W + u]
    if q < near or q > far: q = far
    out[w, v, u] = q


@wp.kernel
def shrink(big: wp.array2d[wp.uint32], k: int, W: int, rgb: wp.array2d[wp.uint32]):
    w, i = wp.tid(); x, y = (i % W) * k, (i // W) * k; r = wp.uint32(0); g = wp.uint32(0); b = wp.uint32(0); m = wp.uint32(255); n = wp.uint32(k * k)
    for a in range(k):
        for c in range(k): p = big[w, (y + a) * W * k + x + c]; r += (p >> wp.uint32(16)) & m; g += (p >> wp.uint32(8)) & m; b += p & m
    h = n // wp.uint32(2); rgb[w, i] = (wp.uint32(255) << wp.uint32(24)) | ((r + h) // n << wp.uint32(16)) | ((g + h) // n << wp.uint32(8)) | (b + h) // n


@wp.kernel
def rgb_noise(px: wp.array2d[wp.uint32], tick: wp.array[int], seed: int, gain: float, sigma: float):
    """Exposure error per world (constant) and Gaussian pixel noise, in 8-bit counts."""
    w, i = wp.tid(); e = wp.rand_init(seed, w); g = 1.0 + gain * wp.randf(e, -1.0, 1.0); s = wp.rand_init(seed + 7919 * tick[0], w * 1048573 + i); v = px[w, i]
    r = wp.clamp(float((v >> wp.uint32(16)) & wp.uint32(255)) * g + sigma * wp.randn(s), 0.0, 255.0); gr = wp.clamp(float((v >> wp.uint32(8)) & wp.uint32(255)) * g + sigma * wp.randn(s), 0.0, 255.0)
    b = wp.clamp(float(v & wp.uint32(255)) * g + sigma * wp.randn(s), 0.0, 255.0)
    px[w, i] = (wp.uint32(255) << wp.uint32(24)) | (wp.uint32(r) << wp.uint32(16)) | (wp.uint32(gr) << wp.uint32(8)) | wp.uint32(b)


@wp.kernel
def depth_noise(z: wp.array3d[float], tick: wp.array[int], seed: int, k: float, drop: float, far: float):
    """Stereo model: sigma = k z^2, plus missing pixels (= far). The full OAK-D Lite model is scripts/learning/depth_noise.py."""
    w, v, u = wp.tid(); s = wp.rand_init(seed + 7919 * tick[0], (w * z.shape[1] + v) * z.shape[2] + u); q = z[w, v, u]
    if q < far: q = wp.clamp(q + k * q * q * wp.randn(s), 0.0, far)
    if wp.randf(s) < drop: q = far
    z[w, v, u] = q


@wp.kernel
def scan_rays(qpos: wp.array2d[float], origin: wp.vec3, beam: wp.array[wp.vec3], p: wp.array2d[wp.vec3], v: wp.array2d[wp.vec3]):
    w, i = wp.tid(); B = wp.quat(qpos[w, 4], qpos[w, 5], qpos[w, 6], qpos[w, 3])
    p[w, i] = wp.vec3(qpos[w, 0], qpos[w, 1], qpos[w, 2]) + wp.quat_rotate(B, origin); v[w, i] = wp.quat_rotate(B, beam[i])


@wp.kernel
def scan_out(d: wp.array2d[float], tick: wp.array[int], seed: int, near: float, far: float, sigma: float, drop: float, out: wp.array2d[float]):
    w, i = wp.tid(); q = d[w, i]
    if q < near or q > far: q = far
    if sigma > 0.0 or drop > 0.0:
        s = wp.rand_init(seed + 7919 * tick[0], w * d.shape[1] + i)
        if q < far: q = wp.clamp(q + sigma * wp.randn(s), near, far)
        if wp.randf(s) < drop: q = far
    out[w, i] = q


def scan_noise(d, near, far, sigma, drop, rng):
    if sigma: d = np.where(d < far, np.clip(d + sigma * rng.standard_normal(d.shape, np.float32), near, far), d)
    return np.where(rng.random(d.shape, np.float32) < drop, far, d).astype(np.float32) if drop else d


class WarpLidar:
    def __init__(self, m, spec, n, noise=None, seed=1, K=1):
        self.K, self.box = K, race.body_box(m); no = noise or {}; self.sigma, self.drop, self.seed = no.get("sigma", 0.), no.get("dropout", 0.), seed
        b = world.beams(spec).astype(np.float32); self.n, k = n, len(b); self.near, self.far = float(spec["min"]), float(spec["max"]); self.count = k
        self.mm = mjw.put_model(m); d0 = mujoco.MjData(m); mujoco.mj_forward(m, d0); self.dd = mjw.put_data(m, d0, nworld=n, nconmax=1, njmax=1)
        self.rc = mjw.create_render_context(m, nworld=n, cam_res=(1, 1), render_rgb=False, render_depth=False, cam_active=[False] * m.ncam, enabled_geom_groups=list(world.RAY_GROUPS))
        self.mask = group_mask(world.RAY_GROUPS); self.origin = wp.vec3(*spec["xyz"]); self.beam = wp.array(b, dtype=wp.vec3); self.skip = wp.full(k, m.body("srx").id, dtype=int)
        z = lambda t: wp.zeros((n, k), dtype=t); self.p, self.v, self.nrm, self.d, self.gid, self.out, self.tick = z(wp.vec3), z(wp.vec3), z(wp.vec3), z(float), z(int), z(float), wp.zeros(1, dtype=int)
    def launch(self, qpos, vis):
        wp.launch(scan_rays, (self.n, self.count), [qpos, self.origin, self.beam, self.p, self.v])
        mjw.rays(self.mm, self.dd, self.p, self.v, self.mask, True, self.skip, self.d, self.gid, self.nrm, self.rc)
        if self.K > 1: wp.launch(race.scan_cars, (self.n, self.count), [self.box, self.K, qpos, self.origin, self.beam, self.far, self.d])
        if self.sigma or self.drop: wp.launch(count, 1, [self.tick])
        wp.launch(scan_out, (self.n, self.count), [self.d, self.tick, self.seed, self.near, self.far, self.sigma, self.drop, self.out])


def static_mesh(m, groups):
    """All fixed geoms of the groups as one triangle mesh (mesh, box, plane). None if a geom has no triangles here (height field)."""
    d = mujoco.MjData(m); mujoco.mj_forward(m, d); V, F, k = [], [], 0; T = mujoco.mjtGeom
    box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float); bf = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    for g in range(m.ngeom):
        if m.geom_group[g] not in groups or m.geom_bodyid[g] != 0: continue
        t = m.geom_type[g]; s = m.geom_size[g]
        if t == T.mjGEOM_MESH: i = m.geom_dataid[g]; a, n, fa, fn = m.mesh_vertadr[i], m.mesh_vertnum[i], m.mesh_faceadr[i], m.mesh_facenum[i]; v, f = m.mesh_vert[a:a + n], m.mesh_face[fa:fa + fn]
        elif t == T.mjGEOM_BOX: v, f = box * s, bf
        elif t == T.mjGEOM_PLANE: L = 60.; c = np.linspace(-L, L, 25); X, Y = np.meshgrid(c, c); v = np.stack([X, Y, 0 * X], -1).reshape(-1, 3); q = (np.arange(24)[:, None] * 25 + np.arange(24)).ravel(); f = np.concatenate([np.stack([q, q + 1, q + 26], 1), np.stack([q, q + 26, q + 25], 1)])
        else: return None
        V.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]); F.append(np.asarray(f) + k); k += len(v)
    return np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32)


@wp.kernel
def scan_mesh(mesh: wp.uint64, qpos: wp.array2d[float], origin: wp.vec3, beam: wp.array[wp.vec3], far: float, d: wp.array2d[float]):
    """Nearest front face of one static mesh. Back faces are skipped as in mj_ray."""
    w, i = wp.tid(); B = wp.quat(qpos[w, 4], qpos[w, 5], qpos[w, 6], qpos[w, 3]); p = wp.vec3(qpos[w, 0], qpos[w, 1], qpos[w, 2]) + wp.quat_rotate(B, origin); v = wp.quat_rotate(B, beam[i])
    t0 = float(0.0); r = float(-1.0)
    for k in range(8):
        h = wp.mesh_query_ray(mesh, p + v * t0, v, far - t0)
        if not h.result: break
        t0 = t0 + h.t
        if wp.dot(h.normal, v) < 0.0:
            r = t0
            break
        t0 = t0 + 1.0e-4
    d[w, i] = r


class MeshLidar:
    """2D / 3D LiDAR against one merged static mesh: no per-geom overhead. Only for scenes whose obstacles do not move."""
    def __init__(self, m, spec, n, noise=None, seed=1, mesh=None, K=1):
        self.K, self.box = K, race.body_box(m); no = noise or {}; self.sigma, self.drop, self.seed = no.get("sigma", 0.), no.get("dropout", 0.), seed; b = world.beams(spec).astype(np.float32); self.n, self.count = n, len(b); self.near, self.far = float(spec["min"]), float(spec["max"])
        V, F = mesh or static_mesh(m, world.RAY_GROUPS); self.mesh = wp.Mesh(wp.array(V, dtype=wp.vec3), wp.array(F.ravel(), dtype=int), **({"bvh_constructor": "cubql"} if wp.get_device().is_cuda and not os.environ.get("MJW_BVH_CONSTRUCTOR") else {"bvh_constructor": os.environ["MJW_BVH_CONSTRUCTOR"]} if os.environ.get("MJW_BVH_CONSTRUCTOR") else {}))
        self.origin = wp.vec3(*spec["xyz"]); self.beam = wp.array(b, dtype=wp.vec3); self.d, self.out, self.tick = wp.zeros((n, self.count), dtype=float), wp.zeros((n, self.count), dtype=float), wp.zeros(1, dtype=int)
    def launch(self, qpos, vis):
        wp.launch(scan_mesh, (self.n, self.count), [self.mesh.id, qpos, self.origin, self.beam, self.far, self.d])
        if self.K > 1: wp.launch(race.scan_cars, (self.n, self.count), [self.box, self.K, qpos, self.origin, self.beam, self.far, self.d])
        if self.sigma or self.drop: wp.launch(count, 1, [self.tick])
        wp.launch(scan_out, (self.n, self.count), [self.d, self.tick, self.seed, self.near, self.far, self.sigma, self.drop, self.out])


@wp.kernel
def count(t: wp.array[int]): t[0] = t[0] + 1


class WarpCamera:
    graph_ok = True
    def __init__(self, m, spec, n, rgb=True, depth=False, spp=1, shadows=False, noise=None, backend="warp", seed=2, view=None, cull=False):
        self.n, self.W, self.H, self.want = n, spec["width"], spec["height"], (rgb, depth); self.graph_ok = backend == "warp"; no = noise or {}
        self.gain, self.psig, self.zk, self.zdrop, self.seed = no.get("gain", 0.), no.get("pixel", 0.), no.get("depth_k", 0.), no.get("depth_drop", 0.), seed
        self.mm = mjw.put_model(m); d0 = mujoco.MjData(m); mujoco.mj_forward(m, d0); self.dd = mjw.put_data(m, d0, nworld=n, nconmax=1, njmax=1)
        self.old = not hasattr(self.dd, "geom_xquat"); self.gq = wp.zeros((n, m.ngeom), dtype=wp.quat) if self.old else self.dd.geom_xquat
        cam = m.camera(view or "rgb").id; kw = {} if backend == "warp" else dict(backend=backend)
        import inspect
        if spp > 1 and "samples_per_pixel" not in inspect.signature(mjw.create_render_context).parameters: print("sensors: this MuJoCo Warp has no antialiasing, spp=1"); spp = 1
        # MuJoCo Warp 4.1 + OptiX draws mesh textures wrongly with samples_per_pixel > 1 (one colour per triangle): draw k times larger and average instead.
        self.k = spp if backend == "optix" and rgb else 1; spp = 1 if self.k > 1 else spp
        def ctx(rgb, depth, spp): k = self.k if rgb else 1; return mjw.create_render_context(m, nworld=n, cam_res=(self.W * k, self.H * k), render_rgb=rgb, render_depth=depth, cam_active=[i == cam for i in range(m.ncam)],
            enabled_geom_groups=[world.ROAD, world.CAR, world.WALL, world.VIS, world.FLOOR], use_shadows=shadows and rgb, background_color=SKY, render_skybox=rgb, enable_backface_culling=cull, **kw, **({} if spp == 1 else dict(samples_per_pixel=spp)))
        # MuJoCo Warp measures depth at the first antialiasing sample, not at the pixel centre: give depth its own single-sample pass.
        split = rgb and depth and (spp > 1 or self.k > 1); self.rc = ctx(rgb, depth and not split, spp if rgb else 1); self.rcz = ctx(False, True, 1) if split else self.rc
        self.K = rivals(m) + 1; G = [(g, k, s) for s in range(self.K) for g, k in zip(*car_geoms(m, s))]; ids, wheel, slot = map(list, zip(*G)); self.slot = wp.array(slot, dtype=int); hubs = np.array([_hub(m, i) for i in range(4)], np.float32); f = np.float32
        self.ids, self.wheel = wp.array(ids, dtype=int), wp.array(wheel, dtype=int); self.hub = wp.array(hubs, dtype=wp.vec3)
        self.lpos, self.lquat = wp.array(m.geom_pos[ids].astype(f), dtype=wp.vec3), wp.array(m.geom_quat[ids].astype(f), dtype=wp.quat)
        self.cpos, self.cmat = wp.array(m.cam_pos.astype(f), dtype=wp.vec3), wp.array(m.cam_mat0.reshape(-1, 3, 3).astype(f), dtype=wp.mat33)
        R = np.zeros((m.ncam, 9)); [mujoco.mju_quat2Mat(R[i], m.cam_quat[i]) for i in range(m.ncam)]; self.cmat.assign(R.reshape(-1, 3, 3).astype(f))
        self.near, self.far = float(m.vis.map.znear * m.stat.extent), float(spec.get("far", m.vis.map.zfar * m.stat.extent)); self.tick = wp.zeros(1, dtype=int); self.ncam = m.ncam
        self.depth = wp.zeros((n, self.H, self.W), dtype=float) if depth else None
        if rgb:
            a = self.packed = self.rc.rgb_data if self.k == 1 else wp.zeros((n, self.H * self.W), dtype=wp.uint32); self.rgb = wp.array(ptr=a.ptr, dtype=wp.uint8, shape=(n, self.H, self.W, 4), device=a.device, copy=False); self._keep = a
        else: self.rgb = None
    def launch(self, qpos, vis):
        d = self.dd; wp.launch(place_geoms, (self.n, len(self.ids)), [self.K, self.slot, qpos, vis, self.ids, self.wheel, self.hub, self.lpos, self.lquat, d.geom_xpos, self.gq])
        if self.old: wp.launch(quat_to_mat, (self.n, len(self.ids)), [self.ids, self.gq, d.geom_xmat])
        wp.launch(place_cams, (self.n, self.ncam), [qpos, self.cpos, self.cmat, d.cam_xpos, d.cam_xmat])
        for rc in ([self.rc] if self.rcz is self.rc else [self.rc, self.rcz]): mjw.refit_bvh(self.mm, d, rc); mjw.render(self.mm, d, rc)
        if self.gain or self.psig or self.zk or self.zdrop: wp.launch(count, 1, [self.tick])
        if self.k > 1: wp.launch(shrink, (self.n, self.H * self.W), [self.rc.rgb_data, self.k, self.W, self.packed])
        if self.want[0] and (self.gain or self.psig): wp.launch(rgb_noise, (self.n, self.H * self.W), [self.packed, self.tick, self.seed, self.gain, self.psig])
        if self.want[1]:
            wp.launch(depth_out, self.depth.shape, [self.rcz.depth_data, 0, self.W, self.near, self.far, self.depth])
            if self.zk or self.zdrop: wp.launch(depth_noise, self.depth.shape, [self.depth, self.tick, self.seed + 1, self.zk, self.zdrop, self.far])
    def close(self): pass


def _hub(m, i):
    import json
    return json.loads(open(os.path.join(m_folder[0], "params.json")).read())["wheel"][i]


m_folder = [None]


def _egl_worker(m, spec, lo, hi, n, names, conn, rgb, depth, spp, shadows, hubs, view, gl):
    os.environ["MUJOCO_GL"] = gl
    if sys.platform == "win32":                                            # Ctrl+C reaches every process of the console: only the main one may act on it
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    import mujoco
    shm = {k: shared_memory.SharedMemory(name=v) for k, v in names.items()}; W, H = spec["width"], spec["height"]
    pose = np.ndarray((n, 17), np.float32, shm["pose"].buf); img = np.ndarray((n, H, W, 4), np.uint8, shm["img"].buf) if rgb else None; dep = np.ndarray((n, H, W), np.float32, shm["dep"].buf) if depth else None
    K = rivals(m) + 1; G = [(g, k, s) for s in range(K) for g, k in zip(*car_geoms(m, s))]; d = mujoco.MjData(m); mujoco.mj_forward(m, d); ctx = mujoco.GLContext(W, H); ctx.make_current(); con = {}
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H; m.vis.quality.shadowsize = 4096 if shadows else 0
    for k, on, s in (("rgb", rgb, 4 if spp > 1 else 0), ("depth", depth, 0)):
        if on: m.vis.quality.offsamples = s; con[k] = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_100); mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con[k])
    scn = mujoco.MjvScene(m, maxgeom=300); scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows; opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 0, 1, 1, 1, 1]; opt.sitegroup[:] = 0
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FIXED; cam.fixedcamid = m.camera(view).id; vp = mujoco.MjrRect(0, 0, W, H)
    ext = m.stat.extent; zn, zf = m.vis.map.znear * ext, m.vis.map.zfar * ext; far = spec.get("far", zf); c3 = np.empty((H, W, 3), np.uint8); z = np.empty((H, W), np.float32); q, R, t = np.empty(4), np.empty(9), np.empty(3)
    fb = mujoco.mjtFramebuffer.mjFB_OFFSCREEN; sky = mujoco.mjtRndFlag.mjRND_SKYBOX   # the sky box writes depth
    conn.send("ready")
    while conn.recv() == "render":
        for i in range(lo, hi):
            d.qpos[:7] = pose[i, :7]; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); old = -1
            for g, k, s in G:
                if k < 0 and s == 0: continue
                if s != old: o = i // K * K + (i % K + s) % K; old = s; v = pose[o, 7:]; B = np.empty(9); mujoco.mju_quat2Mat(B, pose[o, 3:7].astype(float)); B = B.reshape(3, 3); b0 = pose[o, :3]
                if k < 0: mujoco.mju_quat2Mat(R, m.geom_quat[g]); d.geom_xpos[g] = b0 + B @ m.geom_pos[g]; d.geom_xmat[g] = (B @ R.reshape(3, 3)).ravel(); continue
                a = v[k] if k < 2 else 0.; ca, sa, cs, ss = np.cos(a), np.sin(a), np.cos(v[6 + k]), np.sin(v[6 + k])
                r = np.array([[ca * cs, -sa, ca * ss], [sa * cs, ca, sa * ss], [-ss, 0, cs]]); mujoco.mju_quat2Mat(R, m.geom_quat[g])
                d.geom_xpos[g] = b0 + B @ (hubs[k] + [0, 0, v[2 + k]] + r @ (m.geom_pos[g] - hubs[k])); d.geom_xmat[g] = (B @ r @ R.reshape(3, 3)).ravel()
            mujoco.mjv_updateScene(m, d, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
            if rgb: mujoco.mjr_setBuffer(fb, con["rgb"]); mujoco.mjr_render(vp, scn, con["rgb"]); mujoco.mjr_readPixels(c3, None, vp, con["rgb"]); img[i, :, :, :3] = c3[::-1, :, ::-1]
            if depth: scn.flags[sky] = 0; mujoco.mjr_setBuffer(fb, con["depth"]); mujoco.mjr_render(vp, scn, con["depth"]); scn.flags[sky] = 1; mujoco.mjr_readPixels(None, z, vp, con["depth"]); zz = z[::-1].astype(np.float64); r = zn * zf / (zf - zz * (zf - zn)); dep[i] = np.where(zz >= 1 - 1e-7, far, np.minimum(r, far))
        conn.send("ok")
    for c in con.values(): c.free()
    ctx.free()


class EglCamera:
    """OpenGL in worker processes. Poses go to the host, images come back through shared memory and one upload."""
    graph_ok = False
    def __init__(self, m, spec, n, rgb=True, depth=False, spp=1, shadows=False, noise=None, procs=None, view=None, seed=2, hubs=None):
        self.n, self.W, self.H, self.want = n, spec["width"], spec["height"], (rgb, depth); P = procs or min(n, 16); no = noise or {}; self.gain, self.psig, self.zk, self.zdrop, self.seed = no.get("gain", 0.), no.get("pixel", 0.), no.get("depth_k", 0.), no.get("depth_drop", 0.), seed
        px = n * self.H * self.W; self.shm = {"pose": n * 17 * 4, "img": px * 4 if rgb else 4, "dep": px * 4 if depth else 4}; self.shm = {k: shared_memory.SharedMemory(create=True, size=v) for k, v in self.shm.items()}
        self.pose = np.ndarray((n, 17), np.float32, self.shm["pose"].buf); hubs = np.array([_hub(m, i) for i in range(4)]); ctx = mp.get_context("spawn"); edge = np.linspace(0, n, P + 1).astype(int); self.conn, self.procs = [], []
        gl = os.environ.get("SRX_GL") or {"darwin": "cgl", "win32": "glfw"}.get(sys.platform, "egl"); self.far = float(spec.get("far", m.vis.map.zfar * m.stat.extent)); self.tick = wp.zeros(1, dtype=int)
        os.environ["MUJOCO_GL"] = gl                                      # before the workers import mujoco
        for i in range(P):
            a, b = ctx.Pipe(); p = ctx.Process(target=_egl_worker, args=(m, spec, edge[i], edge[i + 1], n, {k: v.name for k, v in self.shm.items()}, b, rgb, depth, spp, shadows, hubs, view or "rgb", gl), daemon=True); p.start(); b.close(); self.conn.append(a); self.procs.append(p)
        for c in self.conn: assert c.recv() == "ready"
        self.host = {}
        if rgb: self.host["rgb"] = np.ndarray((n, self.H, self.W, 4), np.uint8, self.shm["img"].buf); self.packed = wp.zeros((n, self.H * self.W), dtype=wp.uint32); a = self.packed; self.rgb = wp.array(ptr=a.ptr, dtype=wp.uint8, shape=(n, self.H, self.W, 4), device=a.device, copy=False)
        if depth: self.host["depth"] = np.ndarray((n, self.H, self.W), np.float32, self.shm["dep"].buf); self.depth = wp.zeros((n, self.H, self.W), dtype=float)
    def launch(self, qpos, vis):
        self.pose[:, :7] = qpos if isinstance(qpos, np.ndarray) else qpos.numpy(); self.pose[:, 7:] = vis if isinstance(vis, np.ndarray) else vis.numpy()
        for c in self.conn: c.send("render")
        for c in self.conn: c.recv()
        if self.gain or self.psig or self.zk or self.zdrop: wp.launch(count, 1, [self.tick])
        if self.want[0]:
            self.packed.assign(self.host["rgb"].reshape(-1).view(np.uint32).reshape(self.n, -1))
            if self.gain or self.psig: wp.launch(rgb_noise, (self.n, self.H * self.W), [self.packed, self.tick, self.seed, self.gain, self.psig])
        if self.want[1]:
            self.depth.assign(self.host["depth"])
            if self.zk or self.zdrop: wp.launch(depth_noise, self.depth.shape, [self.depth, self.tick, self.seed + 1, self.zk, self.zdrop, self.far])
    def close(self):
        for c in self.conn: c.send("close")
        for p in self.procs: p.join(timeout=5)
        self.host = {}; self.pose = None
        for s in self.shm.values():
            try: s.close()
            except BufferError: pass
            s.unlink()


RENDERERS = {"warp": WarpCamera, "optix": lambda *a, **k: WarpCamera(*a, backend="optix", **k), "egl": EglCamera}


def register(name, factory): RENDERERS[name] = factory
