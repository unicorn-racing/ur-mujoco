"""Batched SRX physics back ends with one interface.
    WarpPhysics  car.py + MuJoCo Warp on the default Warp device (cuda, hip, metal, cpu)
    CpuPhysics   car_cpu.cpp (same equations) + MuJoCo C, thread pool
State read by the sensors: d.qpos (body), steer (N,2), travel (N,4), spin (N,4) on the Warp device."""
import ctypes, hashlib, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import mujoco
import mujoco_warp as mjw
import warp as wp
import car
import race
import model as world

HERE = Path(__file__).resolve().parent


def group_mask(groups): return mjw._src.types.vec6(*[1.0 if i in groups else 0.0 for i in range(6)])


def put(m, n, nconmax=16, njmax=64, iterations=None):
    mm = mjw.put_model(m); d0 = mujoco.MjData(m); mujoco.mj_forward(m, d0)
    if not wp.get_device().is_cuda or os.environ.get("MJW_NO_GRAPH_CONDITIONAL"):
        mm.opt.graph_conditional = False; mm.opt.iterations = 8          # no early exit in the graph: a fixed, small number of solver iterations
    return mm, mjw.put_data(m, d0, nworld=n, nconmax=nconmax, njmax=njmax)


def ray_context(m, n, groups):
    return mjw.create_render_context(m, nworld=n, cam_res=(1, 1), render_rgb=False, render_depth=False, cam_active=[False] * m.ncam, enabled_geom_groups=list(groups))


class WarpPhysics:
    name = "warp"
    def __init__(self, m, folder, n, substeps, race_cars=1):
        self.K, self.box, self.hit = race_cars, race.body_box(m), wp.zeros(n, dtype=float); self.wall, self.edge = wp.zeros(n, dtype=float), None; self.q, self.P, table = car.load(folder); self.n, self.substeps, self.mjm = n, substeps, m; self.b = m.body("srx").id
        self.m, self.d = put(m, n); self.rc = ray_context(m, n, [world.ROAD]); self.mask = group_mask([world.ROAD])
        z = lambda *s, dtype=float: wp.zeros(s, dtype=dtype)
        self.table = wp.array(table, dtype=wp.vec3); self.cmd = z(n, 2); self.k = z(n, dtype=int); self.sbuf = z(n, car.NB); self.vbuf = z(n, car.NB)
        self.ctl = z(n, 7); self.vw = z(n, 4); self.spin = z(n, 4); self.travel = z(n, 4); self.load = z(n, 4); self.mu = wp.ones(n, dtype=float)
        self.org = z(n, 12, dtype=wp.vec3); self.dirn = z(n, 12, dtype=wp.vec3); self.dist = z(n, 12); self.nrm = z(n, 12, dtype=wp.vec3); self.gid = z(n, 12, dtype=int)
        self.skip = wp.full(12, self.b, dtype=int); self.graph = None
        self.state = [self.k, self.sbuf, self.vbuf, self.ctl, self.vw, self.spin, self.travel, self.load]
    def sub(self):
        d = self.d
        wp.launch(car.pre, self.n, [self.P, self.b, d.xpos, d.xquat, self.table, self.cmd, self.k, self.sbuf, self.vbuf, self.ctl, self.vw, self.org, self.dirn])
        mjw.rays(self.m, d, self.org, self.dirn, self.mask, True, self.skip, self.dist, self.gid, self.nrm, self.rc)
        wp.launch(car.post, self.n, [self.P, self.b, d.xpos, d.xquat, d.xipos, d.qvel, self.org, self.dist, self.nrm, self.ctl, self.mu,
                                     self.vw, self.spin, self.travel, self.load, d.xfrc_applied])
        if self.K > 1: wp.launch(race.contact, self.n, [self.box, self.K, self.P.dt, self.b, d.xpos, d.xquat, d.xipos, d.qvel, d.xfrc_applied, self.hit])
        if self.edge: wp.launch(race.walls, self.n, [self.box, *self.edge, self.P.dt, self.b, d.xpos, d.xquat, d.xipos, d.qvel, d.xfrc_applied, self.wall])
        mjw.step(self.m, d)
    def reset_where(self, done, pose):
        d = self.d
        wp.launch(car.reset, self.n, [self.b, wp.vec3(*self.q["com"]), done, pose, d.qpos, d.qvel, d.qacc_warmstart, d.xpos, d.xquat, d.xipos, d.xfrc_applied,
                                      self.k, self.sbuf, self.vbuf, self.ctl, self.vw, self.spin, self.travel, self.load])
    def solid_walls(self, task): T = task.T; self.edge = (T.p, T.yaw, T.lo, T.ln, T.half, task.idx)
    def run(self):
        if self.K > 1: self.hit.zero_()
        if self.edge: self.wall.zero_()
        for _ in range(self.substeps): self.sub()
    def compile(self, capture=True):
        self.run(); wp.synchronize()
        if capture:
            with wp.ScopedCapture() as c: self.run()
            self.graph = c.graph
    def reset_all(self, qpos):
        d = self.d
        for a in self.state + [d.qvel, d.xfrc_applied, d.qacc_warmstart, d.qacc]: a.zero_()
        d.qpos.assign(np.asarray(qpos, np.float32)); mjw.kinematics(self.m, d); mjw.com_pos(self.m, d)
    def step(self):
        if self.graph is not None: wp.capture_launch(self.graph)
        else: self.run()


def build_cpu():
    """Compile car_cpu.cpp against the headers and library inside the installed mujoco wheel."""
    if sys.platform == "win32": return _build_cpu_windows()
    pkg = Path(mujoco.__file__).parent; ext = "dylib" if sys.platform == "darwin" else "so"
    lib = next(p for p in sorted(pkg.glob(f"libmujoco*{ext}*")))
    out = HERE / "build" / f"car_cpu_{mujoco.__version__}.{ext}"; src = HERE / "car_cpu.cpp"
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        out.parent.mkdir(exist_ok=True)
        subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", "-pthread", f"-I{pkg / 'include'}", str(src), str(lib), f"-Wl,-rpath,{pkg}", "-o", str(out)], check=True)
    return ctypes.CDLL(str(out))


def _msvc():
    """vcvars64.bat of the newest Visual Studio or Build Tools with the C++ compiler."""
    where = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if where.exists():
        found = subprocess.run([str(where), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                "-property", "installationPath", "-utf8"], capture_output=True).stdout.decode("utf-8").strip()
        bat = Path(found) / "VC/Auxiliary/Build/vcvars64.bat"
        if found and bat.exists(): return bat
    raise RuntimeError("The CPU physics needs the Microsoft C++ compiler. Install it once, then start again:\n  winget install Microsoft.VisualStudio.2022.BuildTools "
                       '--override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"')


def _build_cpu_windows():
    """The same with MSVC. The wheel has mujoco.dll but no import library, so one is made from the names the DLL exports.
    The file name holds a hash of the source: a DLL that a running program has loaded cannot be replaced."""
    pkg = Path(mujoco.__file__).parent; src = HERE / "car_cpu.cpp"; dll = pkg / "mujoco.dll"
    out = HERE / "build" / f"car_cpu_{mujoco.__version__}_{hashlib.sha256(src.read_bytes()).hexdigest()[:8]}.dll"
    if not out.exists():
        bat = _msvc(); out.parent.mkdir(exist_ok=True); tmp = Path(tempfile.mkdtemp(prefix="tmp-", dir=out.parent))   # own folder: several programs may build at once
        def vc(command):
            r = subprocess.run(f'cmd /s /c ""{bat}" >nul && {command}"', cwd=tmp, capture_output=True); text = (r.stdout + r.stderr).decode("mbcs", "replace")
            if r.returncode: raise RuntimeError(f"building the CPU physics failed:\n{command}\n{text}")
            return text
        try:
            names = re.findall(r"^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(mj\w+)", vc(f'dumpbin /nologo /exports "{dll}"'), re.M)
            (tmp / "mujoco.def").write_text("LIBRARY mujoco.dll\nEXPORTS\n" + "\n".join(names) + "\n")
            avx2 = "/arch:AVX2" if ctypes.windll.kernel32.IsProcessorFeaturePresent(40) else ""
            vc(f'lib /nologo /machine:x64 /def:mujoco.def /out:mujoco.lib && cl /nologo /std:c++17 /O2 /EHsc /MD {avx2} /LD /I"{pkg / "include"}" "{src}" /Fe:car_cpu.dll /link mujoco.lib')
            try: os.replace(tmp / "car_cpu.dll", out)
            except PermissionError:
                if not out.exists(): raise                                   # else another program was faster and already uses it
        finally: shutil.rmtree(tmp, ignore_errors=True)
    return ctypes.CDLL(str(out))                                             # mujoco.dll is already in the process: import mujoco loaded it


class CpuPhysics:
    name = "cpu"
    def __init__(self, m, folder, n, substeps, threads=None, race_cars=1):
        self.q, _, table = car.load(folder); self.n, self.substeps, self.mjm = n, substeps, m; self.b = m.body("srx").id
        q, d = self.q, self.q["drive"]; keys = ("dt mass fz_cap max_delta ray_off steer_lag steer_rate kerpm kr wheel_mass kx v_eps drag kd_steer kd_drive").split()
        flat = [q[k] for k in keys] + np.ravel(q["wheel"]).tolist() + sum((q[k] for k in ("radius", "half_width", "fz0", "ks", "cs", "bump", "droop", "arb_k", "arb_c")), []) + np.ravel(q["tire"]).tolist()
        flat += [d[k] for k in ("ramp_erpm_per_s kp ki p_limit_drive p_limit_brake i_max i_regen_battery min_erpm kp_off p_limit_off thrust_per_amp_over_m brake_gain_ratio "
                                "duty_V_per_erpm duty_V_per_A v_nominal friction_coulomb_over_m friction_viscous_over_m").split()]
        L = self.lib = build_cpu(); D = np.ctypeslib.ndpointer(np.float64, flags="C"); F = np.ctypeslib.ndpointer(np.float32, flags="C")
        L.srx_new.restype = ctypes.c_void_p; L.srx_new.argtypes = [ctypes.c_void_p, D, ctypes.c_int, F, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.srx_step.argtypes = [ctypes.c_void_p, F, F, ctypes.c_int, F, F, F, F, F]; L.srx_walls.argtypes = [ctypes.c_void_p, D, D, np.ctypeslib.ndpointer(np.int32, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C"), ctypes.c_int, D, ctypes.c_void_p]; L.srx_race.argtypes = [ctypes.c_void_p, ctypes.c_int, D]; L.srx_reset.argtypes = [ctypes.c_void_p, ctypes.c_int, D]; L.srx_free.argtypes = [ctypes.c_void_p]
        L.srx_lidar.argtypes = [ctypes.c_void_p, D, D, ctypes.c_int, ctypes.c_double, F]
        self.threads = threads or os.cpu_count(); flat = np.array(flat, np.float64)
        self.h = L.srx_new(m._address, flat, len(flat), np.ascontiguousarray(table), len(table), n, self.threads)
        self.hit, self.wall = np.zeros(n, np.float32), np.zeros(n, np.float32); g = m.geom("hull"); L.srx_race(self.h, race_cars, np.r_[g.pos, g.size, race.STIFF, race.DAMP, race.FRICTION].astype(np.float64))
        self.cmd = np.zeros((n, 2), np.float32); self.mu = np.ones(n, np.float32)
        self.qpos, self.qvel, self.vis = np.zeros((n, 7), np.float32), np.zeros((n, 6), np.float32), np.zeros((n, 14), np.float32)   # vis: angles 2, travel 4, spin 4, load 4
    def reset(self, i, qpos): self.lib.srx_reset(self.h, int(i), np.ascontiguousarray(qpos, np.float64))
    def step(self): self.lib.srx_step(self.h, self.cmd, self.mu, self.substeps, self.qpos, self.qvel, self.vis, self.hit, self.wall)
    def solid_walls(self, task): self.idx = task.idx; l = task.line; self.lib.srx_walls(self.h, np.ascontiguousarray(l.p, np.float64), np.ascontiguousarray(l.yaw, np.float64), l.lo, l.ln, l.n, np.ascontiguousarray(task.T.half.numpy(), np.float64), self.idx.ptr)   # idx stays on the CPU, read in place
    def lidar(self, pos, dirs, far):
        out = np.empty((self.n, len(dirs)), np.float32); self.lib.srx_lidar(self.h, np.array(pos, np.float64), np.ascontiguousarray(dirs, np.float64), len(dirs), far, out); return out
    def close(self): self.lib.srx_free(self.h)
