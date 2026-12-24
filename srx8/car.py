"""SRX8 GTE-R vehicle dynamics as Warp kernels, N worlds. Port of vehicle_spec/standard/dw4/mujoco_car.py SpecCar3D._step.

One physics step = pre (steering, speed controller, 12 wheel rays) -> rays (caller) -> post (suspension, anti-roll bar,
Pacejka, wheel speed, body wrench) -> rigid-body step (caller). float32 only: the same file runs on CUDA, ROCm, Metal, CPU.
All numbers come from params.json / steer_table.npy (export_assets.py). Wheel order fl fr rl rr, 3 rays per wheel.
"""
import json
from pathlib import Path
import numpy as np
import warp as wp

NB = 64
mat43 = wp.types.matrix(shape=(4, 3), dtype=float)


@wp.struct
class Params:
    dt: float; mass: float; fz_cap: float; max_delta: float; ray_off: float; steer_lag: float; steer_rate: float
    kerpm: float; kr: float; wheel_mass: float; kx: float; v_eps: float; drag: float
    kd_steer: int; kd_drive: int
    wheel: mat43
    radius: wp.vec4; half_width: wp.vec4; fz0: wp.vec4; ks: wp.vec4; cs: wp.vec4; bump: wp.vec4; droop: wp.vec4
    arb_k: wp.vec2; arb_c: wp.vec2; tire_f: wp.vec4; tire_r: wp.vec4
    ramp: float; kp: float; ki: float; p_drive: float; p_brake: float; i_max: float; i_regen: float; min_erpm: float
    kp_off: float; p_off: float; thrust: float; brake_gain: float; duty_erpm: float; duty_amp: float; v_nom: float
    fric_c: float; fric_v: float


def load(folder):
    """(raw dict, Params struct, steering table array)"""
    folder = Path(folder); q = json.loads((folder / "params.json").read_text()); d = q["drive"]; p = Params()
    for k in ("dt", "mass", "fz_cap", "max_delta", "ray_off", "steer_lag", "steer_rate", "kerpm", "kr", "wheel_mass", "kx", "v_eps", "drag", "kd_steer", "kd_drive"):
        setattr(p, k, q[k])
    p.wheel = mat43(*np.array(q["wheel"], np.float32).ravel().tolist())
    for k in ("radius", "half_width", "fz0", "ks", "cs", "bump", "droop"): setattr(p, k, wp.vec4(*q[k]))
    p.arb_k = wp.vec2(*q["arb_k"]); p.arb_c = wp.vec2(*q["arb_c"]); p.tire_f = wp.vec4(*q["tire"][0]); p.tire_r = wp.vec4(*q["tire"][1])
    for a, b in dict(ramp="ramp_erpm_per_s", kp="kp", ki="ki", p_drive="p_limit_drive", p_brake="p_limit_brake", i_max="i_max", i_regen="i_regen_battery",
                     min_erpm="min_erpm", kp_off="kp_off", p_off="p_limit_off", thrust="thrust_per_amp_over_m", brake_gain="brake_gain_ratio",
                     duty_erpm="duty_V_per_erpm", duty_amp="duty_V_per_A", v_nom="v_nominal", fric_c="friction_coulomb_over_m",
                     fric_v="friction_viscous_over_m").items():
        setattr(p, a, d[b])
    return q, p, np.load(folder / "steer_table.npy")


@wp.func
def sgn(x: float):
    if x > 0.0: return 1.0
    if x < 0.0: return -1.0
    return 0.0


@wp.func
def rot(q: wp.quat): return wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))   # MuJoCo order w x y z


@wp.func
def column(R: wp.mat33, i: int): return wp.vec3(R[0, i], R[1, i], R[2, i])


@wp.kernel
def pre(P: Params, b: int, xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat], table: wp.array[wp.vec3],
        cmd: wp.array2d[float], k: wp.array[int], sbuf: wp.array2d[float], vbuf: wp.array2d[float],
        ctl: wp.array2d[float], vw: wp.array2d[float], org: wp.array2d[wp.vec3], dirn: wp.array2d[wp.vec3]):
    """ctl columns: 0 steer angle, 1 speed set point, 2 integrator, 3 left angle, 4 right angle, 5 linkage input u, 6 force per wheel."""
    w = wp.tid(); t = k[w]
    sbuf[w, t % NB] = wp.clamp(cmd[w, 0], -P.max_delta, P.max_delta)
    vbuf[w, t % NB] = cmd[w, 1] * P.kerpm
    dd = wp.clamp(P.steer_lag * (sbuf[w, (t - P.kd_steer + NB) % NB] - ctl[w, 0]), -P.steer_rate, P.steer_rate)
    delta = wp.clamp(ctl[w, 0] + dd, -P.max_delta, P.max_delta)
    x = (delta + P.max_delta) / (2.0 * P.max_delta) * float(table.shape[0] - 1)
    j = wp.clamp(int(x), 0, table.shape[0] - 2)
    ang = wp.lerp(table[j], table[j + 1], x - float(j))
    # speed controller (SingleTrackModel._pid and _thrust)
    v = 0.25 * (vw[w, 0] + vw[w, 1] + vw[w, 2] + vw[w, 3]); erpm = v * P.kerpm
    sp = ctl[w, 1] + wp.clamp(vbuf[w, (t - P.kd_drive + NB) % NB] - ctl[w, 1], -P.ramp * P.dt, P.ramp * P.dt)
    e = sp - erpm; s = sgn(erpm + 0.1 * sp + 1.0e-9); raw = s * P.kp * e
    ig = float(0.0); om = float(0.0)
    if wp.abs(sp) >= P.min_erpm:
        ig = ctl[w, 2]
        if raw <= P.p_drive and raw >= -P.p_brake: ig = wp.clamp(ig + P.ki * e * P.dt, -P.i_max, P.i_max)
        om = wp.clamp(raw, -P.p_brake, P.p_drive) + s * ig
        duty = wp.max(wp.abs(P.duty_erpm * erpm + P.duty_amp * s * om) / P.v_nom, 0.02)
        om = wp.min(wp.max(om, -P.i_regen / duty), P.i_max)
    else:
        om = wp.clamp(s * P.kp_off * e, -P.p_off, P.p_drive)
    cur = s * om; g = float(1.0)
    if cur * v < 0.0: g = P.brake_gain
    force = (cur * P.thrust * P.kr * g - (P.fric_c * wp.tanh(v / 0.05) + P.fric_v * v) * P.kr) * P.mass
    ctl[w, 0] = delta; ctl[w, 1] = sp; ctl[w, 2] = ig; ctl[w, 3] = ang[0]; ctl[w, 4] = ang[1]; ctl[w, 5] = ang[2]; ctl[w, 6] = 0.25 * force
    k[w] = t + 1
    R = rot(xquat[w, b]); zb = column(R, 2)
    for i in range(4):
        a = float(0.0)
        if i == 0: a = ang[0]
        if i == 1: a = ang[1]
        fwd = column(R, 0) * wp.cos(a) + column(R, 1) * wp.sin(a); lat = wp.cross(zb, fwd)
        hub = xpos[w, b] + R @ wp.vec3(P.wheel[i, 0], P.wheel[i, 1], P.wheel[i, 2]) + zb * P.ray_off
        for r in range(3):
            y = float(0.0)
            if r == 1: y = -P.half_width[i]
            if r == 2: y = P.half_width[i]
            org[w, 3 * i + r] = hub + lat * y; dirn[w, 3 * i + r] = -zb


@wp.kernel
def post(P: Params, b: int, xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat], xipos: wp.array2d[wp.vec3], qvel: wp.array2d[float],
         org: wp.array2d[wp.vec3], dist: wp.array2d[float], nrm: wp.array2d[wp.vec3], ctl: wp.array2d[float], mu_scale: wp.array[float],
         vw: wp.array2d[float], spin: wp.array2d[float], travel: wp.array2d[float], load: wp.array2d[float],
         wrench: wp.array2d[wp.spatial_vector]):
    w = wp.tid(); R = rot(xquat[w, b]); X = column(R, 0); Y = column(R, 1); zb = column(R, 2); ray = -zb
    pos = xpos[w, b]; cg = xipos[w, b]
    vel = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2]); omg = R @ wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5])
    pt = mat43(); nn = mat43(); s4 = wp.vec4(); sv = wp.vec4(); fs = wp.vec4(); on = wp.vec4()
    for i in range(4):
        rad = P.radius[i]; dr = P.droop[i]
        best = float(-1.0e9); ws = float(0.0); p = wp.vec3(0.0); n = wp.vec3(0.0); pb = wp.vec3(0.0); nb = wp.vec3(0.0)
        for r in range(3):
            c = 3 * i + r; q = dist[w, c]
            if q < 0.0: continue
            dd = q - P.ray_off
            if dd > rad + dr or wp.dot(nrm[w, c], ray) > -0.05: continue
            s = rad - dd; hit = org[w, c] + ray * q; g = wp.max(s + dr, 0.0)
            p += g * hit; n += g * nrm[w, c]; ws += g
            if s > best:
                best = s; pb = hit; nb = nrm[w, c]
        s4[i] = -dr
        if best < -1.0e8: continue
        if ws > 0.0:
            p = p / ws; n = n / ws
        else:
            p = pb; n = nb
        if wp.length(n) > 0.5: n = wp.normalize(n)
        else: n = wp.vec3(0.0, 0.0, 1.0)
        if wp.dot(n, zb) < 0.3: n = wp.vec3(0.0, 0.0, 1.0)
        hub = R @ wp.vec3(P.wheel[i, 0], P.wheel[i, 1], P.wheel[i, 2])
        rate = wp.dot(vel + wp.cross(omg, hub), ray)
        fn = P.fz0[i] + P.ks[i] * best + P.cs[i] * rate
        if best > P.bump[i]: fn += 20.0 * P.ks[i] * (best - P.bump[i])
        s4[i] = best; sv[i] = rate; fs[i] = fn; on[i] = 1.0
        for j in range(3):
            pt[i, j] = p[j]; nn[i, j] = n[j]
    for ax in range(2):
        il = 2 * ax; ir = il + 1
        if on[il] > 0.5 and on[ir] > 0.5:
            fa = P.arb_k[ax] * (s4[il] - s4[ir]) + P.arb_c[ax] * (sv[il] - sv[ir])
            fs[il] = fs[il] + fa; fs[ir] = fs[ir] - fa
    F = wp.vec3(0.0); T = wp.vec3(0.0)
    for i in range(4):
        fx = float(0.0); fz = float(0.0); u = vw[w, i]
        if on[i] > 0.5:
            p = wp.vec3(pt[i, 0], pt[i, 1], pt[i, 2]); n = wp.vec3(nn[i, 0], nn[i, 1], nn[i, 2])
            fz = wp.min(wp.max(fs[i], 0.0), P.fz_cap)
            a = float(0.0)
            if i == 0: a = ctl[w, 3]
            if i == 1: a = ctl[w, 4]
            xb = X * wp.cos(a) + Y * wp.sin(a)
            f = wp.normalize(xb - wp.dot(xb, n) * n); l = wp.cross(n, f)
            rel = vel + wp.cross(omg, p - pos); vx = wp.dot(rel, f); vy = wp.dot(rel, l)
            tr = P.tire_f
            if i >= 2: tr = P.tire_r
            vn = wp.sqrt(wp.max(u * u, vx * vx) + P.v_eps * P.v_eps)
            sx = P.kx * (u - vx) / vn; sy = -vy / vn; sm = wp.sqrt(sx * sx + sy * sy + 1.0e-10); bs = tr[0] * sm
            mu = mu_scale[w] * tr[2] * wp.sin(tr[1] * wp.atan(bs - tr[3] * (bs - wp.atan(bs))))
            fx = fz * mu * sx / sm
            fw = fz * n + fx * f + (fz * mu * sy / sm) * l
            F += fw; T += wp.cross(p - cg, fw)
        u += P.dt * (ctl[w, 6] - fx) / P.wheel_mass
        vw[w, i] = u; spin[w, i] = spin[w, i] + u * P.dt / P.radius[i]; travel[w, i] = s4[i]; load[w, i] = fz
    vl = wp.dot(vel, X)
    F += -X * (P.drag * P.mass * vl * wp.abs(vl))
    wrench[w, b] = wp.spatial_vector(F, T)


@wp.kernel
def reset(b: int, com: wp.vec3, done: wp.array[int], pose: wp.array2d[float], qpos: wp.array2d[float], qvel: wp.array2d[float],
          warm: wp.array2d[float], xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat], xipos: wp.array2d[wp.vec3], wrench: wp.array2d[wp.spatial_vector],
          k: wp.array[int], sbuf: wp.array2d[float], vbuf: wp.array2d[float], ctl: wp.array2d[float], vw: wp.array2d[float],
          spin: wp.array2d[float], travel: wp.array2d[float], load: wp.array2d[float]):
    """Put the finished worlds on their new start pose and clear their state. The other worlds are not touched."""
    w = wp.tid()
    if done[w] == 0: return
    for i in range(7): qpos[w, i] = pose[w, i]
    for i in range(6):
        qvel[w, i] = 0.0; warm[w, i] = 0.0
    p = wp.vec3(pose[w, 0], pose[w, 1], pose[w, 2]); q = wp.quat(pose[w, 3], pose[w, 4], pose[w, 5], pose[w, 6])
    xpos[w, b] = p; xquat[w, b] = q; xipos[w, b] = p + rot(q) @ com; wrench[w, b] = wp.spatial_vector(); k[w] = 0
    for i in range(NB):
        sbuf[w, i] = 0.0; vbuf[w, i] = 0.0
    for i in range(7): ctl[w, i] = 0.0
    for i in range(4):
        vw[w, i] = 0.0; spin[w, i] = 0.0; travel[w, i] = 0.0; load[w, i] = 0.0


@wp.kernel
def pack_vis(ctl: wp.array2d[float], travel: wp.array2d[float], spin: wp.array2d[float], vis: wp.array2d[float]):
    """What a renderer needs besides qpos: steer left, right, travel x4, spin x4."""
    w = wp.tid(); vis[w, 0] = ctl[w, 3]; vis[w, 1] = ctl[w, 4]
    for i in range(4):
        vis[w, 2 + i] = travel[w, i]; vis[w, 6 + i] = spin[w, i]
