"""Race line, speeds and message layouts that the UNICORN racestack reads (used by stack_map.py)."""
import math

import numpy as np

G = 9.81
SLAM_OVERRIDES = {"mode": "localization", "scan_topic": "/scan_raw", "imu_topic": "/imu/data", "odom_topic": "/vesc/odom",
                  "odom_speed_only": True, "odom_speed_scale": 1.0, "odom_out_topic": "/car_state/odom", "initial_pose_topic": "",
                  "publish_to_tf": True, "publish_scaled_speed": False}


def marker(i, x, y, h, rgb):
    z = {"sec": 0, "nanosec": 0}
    return {"header": {"stamp": z, "frame_id": "map"}, "ns": "", "id": i, "type": 3, "action": 0,
            "pose": {"position": {"x": x, "y": y, "z": h / 2}, "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}},
            "scale": {"x": 0.1, "y": 0.1, "z": h}, "color": {"r": rgb[0], "g": rgb[1], "b": rgb[2], "a": 1.0}, "lifetime": z,
            "frame_locked": False, "points": [], "colors": [], "texture_resource": "",
            "texture": {"header": {"stamp": z, "frame_id": ""}, "format": "", "data": []}, "uv_coordinates": [], "text": "",
            "mesh_resource": "", "mesh_file": {"filename": "", "data": []}, "mesh_use_embedded_materials": False}


def min_curv(x, y, yaw, bound):
    """d (+ left of the centre line) minimising sum |p[i-1] - 2 p[i] + p[i+1]|^2, |d| <= bound, closed loop."""
    from scipy.optimize import lsq_linear
    from scipy import sparse
    n = len(x); nx, ny = -np.sin(yaw), np.cos(yaw)
    I = np.arange(n)
    D2 = sparse.csr_matrix((np.r_[np.ones(n), -2 * np.ones(n), np.ones(n)], (np.r_[I, I, I], np.r_[(I - 1) % n, I, (I + 1) % n])), shape=(n, n))
    A = sparse.vstack([D2 @ sparse.diags(nx), D2 @ sparse.diags(ny)]).tocsr()
    b = -np.r_[D2 @ x, D2 @ y]
    r = lsq_linear(A, b, bounds=(-bound, bound), lsmr_tol="auto", max_iter=5000)
    return r.x


def geometry(px, py):
    n = len(px); ds = np.hypot(np.roll(px, -1) - px, np.roll(py, -1) - py)
    s = np.r_[0, np.cumsum(ds)[:-1]]; L = ds.sum()
    dx = (np.roll(px, -1) - np.roll(px, 1)); dy = (np.roll(py, -1) - np.roll(py, 1))
    psi = np.arctan2(dy, dx)
    ddx = np.roll(px, -1) - 2 * px + np.roll(px, 1); ddy = np.roll(py, -1) - 2 * py + np.roll(py, 1)
    h = np.mean(ds)
    kap = (dx / (2 * h) * ddy / h ** 2 - dy / (2 * h) * ddx / h ** 2) / np.maximum(((dx / (2 * h)) ** 2 + (dy / (2 * h)) ** 2) ** 1.5, 1e-9)
    kap = np.convolve(np.r_[kap[-3:], kap, kap[:3]], np.ones(7) / 7, "same")[3:-3]
    return s, L, psi, kap


def speed(kap, pitch, bank, kv, ds, a, elev):
    n = len(kap)
    alat = a.alat + (G * np.sin(bank) * np.sign(kap) if elev else 0.0)
    v_curve = np.sqrt(np.maximum(alat, 0.3) / np.maximum(np.abs(kap), 1e-6))
    v = np.minimum(a.vmax, v_curve); lim = {"curve": v.copy()}
    if elev:
        crest = np.where(kv > 1e-3, a.crest_margin * np.sqrt(G * np.cos(pitch) / np.maximum(kv, 1e-3)), np.inf)
        v = np.minimum(v, crest); lim["crest"] = np.minimum(crest, 99.0)
    acc = a.ax - (G * np.sin(pitch) if elev else 0.0)          # traction-limited accel minus the slope
    brk = a.ax + (G * np.sin(pitch) if elev else 0.0)          # braking: uphill helps, downhill hurts
    acc = np.maximum(np.broadcast_to(acc, (n,)), 0.2); brk = np.maximum(np.broadcast_to(brk, (n,)), 0.5)
    for _ in range(2):
        for i in range(2 * n):
            j, p = i % n, (i - 1) % n
            v[j] = min(v[j], math.sqrt(v[p] ** 2 + 2 * acc[p] * ds[p]))
        for i in range(2 * n, 0, -1):
            j, q = i % n, (i + 1) % n
            v[j] = min(v[j], math.sqrt(v[q] ** 2 + 2 * brk[j] * ds[j]))
    ax_ = (np.roll(v, -1) ** 2 - v ** 2) / (2 * ds)
    return v, ax_, lim


def wpnts(ids, s, d, x, y, dl, dr, psi, kap, v, ax_):
    return [{"id": int(i), "s_m": float(s[i]), "d_m": float(d[i]), "x_m": float(x[i]), "y_m": float(y[i]), "d_right": float(dr[i]),
             "d_left": float(dl[i]), "psi_rad": float(psi[i]), "kappa_radpm": float(kap[i]), "vx_mps": float(v[i]), "ax_mps2": float(ax_[i])} for i in ids]


def markers(x, y, h, rgb):
    return {"markers": [marker(i, float(x[i]), float(y[i]), float(h[i]), rgb) for i in range(len(x))]}
