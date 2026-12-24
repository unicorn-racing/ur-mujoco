"""The car on the CPU (C++) and on the GPU (Warp) against stored drives of an independent Python version of the same car.
Nine drives of 4 s, same 20 Hz commands. Passes when no drive is more than 10 mm off.

    python test_physics.py ASSETS"""
import sys
from pathlib import Path
import numpy as np
A = Path(sys.argv[1]).resolve(); W = A / "physics"
SUB = 25


def cases():
    t = np.arange(80) * .05; o = np.ones(80)
    return {"flat_straight": ("flat", 0, np.c_[0 * t, 3 * o]), "flat_turn": ("flat", 0, np.c_[.15 * o, 3 * o]),
            "flat_slalom": ("flat", 0, np.c_[.25 * np.sin(2 * np.pi * t / 1.6), 4 * o]), "flat_brake": ("flat", 0, np.c_[.1 * o, np.where(t < 2, 4, 0)]),
            "bump": ("bump", 0, np.c_[0 * t, 2.5 * o])}


allc = {k: v for k, v in cases().items()}
allc.update({k: ("track", int(k.split("_")[1]), v) for k, v in np.load(W / "track_cmd.npz").items()})
import warp as wp, model as world
from physics import CpuPhysics, WarpPhysics
ref = np.load(W / "reference.npz"); rows = {}
for w in ("flat", "bump", "track"):
    names = [k for k, v in allc.items() if v[0] == w]; n = len(names); m = world.build(A, w, car_visual=False); L = world.Line(A, w)
    for kind in ("cpp", "warp"):
        sim = (CpuPhysics if kind == "cpp" else WarpPhysics)(m, A, n, SUB); q0 = np.stack([L.pose(allc[k][1], sim.q["com"]) for k in names])
        if kind == "cpp":
            for i in range(n): sim.reset(i, q0[i])
        else:
            sim.compile(); sim.reset_all(q0)
        log = [q0]
        for t in range(80):
            c = np.stack([allc[k][2][t] for k in names]).astype(np.float32)
            if kind == "cpp": sim.cmd[:] = c; sim.step(); log.append(sim.qpos.copy())
            else: sim.cmd.assign(c); sim.step(); log.append(sim.d.qpos.numpy().copy())
        for i, k in enumerate(names):
            q = np.array(log)[:, i]; e = np.linalg.norm(q[:, :3] - ref[k][:, :3], axis=1); dq = np.abs((q[:, 3:] * ref[k][:, 3:]).sum(1)).clip(0, 1)
            rows.setdefault(k, {})[kind] = dict(max_mm=float(e.max() * 1000), end_mm=float(e[-1] * 1000), max_deg=float(np.degrees(2 * np.arccos(dq)).max()))
            rows[k]["distance_m"] = float(np.linalg.norm(np.diff(ref[k][:, :3], axis=0), axis=1).sum())
for k, r in rows.items(): print(f"{k:14s} {r['distance_m']:6.2f} m | cpp max {r['cpp']['max_mm']:8.4f} mm {r['cpp']['max_deg']:.4f} deg | warp max {r['warp']['max_mm']:8.4f} mm {r['warp']['max_deg']:.4f} deg")
worst = max(r[k]["max_mm"] for r in rows.values() for k in ("cpp", "warp"))
print("PASS" if worst < 10 else "FAIL", f"largest difference {worst:.3f} mm"); sys.exit(worst >= 10)
