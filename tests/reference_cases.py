"""Command sequences shared by tools/make_reference.py (sim-isaac model) and tests/test_equivalence.py (ur-mujoco)."""
from __future__ import annotations

import numpy as np

KEYS = ("t", "x", "y", "yaw", "vx", "vy", "r", "a_lt", "a_lat", "syf_l", "syr_l", "servo_f", "delta", "sp", "integ", "vw", "cur")
CONDITIONS = ("unsuffixed", "normal", "slick")
GAIN_ERPM, GAIN_SERVO, OFFSET_SERVO = 3447.54, 0.5153, 0.41      # vesc.yaml, as in from_ackermann


def _ack(speed, steer):
    return np.stack([GAIN_ERPM * np.asarray(speed, float), np.clip(GAIN_SERVO * np.asarray(steer, float) + OFFSET_SERVO, 0.0, 1.0)], -1)


def cases():
    """name -> dict(condition, dt, cmd (T, 2) or (T, N, 2), init kwargs)."""
    out = {}
    rng = np.random.default_rng(20261204)
    for cond in CONDITIONS:
        # launch, steer, brake (10 ms)
        t = np.arange(600) * 0.01
        out[f"{cond}_launch_steer_brake"] = dict(condition=cond, dt=0.01, init={},
                                                 cmd=_ack(np.where(t < 4.0, 6.0, 0.0), np.where((t >= 2.0) & (t < 4.0), 0.25, 0.0)))
        # random steps every 0.3 s, from a moving start
        n = 800
        sp = np.repeat(rng.uniform(0.0, 7.0, n // 30 + 1), 30)[:n]
        st = np.repeat(rng.uniform(-0.4, 0.4, n // 30 + 1), 30)[:n]
        out[f"{cond}_random_steps"] = dict(condition=cond, dt=0.01, init=dict(vx=3.0, yaw=0.3), cmd=_ack(sp, st))
        # steering chirp at 3.5 m/s, 20 ms steps (two sub-steps)
        t = np.arange(300) * 0.02
        out[f"{cond}_chirp_dt20ms"] = dict(condition=cond, dt=0.02, init=dict(vx=3.5), cmd=_ack(np.full_like(t, 3.5), 0.3 * np.sin(2 * np.pi * (0.2 + 0.4 * t) * t)))
        # 5 ms steps, reverse then forward
        t = np.arange(600) * 0.005
        out[f"{cond}_reverse_dt5ms"] = dict(condition=cond, dt=0.005, init={}, cmd=_ack(np.where(t < 1.5, -1.5, 2.0), np.where(t < 1.5, -0.2, 0.1)))
    # four cars in parallel, different commands
    n = 500
    sp = np.repeat(rng.uniform(0.0, 6.0, (n // 25 + 1, 4)), 25, axis=0)[:n]
    st = np.repeat(rng.uniform(-0.35, 0.35, (n // 25 + 1, 4)), 25, axis=0)[:n]
    out["normal_batch4"] = dict(condition="normal", dt=0.01, init=dict(n=4, vx=1.0), cmd=_ack(sp, st))
    return out


def rollout(car, case):
    """States after every step, (T, len(KEYS)) or (T, N, len(KEYS))."""
    s = car.init_state(**case["init"])
    rows = []
    for c in case["cmd"]:
        s = car.step(s, (c[..., 0], c[..., 1]), case["dt"])
        rows.append(np.stack([np.broadcast_to(np.asarray(s[k], float), np.shape(s["x"])) for k in KEYS], -1))
    return np.asarray(rows)
