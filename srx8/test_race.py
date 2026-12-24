"""Checks for several cars in one race, IMU and wheel speeds:  python test_race.py ASSETS [OUT_DIR for pictures]"""
import sys
from pathlib import Path
import numpy as np
import torch
import warp as wp
from env import Env

A = sys.argv[1]; out = Path(sys.argv[2]) if len(sys.argv) > 2 else None; bad = []
def check(name, ok, text): print(("PASS " if ok else "FAIL ") + name + ": " + text, flush=True); bad.append(name) if not ok else None
gpu = not wp.get_device().is_cpu; end = {}



def main():
    for physics in (["warp"] if gpu else []) + ["cpu"]:
        # 1. a fast car hits a slow one from behind on a flat floor: momentum of the pair is kept during the push
        env = Env(A, 2, physics=physics, race=2, scene="flat", max_steps=10 ** 6, random_start=False); m = 4.8
        env.reset(np.array([60, 0])); hits = []; P = []
        for k in range(60):
            env.step(torch.tensor([[0., 1.0], [0., 4.0]], device=env.torch_dev)); hits.append(env.hit.numpy().copy()); P.append(np.r_[env.qpos.numpy()[:, 0], env.qvel.numpy()[:, 0]])
        hits, P = np.array(hits), np.array(P); k = int(np.argmax(hits[:, 0] > 0)); gap = P[:, 0] - P[:, 1]
        check(f"{physics} contact", hits.max() > 1 and np.allclose(hits[:, 0], hits[:, 1]) and gap[k:].min() > .40, f"push {hits.max():.2f} N s at step {k}, equal for both; smallest distance {gap[k:].min():.3f} m (car length 0.444)")
        end[physics] = P; env.close()

        # 2. races on the track: IMU and wheel speeds integrate back to the true motion; the race restarts together
        env = Env(A, 64, physics=physics, race=4, sensors=("imu", "wheels", "lidar2d"), max_steps=200); obs = env.reset(); err_yaw, err_v = [], []
        q0, v0 = env.qpos.numpy().copy(), env.qvel.numpy().copy(); together = True; near = 1e9; seen = 0
        for k in range(260):
            obs, r, d = env.step(env.expert(2.5)); q, v, d = env.qpos.numpy().copy(), env.qvel.numpy().copy(), d.cpu().numpy(); D = d.reshape(-1, 4) > 0; together &= bool((D.all(1) == D.any(1)).all()); ok = d == 0
            rot = lambda Q, u: u + 2 * np.cross(Q[:, 1:], np.cross(Q[:, 1:], u) + Q[:, :1] * u); inv = lambda Q: Q * [1, -1, -1, -1]
            dq = np.c_[inv(q0[:, 3:])[:, 0] * q[:, 3] - (inv(q0[:, 3:])[:, 1:] * q[:, 4:]).sum(1), inv(q0[:, 3:])[:, :1] * q[:, 4:] + q[:, 3:4] * inv(q0[:, 3:])[:, 1:] + np.cross(inv(q0[:, 3:])[:, 1:], q[:, 4:])]
            g = obs["imu"].cpu().numpy(); err_yaw.append(np.abs(2 * np.arctan2(np.linalg.norm(dq[:, 1:], axis=1), np.abs(dq[:, 0])) * np.sign(dq[:, 0]) * dq[:, 3] / np.linalg.norm(dq[:, 1:], axis=1).clip(1e-9) / env.dt - g[:, 5])[ok]); mean = q[:, 3:] + q0[:, 3:] * np.sign((q[:, 3:] * q0[:, 3:]).sum(1, keepdims=True)); mean /= np.linalg.norm(mean, axis=1, keepdims=True)
            err_v.append(np.linalg.norm(v0[:, :3] + (rot(mean, g[:, :3]) - [0, 0, 9.81]) * env.dt - v[:, :3], axis=1)[ok]); wh = obs["wheels"].cpu().numpy().mean(1); 
            if k == 100: seen = wh.mean(), env.out["state"].cpu().numpy()[:, 0].mean()
            q0, v0 = q, v; X = q[:, :3].reshape(-1, 4, 3); near = min(near, np.linalg.norm(X[:, 0] - X[:, 1], axis=1).min())
        check(f"{physics} imu", np.concatenate(err_yaw).max() < .02 and np.concatenate(err_v).max() < 1e-2, f"yaw rate error {np.concatenate(err_yaw).max():.4f} rad/s, velocity after one step {np.concatenate(err_v).max():.5f} m/s")
        check(f"{physics} wheels", abs(seen[0] - seen[1]) < .15, f"wheels {seen[0]:.2f} m/s, car {seen[1]:.2f} m/s"); check(f"{physics} race restarts together", together, "cars of one race end in the same step")
        env.reset(np.arange(16) * 300); env.out  # grid: the car behind sees the one in front
        o = env._obs(); s = o["lidar2d"].cpu().numpy(); front = s[1::4][:, 90:271].min(1); check(f"{physics} lidar sees a rival", front.max() < 1.6, f"nearest ahead of the second car {front.min():.2f} .. {front.max():.2f} m")
        env.close()

        # 3. put_back: cars that leave the road come back and the race goes on
        env = Env(A, 32, physics=physics, race=4, max_steps=10 ** 6, on_exit="put_back"); env.reset(); off = 0; other = 0
        for k in range(200): _, _, d = env.step(torch.tensor([[.0, 3.]], device=env.torch_dev).repeat(32, 1)); off += int((d == 1).sum()); other += int((d > 1).sum())
        lat = env.out["state"][:, 3].abs().max(); check(f"{physics} put_back", off > 20 and other == 0 and float(lat) < 1, f"{off} exits, race never restarted"); env.close()
    # solid walls: at 3 m/s without steering the cars slide along the walls and stay on the road; GPU and CPU agree for the first hit
    far = {}
    for physics in (["warp"] if gpu else []) + ["cpu"]:
        env = Env(A, 16, physics=physics, scene="track_wall", max_steps=10 ** 6, solid_walls=True, random_start=False, on_exit="put_back"); env.reset(np.arange(16) * 400); push = 0; exits = 0; wide = 0
        for k in range(160):
            _, _, d = env.step(torch.tensor([[.0, 3.]], device=env.torch_dev).repeat(16, 1)); push = np.maximum(push, env.wall.numpy()); exits += int((d > 0).sum()); wide = max(wide, float(env.out["state"][:, 3].abs().max()))
            if k == 25: far[physics] = env.qpos.numpy()[:, :3].copy()
        check(f"{physics} solid walls", (push > .05).mean() > .9 and exits == 0, f"{(push > .05).sum()} of 16 cars touched a wall, {exits} exits, largest distance from the centre line {wide:.2f} m"); env.close()
    if gpu: d = np.linalg.norm(far["warp"] - far["cpu"], axis=1); check("walls GPU against CPU", np.median(d) < .005 and d.max() < .05, f"after 1.3 s: median {np.median(d) * 1000:.2f} mm, largest {d.max() * 1000:.1f} mm")
    if gpu:
        d = np.abs(end["warp"] - end["cpu"]).max(0); check("contact GPU against CPU", d[:2].max() < .01, f"position {d[:2].max() * 1000:.2f} mm, speed {d[2:].max():.4f} m/s after 3 s with a crash")

    # 4. cameras show the rivals
    if gpu:
        from PIL import Image
        pics = {}
        for r in ("warp", "optix", "egl"):
            try: env = Env(A, 4, physics="warp", race=4, sensors=("rgb", "depth"), renderer=r, res=(320, 192))
            except Exception as e: print("SKIP", r, type(e).__name__, e); continue
            o = env.reset(np.array([500])); pics[r] = o["rgb"].cpu().numpy()[..., 2::-1], o["depth"].cpu().numpy(); env.close()
        ref = pics["warp"]
        for r, (c, z) in pics.items(): e = np.abs(np.minimum(z, 10) - np.minimum(ref[1], 10)); check(f"{r} camera", (e < .02).mean() > .97, f"{100 * (e < .02).mean():.1f}% of the depth pixels equal the Warp picture")
        if out: out.mkdir(parents=True, exist_ok=True); Image.fromarray(np.concatenate([np.concatenate(list(c), 1) for c, _ in pics.values()])).save(out / "race_cameras.png")
    print("ALL PASS" if not bad else f"FAILED: {bad}"); sys.exit(bool(bad))


if __name__ == "__main__": main()                                  # the OpenGL workers import this file again
