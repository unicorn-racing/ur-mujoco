"""Drive laps with a pure-pursuit controller on the track's centre line and save a GIF.

    python examples/pure_pursuit.py --track hall_oval_v1 --speed 3.5 --gif lap.gif
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from ur_mujoco import RaceEnv


def pure_pursuit(path: np.ndarray, x: float, y: float, yaw: float, lookahead: float, wheelbase: float = 0.33) -> float:
    """Steering angle toward the path point ``lookahead`` ahead of the closest point (closed path)."""
    i = int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y)))
    seg = np.hypot(*np.diff(np.vstack([path, path[:1]]), axis=0).T)
    j, run = i, 0.0
    while run < lookahead:
        run += seg[j]
        j = (j + 1) % len(path)
    dx, dy = path[j, 0] - x, path[j, 1] - y
    ly = -math.sin(yaw) * dx + math.cos(yaw) * dy               # target in the car frame
    ld = math.hypot(dx, dy)
    return math.atan2(2.0 * wheelbase * ly, ld * ld)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="hall_oval_v1")
    ap.add_argument("--speed", type=float, default=3.5)    # 4.0 runs wide into the outer duct on hall_oval_v1
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--tires", default="normal")
    ap.add_argument("--gif", default="")
    a = ap.parse_args()
    env = RaceEnv(a.track, laps_to_finish=a.laps, tires=a.tires, command_map="calibrated", seed=0)
    path = env.track.centerline
    obs, _, done, _ = env.reset()
    frames = []
    while not done and obs["time"] < 120:
        x, y, yaw = obs["poses_x"][0], obs["poses_y"][0], obs["poses_theta"][0]
        steer = pure_pursuit(path, x, y, yaw, lookahead=max(0.8, 0.35 * a.speed))
        obs, _, done, _ = env.step([[steer, a.speed]])
        if a.gif and round(obs["time"] / env.timestep) % 5 == 0:
            frames.append(env_frame(env, obs))
    print(f"{a.track}: laps {int(obs['lap_counts'][0])}, time {obs['lap_times'][0]:.2f} s, collision {bool(obs['collisions'][0])}")
    if a.gif:
        from ur_mujoco.viz import save_gif
        save_gif(frames, a.gif, fps=20)
        print("wrote", a.gif)


def env_frame(env, obs):
    from ur_mujoco.viz import draw_topdown
    return draw_topdown(env, obs)


if __name__ == "__main__":
    main()
