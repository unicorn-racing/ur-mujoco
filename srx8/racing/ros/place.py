"""Put one car of a CPU-physics Env somewhere, standing still (used for /sim/initialpose and by the safety test)."""
import math

import mujoco
import numpy as np
import warp as wp


def place(env, car, x, y, yaw):
    """x, y: position of the car origin (rear axle) [m], yaw [rad]. Height and tilt come from the nearest road point."""
    assert not env.gpu, "place() needs Env(physics='cpu')"
    line = env.line
    z_now = float(env.sim.qpos[car, 2])
    cost = (line.p[:, 0] - x) ** 2 + (line.p[:, 1] - y) ** 2 + 0.1 * (line.p[:, 2] - z_now) ** 2   # the bridge deck or below it
    i = int(np.argmin(cost))
    turn = yaw - line.yaw[i]
    pitch, bank = line.pitch[i] * math.cos(turn), line.bank[i] * math.cos(turn)
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(-pitch), math.sin(-pitch)
    cx, sx = math.cos(-bank), math.sin(-bank)
    R = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
         @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    z = line.p[i, 2] if line.track else 0.0
    pose = np.r_[x, y, z + 0.003, q].astype(np.float32)
    env.sim.reset(car, pose)
    env.sim.qpos[car], env.sim.qvel[car], env.sim.vis[car] = pose, 0, 0
    env._upload()
    wp.to_torch(env.task.idx)[car] = i
    done = wp.to_torch(env.done_dev)
    done[car] = 1                        # tell the IMU / wheel model that this car jumped
    env._motion()
    wp.synchronize()
    done[car] = 0
    env._sense()
    env._host_scan()
    wp.synchronize()
    return i
