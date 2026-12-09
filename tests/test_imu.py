"""Chassis IMU: gravity at rest, centripetal acceleration in a steady turn, noise level."""
import numpy as np
import pytest

from ur_mujoco import RaceEnv
from ur_mujoco.sensors.imu_noise import REAL_IMU_CV7
from ur_mujoco.world import Track

OPEN = Track.from_polylines([[(80.0, -80.0), (80.0, 80.0)]], name="open")


def test_at_rest():
    env = RaceEnv(OPEN, lidar=None)
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
    for _ in range(20):
        obs, *_ = env.step([[0.0, 0.0]])
    assert obs["imu_accel"][0] == pytest.approx([0.0, 0.0, 9.80665], abs=1e-9)
    assert obs["imu_gyro"][0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


def test_steady_turn_centripetal():
    env = RaceEnv(OPEN, lidar=None, command_map="calibrated")
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
    for _ in range(600):
        obs, *_ = env.step([[0.15, 2.5]])
    v, r = obs["linear_vels_x"][0], obs["ang_vels_z"][0]
    ax, ay, az = obs["imu_accel"][0]
    assert r > 0.5 and obs["imu_gyro"][0][2] == pytest.approx(r)
    assert ay == pytest.approx(v * r, rel=0.05) and abs(ax) < 0.1 * ay


def test_cv7_noise_at_rest():
    env = RaceEnv(OPEN, lidar=None, imu_noise="cv7", seed=3)
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
    g = []
    for _ in range(4000):
        obs, *_ = env.step([[0.0, 0.0]])
        g.append(obs["imu_gyro"][0][2])
    g = np.asarray(g)
    # at rest: white noise plus a constant bias per episode, no vibration
    assert np.std(g) == pytest.approx(REAL_IMU_CV7["white"][2], rel=0.1)
