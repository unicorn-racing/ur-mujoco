"""RaceEnv: f1tenth_gym interface, contacts, laps, sensor rates, determinism."""
import math

import numpy as np
import pytest

from ur_mujoco import RaceEnv
from ur_mujoco.world import CAR_LENGTH, CAR_REAR_OVERHANG, Track

FRONT = CAR_LENGTH - CAR_REAR_OVERHANG                     # car front ahead of base_link

F110_KEYS = {"ego_idx", "scans", "poses_x", "poses_y", "poses_theta", "linear_vels_x", "linear_vels_y", "ang_vels_z",
             "collisions", "lap_times", "lap_counts"}


def pure_pursuit(path, x, y, yaw, lookahead):
    i = int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y)))
    seg = np.hypot(*np.diff(np.vstack([path, path[:1]]), axis=0).T)
    j, run = i, 0.0
    while run < lookahead:
        run += seg[j]; j = (j + 1) % len(path)
    dx, dy = path[j, 0] - x, path[j, 1] - y
    ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
    return math.atan2(2 * 0.33 * ly, dx * dx + dy * dy)


def test_api_shapes():
    env = RaceEnv("hall_oval_v1", num_agents=2, timestep=0.02)
    obs, reward, done, info = env.reset()
    assert F110_KEYS <= set(obs) and reward == pytest.approx(0.02) and done is False
    assert obs["scans"].shape == (2, 1081) and obs["imu_accel"].shape == (2, 3)
    obs, *_ = env.step(np.zeros((2, 2)))
    assert obs["time"] == pytest.approx(0.02)


def test_two_laps_on_the_oval():
    env = RaceEnv("hall_oval_v1", laps_to_finish=2, command_map="calibrated")
    obs, _, done, _ = env.reset()
    while not done:
        st = pure_pursuit(env.track.centerline, obs["poses_x"][0], obs["poses_y"][0], obs["poses_theta"][0], 1.1)
        obs, _, done, _ = env.step([[st, 3.0]])
    assert obs["collisions"][0] == 0 and obs["lap_counts"][0] == 2
    assert 24.0 < obs["lap_times"][0] < 32.0                  # 2 x 39.9 m at a bit under 3 m/s


def test_wall_contact_stops_the_car():
    t = Track.from_polylines([[(5.0, -2.0), (5.0, 2.0)]], thickness=0.1, name="wall")
    env = RaceEnv(t, command_map="calibrated")
    obs, _, done, _ = env.reset(poses=[[0.0, 0.0, 0.0]])
    n = 0
    while not done and n < 1000:
        obs, _, done, _ = env.step([[0.0, 3.0]]); n += 1
    assert done and obs["collisions"][0] == 1
    front = obs["poses_x"][0] + FRONT
    assert 4.9 < front < 4.97                                # at the wall face (4.95), not through it
    for _ in range(50):                                      # pushing on does not go further
        obs, *_ = env.step([[0.0, 3.0]])
    assert obs["poses_x"][0] + FRONT < 4.97
    for _ in range(150):                                     # it can back out
        obs, *_ = env.step([[0.0, -1.0]])
    assert obs["poses_x"][0] + FRONT < 4.6


def test_car_hits_car():
    t = Track.from_polylines([[(20.0, -2.0), (20.0, 2.0)]], thickness=0.1, name="far")
    env = RaceEnv(t, num_agents=2, command_map="calibrated")
    obs, _, done, _ = env.reset(poses=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    for _ in range(300):
        obs, _, done, _ = env.step([[0.0, 3.0], [0.0, 0.0]])
        if done:
            break
    assert done and obs["collisions"].tolist() == [1.0, 1.0]


def test_scan_rate_and_stamps():
    env = RaceEnv("hall_oval_v1")
    obs, *_ = env.reset()
    stamps = {obs["scan_time"]}
    for _ in range(100):
        obs, *_ = env.step([[0.0, 1.0]])
        stamps.add(round(obs["scan_time"], 6))
    assert len(stamps) == 41                                 # 40 Hz over 1 s, plus the one at t = 0
    env5 = RaceEnv("hall_oval_v1", physics_dt=0.005)
    obs, *_ = env5.reset()
    st = []
    for _ in range(100):
        obs, *_ = env5.step([[0.0, 1.0]])
        st.append(obs["scan_time"])
    assert np.allclose(np.diff(sorted(set(np.round(st, 6)))), 0.025)


def test_vesc_yaml_pulls_right_calibrated_does_not():
    out = {}
    for cm in ("vesc_yaml", "calibrated"):
        env = RaceEnv(Track.from_polylines([[(50.0, -5.0), (50.0, 5.0)]], name="open"), command_map=cm, lidar=None)
        obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
        for _ in range(300):
            obs, *_ = env.step([[0.0, 2.0]])
        out[cm] = obs["poses_y"][0]
    assert out["vesc_yaml"] < -0.3                           # the real car's vesc.yaml zero is 2.5 deg right
    assert abs(out["calibrated"]) < 0.01


def test_same_seed_same_run():
    runs = []
    for _ in range(2):
        env = RaceEnv("f", seed=7, imu_noise="cv7")
        obs, *_ = env.reset()
        for _ in range(50):
            obs, *_ = env.step([[0.05, 2.0]])
        runs.append(obs)
    for k in ("scans", "poses_x", "imu_accel", "imu_gyro"):
        assert np.array_equal(runs[0][k], runs[1][k])
