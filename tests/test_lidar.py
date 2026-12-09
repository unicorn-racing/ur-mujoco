"""2D lidar: ranges match geometry, beam order, other cars, no-return value, noise."""
import math

import numpy as np
import pytest

from ur_mujoco import RaceEnv
from ur_mujoco.sensors import GL5, HOKUYO
from ur_mujoco.world import CAR_REAR_OVERHANG, Track

HALF = 5.0     # square room, inner faces at +-HALF
TH = 0.1


def room():
    a = HALF + TH / 2
    return Track.from_polylines([[(-a, -a), (a, -a), (a, a), (-a, a), (-a, -a)]], thickness=TH, name="room")


def expected_room(x, y, angles):
    """Distance from (x, y) to the inner faces of the square along each angle."""
    c, s = np.cos(angles), np.sin(angles)
    with np.errstate(divide="ignore"):
        tx = np.where(c > 0, (HALF - x) / c, np.where(c < 0, (-HALF - x) / c, np.inf))
        ty = np.where(s > 0, (HALF - y) / s, np.where(s < 0, (-HALF - y) / s, np.inf))
    return np.minimum(tx, ty)


@pytest.mark.parametrize("spec", [HOKUYO, GL5])
def test_ranges_match_geometry(spec):
    env = RaceEnv(room(), lidar=spec, scan_noise=False)
    x, y, yaw = -1.3, 0.7, 0.4
    obs, *_ = env.reset(poses=[[x, y, yaw]])
    r = obs["scans"][0]
    assert r.shape == (spec.beams,)
    lx, ly = x + math.cos(yaw) * spec.mount[0], y + math.sin(yaw) * spec.mount[0]
    want = expected_room(lx, ly, yaw + spec.angles())
    assert np.max(np.abs(r - want)) < 1e-6


def test_beam_order_right_to_left():
    env = RaceEnv(room(), scan_noise=False)
    obs, *_ = env.reset(poses=[[0.0, -3.0, 0.0]])            # wall 2 m to the right, 8 m to the left
    a, r = HOKUYO.angles(), obs["scans"][0]
    assert a[0] == pytest.approx(-0.75 * math.pi) and a[-1] == pytest.approx(0.75 * math.pi)
    assert r[np.argmin(np.abs(a + math.pi / 2))] == pytest.approx(2.0, abs=1e-6)
    assert r[np.argmin(np.abs(a - math.pi / 2))] == pytest.approx(8.0, abs=1e-6)


def test_sees_other_car_not_itself():
    env = RaceEnv(room(), num_agents=2, scan_noise=False)
    obs, *_ = env.reset(poses=[[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    r0 = obs["scans"][0]
    mid = HOKUYO.beams // 2
    # ego laser at -2 + 0.27 m, 0.18 m up: it meets the other car's detection box (its rear face 0.065 m behind the axle)
    from ur_mujoco.world import DETECTION_BOX_SIZE
    assert r0[mid] == pytest.approx((0.0 - 0.5 * DETECTION_BOX_SIZE[0]) - (-2.0 + HOKUYO.mount[0]), abs=1e-6)
    assert np.min(obs["scans"][1]) > 0.3                     # no beam hits its own body


def test_no_return_value():
    t = Track.from_polylines([[(3.0, -1.0), (3.0, 1.0)]], thickness=0.1, name="one wall")
    for spec in (HOKUYO, GL5):
        env = RaceEnv(t, lidar=spec, scan_noise=False)
        obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
        r = obs["scans"][0]
        miss = np.abs(spec.angles()) > 1.0
        assert np.all(r[miss] == spec.no_return)
        assert np.all(r[spec.beams // 2] < 3.0)


def test_noise_level():
    env = RaceEnv(room(), scan_noise=True, seed=1)
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
    lx = HOKUYO.mount[0]
    err = obs["scans"][0] - expected_room(lx, 0.0, HOKUYO.angles())
    assert np.std(err) == pytest.approx(HOKUYO.noise_std, rel=0.15)


def test_gl5_sees_10_m_hokuyo_farther():
    t = Track.from_polylines([[(12.27, -3.0), (12.27, 3.0)], [(9.27, -8.0), (9.27, -6.0)]], thickness=0.1, name="far walls")
    for spec, sees_12 in ((GL5, False), (HOKUYO, True), (GL5.with_(range_max=25.0), True)):
        env = RaceEnv(t, lidar=spec, scan_noise=False)
        obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
        r = obs["scans"][0]
        mid = spec.beams // 2
        assert spec.range_max >= 10.0
        if sees_12:
            # wall face at 12.22 m, laser at 0.27 m; GL-5's middle beam (1500 beams) is 0.09 deg off the axis
            assert r[mid] == pytest.approx((12.27 - 0.05 - spec.mount[0]) / math.cos(spec.angles()[mid]), abs=1e-6)
        else:
            assert r[mid] == spec.no_return                                          # 11.95 m: beyond 10 m
    assert GL5.range_max == 10.0


def test_laser_height_is_base_link_plus_mount():
    from ur_mujoco.world import BASE_LINK_HEIGHT
    h = BASE_LINK_HEIGHT + HOKUYO.mount[2]                      # 0.1795 m above the floor
    for wall_h, seen in ((h - 0.01, False), (h + 0.01, True)):
        t = Track.from_polylines([[(3.0, -1.0), (3.0, 1.0)]], thickness=0.1, wall_height=wall_h, name="low wall")
        env = RaceEnv(t, scan_noise=False)
        obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
        assert (obs["scans"][0][HOKUYO.beams // 2] < 3.0) == seen


def test_detection_box_meets_the_roboracer_rule_and_is_seen():
    """Every horizontal slice 10-30 cm above the floor holds at least 12 x 12 cm of the car; a lidar sees it up there."""
    from ur_mujoco.world import CAR_HEIGHT, CAR_WIDTH, DETECTION_BOX_CENTRE, DETECTION_BOX_SIZE
    lo = DETECTION_BOX_CENTRE[2] - 0.5 * DETECTION_BOX_SIZE[2]
    hi = DETECTION_BOX_CENTRE[2] + 0.5 * DETECTION_BOX_SIZE[2]
    for z in np.linspace(0.10, 0.30, 41):
        in_box = lo <= z <= hi and min(DETECTION_BOX_SIZE[:2]) >= 0.12 - 0.006      # 126.5 mm >= 12 cm (rule)
        in_body = z <= CAR_HEIGHT and CAR_WIDTH >= 0.12
        assert in_box or in_body, z
    # a lidar 0.28 m up (above the car body) sees the other car only through its box
    env = RaceEnv(room(), num_agents=2, scan_noise=False,
                  lidar=HOKUYO.with_(mount=(0.27, 0.0, 0.28 - 0.0525)))
    obs, *_ = env.reset(poses=[[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert obs["scans"][0][HOKUYO.beams // 2] == pytest.approx(-0.065 - (-2.0 + 0.27), abs=1e-6)
