"""Basic behaviour of the car model."""
import numpy as np
import pytest

from ur_mujoco.vehicle import SingleTrackModel, TIRE_SETS


def drive(car, speed, steer, seconds, dt=0.01, s=None):
    s = car.init_state() if s is None else s
    for _ in range(int(round(seconds / dt))):
        s = car.step(s, car.from_ackermann(speed, steer), dt)
    return s


@pytest.mark.parametrize("tires", TIRE_SETS)
def test_straight_launch_reaches_speed(tires):
    car = SingleTrackModel(condition=tires)
    s = drive(car, 3.0, 0.0, 4.0)
    # vesc.yaml gains are what the stack believes; the real wheel speed is scaled by the tire's ERPM per m/s
    expected = 3.0 * car.speed_to_erpm_gain / car.kerpm
    assert abs(s["vw"] - expected) < 0.05
    assert abs(s["vx"] - expected) < 0.1


def test_left_steer_turns_left():
    car = SingleTrackModel(condition="normal")
    s = drive(car, 2.0, 0.0, 2.0)
    s = drive(car, 2.0, 0.2, 1.0, s=s)
    assert s["r"] > 0.5 and s["delta"] > 0.1


def test_lower_friction_slides_more():
    out = {}
    for tires in ("normal", "taped"):
        car = SingleTrackModel(condition=tires)
        s = drive(car, 4.0, 0.0, 3.0)
        s = drive(car, 4.0, 0.35, 1.5, s=s)
        out[tires] = abs(s["vy"]) / max(abs(s["vx"]), 1e-6)
    assert out["taped"] > out["normal"]


def test_batch_equals_single():
    car = SingleTrackModel(condition="slick")
    sb = car.init_state(n=3)
    singles = [car.init_state() for _ in range(3)]
    cmds = [(2.0, 0.1), (4.0, -0.2), (0.0, 0.0)]
    for _ in range(200):
        c = [car.from_ackermann(*u) for u in cmds]
        sb = car.step(sb, (np.array([u[0] for u in c]), np.array([u[1] for u in c])), 0.01)
        singles = [car.step(s, u, 0.01) for s, u in zip(singles, c)]
    for i, s in enumerate(singles):
        for k in ("x", "y", "yaw", "vx", "vy", "r", "vw"):
            assert sb[k][i] == pytest.approx(s[k], abs=1e-12)


def test_20ms_step_equals_two_10ms_steps():
    car = SingleTrackModel(condition="normal")
    a = car.init_state(vx=2.0); b = car.init_state(vx=2.0)
    for _ in range(100):
        u = car.from_ackermann(3.0, 0.15)
        a = car.step(a, u, 0.02)
        b = car.step(car.step(b, u, 0.01), u, 0.01)
    for k in ("x", "y", "yaw", "vx", "vy", "r", "vw", "cur"):
        assert a[k] == b[k]


def test_taped_alias():
    assert SingleTrackModel(condition="taped").condition == "unsuffixed"
    with pytest.raises(ValueError):
        SingleTrackModel(condition="ice")
