"""Camera: field of view, image geometry (a car ahead has the expected size and position), rate, own car hidden."""
import json
import math

import numpy as np
import pytest
from PIL import Image

from ur_mujoco import RaceEnv
from ur_mujoco.sensors import FRONT
from ur_mujoco.world import CAR_REAR_OVERHANG, CAR_WIDTH, Hall, Track

OPEN = Track.from_polylines([[(60.0, -60.0), (60.0, 60.0)]], name="open")


def _can_render():
    try:
        env = RaceEnv(OPEN, lidar=None, camera="front")
        env.reset()
        env.close()
        return True
    except Exception:
        return False


needs_gl = pytest.mark.skipif(not _can_render(), reason="no OpenGL context (set MUJOCO_GL=egl or osmesa)")


def test_front_camera_spec():
    assert math.degrees(FRONT.hfov) == pytest.approx(129.0, abs=0.1)
    assert math.degrees(FRONT.vfov) == pytest.approx(115.0, abs=0.1)
    fx, fy, cx, cy = FRONT.intrinsics()
    assert fx == pytest.approx(640 * 5.0 / 20.955) and (cx, cy) == (320, 240)


def blue_mask(img):
    r, g, b = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    return (b > 150) & (r < 120) & (b - g > 60)


@needs_gl
def test_car_ahead_size_and_position():
    env = RaceEnv(OPEN, num_agents=2, lidar=None, camera="front", car_visual=False)
    d = 2.0
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0], [d, 0.0, 0.0]])
    img = obs["images"][0]
    assert img.shape == (480, 640, 3) and img.dtype == np.uint8
    m = blue_mask(img)[:250]                                     # above the own car, which fills the bottom of the image
    cols = np.flatnonzero(m.any(axis=0))
    assert cols.size, "the car ahead is not in the image"
    # the widest row is the bottom of the other car's rear face (floor level); its depth along the tilted optical axis
    from ur_mujoco.world import BASE_LINK_HEIGHT
    th = math.radians(FRONT.pitch_deg)
    dx = d - CAR_REAR_OVERHANG - FRONT.mount[0]
    depth = dx * math.cos(th) + (BASE_LINK_HEIGHT + FRONT.mount[2]) * math.sin(th)
    fx = FRONT.intrinsics()[0]
    widest = max(np.ptp(np.flatnonzero(r)) + 1 for r in m if r.any())
    assert widest == pytest.approx(fx * CAR_WIDTH / depth, abs=2)
    assert 0.5 * (cols.max() + cols.min()) == pytest.approx(319.5, abs=1.5)


@needs_gl
def test_camera_rate_25hz():
    env = RaceEnv(OPEN, lidar=None, camera="front")
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
    t = {obs["image_time"]}
    for _ in range(100):
        obs, *_ = env.step([[0.0, 1.0]])
        t.add(round(obs["image_time"], 6))
    assert len(t) == 26 and np.allclose(np.diff(sorted(t)), 0.04)


def tiny_hall(tmp_path, colour=(255, 0, 0)):
    """A hall with one textured wall: a 4 x 1 m quad at x = 3 in the hall frame, facing -x."""
    d = tmp_path / "hall_t"
    (d / "meshes").mkdir(parents=True); (d / "textures").mkdir()
    Image.fromarray(np.full((8, 8, 3), colour, np.uint8)).save(d / "textures" / "red.png")
    v = [(3, -2, 0), (3, 2, 0), (3, 2, 1), (3, -2, 0), (3, 2, 1), (3, -2, 1)]
    vt = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
    obj = "".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join(f"vt {a} {b}\n" for a, b in vt)
    obj += "f 1/1 3/3 2/2\nf 4/4 6/6 5/5\n"                    # facing -x, toward the car
    (d / "meshes" / "wall.obj").write_text(obj)
    (d / "hall.json").write_text(json.dumps({"name": "hall_t", "materials": {"wall": {"rgba": [1, 1, 1, 1], "texture": "textures/red.png"}},
                                             "meshes": [{"file": "meshes/wall.obj", "material": "wall", "triangles": 2}]}))
    return str(d)


def test_hall_is_placed_and_seen_by_the_lidar(tmp_path):
    path = tiny_hall(tmp_path)
    # track frame 1 m along x in the hall frame: the wall (x = 3 in the hall) is at x = 2 in the track frame
    hall = Hall.load("hall_t", path=path, transform=(1.0, 0.0, 0.0))
    env = RaceEnv(OPEN, hall=hall, scan_noise=False)
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
    assert obs["scans"][0][1081 // 2] == pytest.approx(2.0 - 0.27, abs=1e-6)


@needs_gl
def test_hall_texture_in_the_image(tmp_path):
    hall = Hall.load("hall_t", path=tiny_hall(tmp_path), transform=(0.0, 0.0, 0.0))
    env = RaceEnv(OPEN, lidar=None, camera="front", hall=hall)
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
    c = obs["images"][0][190:210, 310:330].reshape(-1, 3).mean(axis=0)   # the wall's band (camera 0.29 m up, 10 deg down)
    assert c[0] > 120 and c[1] < 60 and c[2] < 60                 # red wall straight ahead


def test_missing_hall_explains_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="convert_hall.py"):
        Hall.load("hall_v2", path=str(tmp_path / "nothing"))


def tiny_car(tmp_path):
    """A car with a red box body and four small wheels."""
    d = tmp_path / "car_t"
    (d / "meshes").mkdir(parents=True)
    box = ("v 0 -0.1 0.02\nv 0.4 -0.1 0.02\nv 0.4 0.1 0.02\nv 0 0.1 0.02\nv 0 -0.1 0.15\nv 0.4 -0.1 0.15\nv 0.4 0.1 0.15\nv 0 0.1 0.15\n"
           "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n")
    (d / "meshes" / "body.obj").write_text(box)
    (d / "meshes" / "wheel.obj").write_text(box.replace("0.4", "0.05").replace("0.1 ", "0.02 "))
    parts = [{"part": "body", "file": "meshes/body.obj", "material": "red", "centre": [0, 0, 0], "triangles": 12}]
    for w, (x, y) in {"fl_wheel": (0.33, 0.13), "fr_wheel": (0.33, -0.13), "rl_wheel": (0, 0.13), "rr_wheel": (0, -0.13)}.items():
        parts.append({"part": w, "file": "meshes/wheel.obj", "material": "red", "centre": [x, y, 0.0525], "triangles": 12})
    (d / "car.json").write_text(json.dumps({"name": "t", "wheel_radius": 0.0525, "materials": {"red": {"rgba": [1, 0, 0, 1]}},
                                            "parts": parts}))
    return str(d)


def test_car_visual_wheels_follow_the_car(tmp_path):
    from ur_mujoco.world import CarVisual
    env = RaceEnv(OPEN, lidar=None, car_visual=CarVisual.load(path=tiny_car(tmp_path)), command_map="calibrated")
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0]])
    for _ in range(100):
        obs, *_ = env.step([[0.2, 1.0]])
    q = env.data.qpos
    assert q[env._steer_q[0][0]] == pytest.approx(obs["steering_angle"][0]) and obs["steering_angle"][0] > 0.1
    assert q[env._spin_q[0][2]] > 5.0                                  # about 1 m / 0.0525 m of rolling


@needs_gl
def test_car_meshes_drawn_and_own_front_in_view(tmp_path):
    from ur_mujoco.world import CarVisual
    env = RaceEnv(OPEN, num_agents=2, lidar=None, camera="front", car_visual=CarVisual.load(path=tiny_car(tmp_path)))
    obs, *_ = env.reset(poses=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    img = obs["images"][0].astype(int)
    red = (img[..., 0] > 150) & (img[..., 1] < 80) & (img[..., 2] < 80)
    assert red[:300, 280:360].any()                                   # the other car, ahead
    assert red[420:, 200:440].any()                                   # its own front, at the bottom (camera on the box)
    assert not blue_mask(obs["images"][0]).any()                      # no boxes drawn when meshes are there
    chase = env.render_camera(0, "chase", 320, 240)
    assert chase.shape == (240, 320, 3)


def test_front_camera_mount_is_on_the_detection_box():
    from ur_mujoco.world import DETECTION_BOX_CENTRE, DETECTION_BOX_SIZE, BASE_LINK_HEIGHT
    x, y, z = FRONT.mount
    assert x >= 0.5 * DETECTION_BOX_SIZE[0]                       # in front of the box face, not inside it
    top = DETECTION_BOX_CENTRE[2] + 0.5 * DETECTION_BOX_SIZE[2] - BASE_LINK_HEIGHT
    assert 0 < top - z < 0.05 and FRONT.pitch_deg == 10.0
