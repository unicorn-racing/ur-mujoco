"""Live web viewer: page, scene and files over HTTP, state over the WebSocket, nothing outside its folders."""
import json
import socket
import urllib.error
import urllib.request

import numpy as np
import pytest

pytest.importorskip("websockets")
from websockets.sync.client import connect  # noqa: E402

from ur_mujoco import RaceEnv  # noqa: E402
from ur_mujoco.viewer import Viewer, scene_of, state_of  # noqa: E402

import os, sys  # noqa: E402,E401
sys.path.insert(0, os.path.dirname(__file__))


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read(), r.headers.get("Content-Type")
    except urllib.error.HTTPError as e:
        return e.code, b"", None


@pytest.fixture
def served():
    env = RaceEnv("hall_oval_v1", num_agents=2, lidar="gl5", car_visual=False)
    v = Viewer(env, port=free_port(), quiet=True)
    yield env, v
    v.close()


def test_page_scene_and_files(served):
    env, v = served
    code, body, ctype = get(v.url + "/")
    assert code == 200 and b"importmap" in body
    code, body, _ = get(v.url + "/scene.json")
    sc = json.loads(body)
    assert sc["num_cars"] == 2 and len(sc["ducts"]) == 2 and sc["lidar"]["range_max"] == 10.0
    code, _, ctype = get(v.url + "/static/vendor/three.module.min.js")
    assert code == 200 and ctype == "text/javascript"
    assert get(v.url + "/data/textures/duct_weave.png")[0] == 200


@pytest.mark.parametrize("path", ["/static/../__init__.py", "/assets/x/y.obj", "/data/tracks/f/f.yaml", "/etc/passwd",
                                  "/static/.hidden", "/static/%2e%2e/__init__.py"])
def test_nothing_outside_its_folders(served, path):
    env, v = served
    s = socket.create_connection(("127.0.0.1", v.port), timeout=5)       # raw request: no client-side path cleaning
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode())
    head = s.recv(64).decode(errors="replace"); s.close()
    assert " 404 " in head


def test_state_over_websocket(served):
    env, v = served
    obs, *_ = env.reset()
    for _ in range(30):
        obs, *_ = env.step([[0.1, 2.0], [0.0, 1.0]])
    v.update(obs)
    with connect(f"ws://127.0.0.1:{v.port}/ws") as ws:
        st = json.loads(ws.recv(timeout=5))
    assert st["t"] == pytest.approx(0.3) and len(st["cars"]) == 2
    assert st["cars"][0]["x"] == pytest.approx(obs["poses_x"][0], abs=1e-4)
    assert st["cars"][0]["steer"] == pytest.approx(obs["steering_angle"][0], abs=1e-4)
    assert len(st["scan"]) % 2 == 0 and len(st["scan"]) > 100


def test_scan_points_are_where_the_beams_end():
    env = RaceEnv("hall_oval_v1", lidar="hokuyo", scan_noise=False, car_visual=False)
    obs, *_ = env.reset()
    st = state_of(env, obs, scan_every=1)
    p = np.asarray(st["scan"]).reshape(-1, 2)
    x, y, yaw = obs["poses_x"][0], obs["poses_y"][0], obs["poses_theta"][0]
    lx, ly = x + 0.27 * np.cos(yaw), y + 0.27 * np.sin(yaw)
    r = obs["scans"][0]
    assert np.allclose(np.sort(np.hypot(p[:, 0] - lx, p[:, 1] - ly)), np.sort(r[r < 60]), atol=2e-3)
    assert scene_of(env)["car"] is None


def test_agent_camera_image_is_sent_as_jpeg():
    from test_camera import _can_render
    if not _can_render():
        pytest.skip("no OpenGL context")
    env = RaceEnv("hall_oval_v1", lidar=None, camera="front", car_visual=False)
    v = Viewer(env, port=free_port(), quiet=True)
    try:
        sc = json.loads(get(v.url + "/scene.json")[1])
        assert sc["camera"]["width"] == 640 and sc["camera"]["rate_hz"] == 25.0
        obs, *_ = env.reset()
        v.update(obs)
        got = {}
        with connect(f"ws://127.0.0.1:{v.port}/ws") as ws:
            for _ in range(4):
                m = ws.recv(timeout=5)
                got[type(m).__name__] = m
                if len(got) == 2:
                    break
        jpg = got["bytes"]
        assert jpg[:3] == b"\xff\xd8\xff"                                   # a JPEG
        from io import BytesIO

        from PIL import Image
        assert Image.open(BytesIO(jpg)).size == (640, 480)
    finally:
        v.close()
