"""Check the servers and the message protocol of the viewer without a browser (under a minute, needs the car files).

    python -m racing.viewer.test_viewer ASSETS

It drives with keyboard messages over the websocket, records, and opens the recording with the replay server.
"""
import json
import math
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from websockets.sync.client import connect

from racing import core
from racing.viewer import common, drive, replay
from racing.viewer.session import Session

ASSETS = sys.argv[1]


def get(port, path):
    return urllib.request.urlopen(f"http://127.0.0.1:{port}/{path}", timeout=30).read()


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        raise SystemExit(1)


def steering(line, car, max_delta):
    """A tiny pure pursuit on the pose in a frame: stands in for a person at the keyboard. Returns -1..1."""
    x, y, _, w, qx, qy, qz = car["q"]
    yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    target = line.p[int((car["s"] + 0.7) / line.ds) % line.n]
    angle = math.atan2(target[1] - y, target[0] - x) - yaw
    return max(-1.0, min(1.0, math.atan(2 * core.WHEELBASE * math.sin(angle) / 0.7) / max_delta))


def next_frame(ws):
    return json.loads(ws.recv(timeout=20))


def drive_a_while(session, seconds_wanted, out):
    """Start the drive server, act as the page, return the last frame and the port of the thread."""
    session.out_folder = out
    port = common.free_ports("127.0.0.1", 1)[0]
    thread = threading.Thread(target=session.run, args=("127.0.0.1", port), kwargs=dict(mode="drive"), daemon=True)
    thread.start()
    for _ in range(300):
        try:
            config = json.loads(get(port, "config.json"))
            break
        except OSError:
            time.sleep(0.1)
    check(config["mode"] == "drive" and config["names"][0] == "human", "drive server: config.json")
    check(b"viewer.js" in get(port, "") and b"OrbitControls" in get(port, "viewer.js") and len(get(port, "three.module.min.js")) > 10000, "page files are served")
    header, arrays = common.unpack(get(port, "scene.bin"))
    check({"road_top", "sides", "wall0", "wall1"} <= set(header["meshes"]) and len(header["parts"]) == 15 and arrays["road_top.f"].max() < len(arrays["road_top.v"]),
          f"scene.bin: {len(header['meshes'])} track meshes, {len(header['parts'])} car parts")
    for bad in ("../session.py", "nothing.js"):
        try:
            get(port, bad)
            check(False, f"{bad} must not be served")
        except urllib.error.HTTPError as error:
            check(error.code == 404, f"{bad} is not served")

    with connect(f"ws://127.0.0.1:{config['ws_port']}/", max_size=None) as ws:
        send = lambda **m: ws.send(json.dumps(m))
        frame = next_frame(ws)
        check(len(frame["lidar"]) == 361 and len(frame["camera"]) > 500 and len(frame["cars"]) == session.n, "frame: cars, 361 LiDAR ranges, camera picture")
        ws.send("not json")
        send(type="limit", speed="fast")            # must not stop the server
        send(type="limit", speed=2.5)
        for _ in range(12):
            send(type="input", steer=1, throttle=0)  # left; the page repeats its input like this
            frame = next_frame(ws)
        check(frame["cars"][0]["steer"] > 0.2, f"left key: steering {math.degrees(frame['cars'][0]['steer']):.1f} deg")
        send(type="restart")
        time.sleep(0.2)
        send(type="record", on=True)
        start, end = None, time.time() + seconds_wanted
        line = session.env.line
        while time.time() < end:
            frame = next_frame(ws)
            car = frame["cars"][0]
            start = start or car["q"][:2]
            send(type="input", steer=steering(line, car, session.env.max_delta), throttle=1)
            if car["laps"]:
                break
        moved = math.dist(start, car["q"][:2])
        check(moved > 1 and car["speed"] > 1, f"car moves: {moved:.1f} m from the start, {car['speed']:.2f} m/s (limit 2.5)")
        check(car["lap_time"] is not None and car["lap_time"] > 0, f"lap timer runs: lap {car['lap']}, {car['lap_time']} s, laps {car['laps']}, exits {car['exits']}")
        for _ in range(25):
            send(type="input", brake=True)
            frame = next_frame(ws)
        check(abs(frame["cars"][0]["speed"]) < 0.3, f"brake: {frame['cars'][0]['speed']:.2f} m/s")
        exits = frame["cars"][0]["exits"]
        send(type="reset")
        for _ in range(5):
            frame = next_frame(ws)
        check(frame["cars"][0]["exits"] == exits + 1, "reset key: the car is put back and it counts as an exit")
        send(type="record", on=False)
        for _ in range(100):
            frame = next_frame(ws)
            if frame["message"].startswith("saved"):
                break
        check(frame["message"].startswith("saved"), frame["message"])
        for _ in range(15):
            send(type="input", throttle=1)
            frame = next_frame(ws)
    with connect(f"ws://127.0.0.1:{config['ws_port']}/", max_size=None) as ws:     # a slow page: it does not answer
        ws.send(json.dumps(dict(type="ack", n=next_frame(ws)["n"])))
        time.sleep(1.0)
        got = []
        try:
            while True:
                got.append(json.loads(ws.recv(timeout=0.2))["n"])
        except TimeoutError:
            pass
        check(len(got) <= 4, f"slow page: {len(got)} frames waiting after 1 s, not 20")
    time.sleep(1.0)                                 # the page is gone: the clock must stop
    t = session.k
    time.sleep(0.5)
    check(session.k == t, "no page: the simulation waits")
    session.stopped = True
    thread.join(timeout=20)
    return Path(frame["message"].split(" ", 1)[1])


def check_recording(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    steps = len(d["cmd"])
    for name, shape in (("obs_lidar2d", (361,)), ("obs_imu", (6,)), ("obs_wheels", (4,)), ("obs_rgb", (96, 160, 4))):
        check(name in d.files and d[name].shape == (steps, 1) + shape, f"recording: {name} {d[name].shape}")
    check(meta["names"][0] == "human" and np.abs(d["cmd"][:, 0, 1]).max() > 1, f"recording: {steps} steps ({meta['seconds']} s), laps {meta['cars'][0]['laps']}")
    pages = replay.make_pages([path])
    port = common.free_ports("127.0.0.1", 1)[0]
    server = common.serve_http("127.0.0.1", port, pages)
    header, arrays = common.unpack(get(port, "log0.bin"))
    check(json.loads(get(port, "config.json"))["mode"] == "replay" and arrays["qpos"].shape == (steps, meta["K"], 7) and header["cars"][0]["driver"] == "human",
          "replay server opens the recording")
    check(len(common.unpack(get(port, "scene.bin"))[1]["road_top.v"]) > 100, "replay server: scene.bin")
    server.shutdown()


def main():
    start = time.time()
    check(drive.split_names("pure_pursuit,pure_pursuit?speed=2,look=1") == ["pure_pursuit", "pure_pursuit?speed=2,look=1"], "--rivals names")
    out = Path(tempfile.mkdtemp(prefix="viewer_test_"))
    session = drive.make_session(ASSETS, ["pure_pursuit?speed=1.5"])
    path = drive_a_while(session, 12, out)
    check_recording(path)
    live = Session(ASSETS, [core.load("pure_pursuit"), core.load("pure_pursuit?speed=3")], ["a", "b"])
    for _ in range(40):
        frame = live.step()
    a, b = frame["cars"]
    check(b["speed"] > a["speed"] + 0.5 and "camera" not in frame, f"live: two ghost cars, {a['speed']:.2f} and {b['speed']:.2f} m/s")
    path.unlink()
    out.rmdir()
    print(f"all checks passed in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
