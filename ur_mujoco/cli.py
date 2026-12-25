"""Command line: ``ur-mujoco view``, ``ur-mujoco fetch-hall``, ``ur-mujoco fetch-car``."""
from __future__ import annotations

import argparse

import math
import sys
import time
import webbrowser

from .assets import CARS, HALLS, fetch_car, fetch_hall


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ur-mujoco")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-hall", help="download the lab hall (checked by sha256) into ~/.local/share/ur-mujoco")
    f.add_argument("name", nargs="?", default="hall_v2", choices=sorted(HALLS))
    f.add_argument("--file", help="use a downloaded archive instead of the GitHub release")
    f.add_argument("--url", help="download from this URL instead of the GitHub release")
    f.add_argument("--dest", help="folder to unpack into (default $UR_MUJOCO_ASSETS or ~/.local/share/ur-mujoco)")
    c = sub.add_parser("fetch-car", help="download the car's meshes (checked by sha256) into ~/.local/share/ur-mujoco")
    c.add_argument("name", nargs="?", default="car_unicorn_5", choices=sorted(CARS))
    c.add_argument("--file"); c.add_argument("--url"); c.add_argument("--dest")
    v = sub.add_parser("view", help="a demo race at real time, shown live in the browser (three.js)")
    v.add_argument("--track", default="hall_oval_v1", help="hall_oval_v1 or f")
    v.add_argument("--cars", type=int, default=2)
    v.add_argument("--speeds", default="3.5,2.6,3.0,2.2", help="m/s per car, comma separated")
    v.add_argument("--tires", default="normal")
    v.add_argument("--lidar", default="gl5")
    v.add_argument("--no-hall", action="store_true")
    v.add_argument("--no-camera", action="store_true", help="do not render the agent's camera (no corner image)")
    v.add_argument("--host", default="127.0.0.1", help="0.0.0.0 makes it reachable from other computers")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--rate", type=float, default=1.0, help="simulation speed: 1 = real time")
    v.add_argument("--no-browser", action="store_true", help="do not open the page (it opens by itself on Windows)")
    a = ap.parse_args(argv)
    if a.cmd == "view":
        view(a)
    elif a.cmd == "fetch-hall":
        print("installed", fetch_hall(a.name, file=a.file, url=a.url, dest_root=a.dest))
    elif a.cmd == "fetch-car":
        print("installed", fetch_car(a.name, file=a.file, url=a.url, dest_root=a.dest))


def view(a) -> None:
    from .drivers import CentrelineDriver
    from .env import RaceEnv
    from .viewer import Viewer

    hall = not a.no_hall and a.track == "hall_oval_v1"
    env = RaceEnv(a.track, num_agents=a.cars, hall=hall, lidar=a.lidar, tires=a.tires, command_map="calibrated",
                  laps_to_finish=10 ** 6, camera=None if a.no_camera else "front")
    speeds = [float(x) for x in a.speeds.split(",")]
    drivers = [CentrelineDriver(env.track.centerline, speeds[k % len(speeds)]) for k in range(a.cars)]
    viewer = Viewer(env, host=a.host, port=a.port)
    if a.host == "0.0.0.0":
        print("listening on all interfaces: anyone on this network can open it")
    x, y, yaw = env.track.start_pose
    poses = [(x - 1.2 * k * math.cos(yaw), y - 1.2 * k * math.sin(yaw), yaw) for k in range(a.cars)]
    print("Ctrl-C to stop", flush=True)
    if sys.platform == "win32" and not a.no_browser:     # a Linux computer is often used over SSH
        webbrowser.open(viewer.url)
    try:
        while True:
            obs, _, done, _ = env.reset(poses=poses)
            t0 = time.perf_counter()
            while not done:
                act = [drivers[k](obs["poses_x"][k], obs["poses_y"][k], obs["poses_theta"][k]) for k in range(a.cars)]
                act = [[s, 0.0] if obs["collisions"][k] else [s, v] for k, (s, v) in enumerate(act)]
                obs, _, done, _ = env.step(act)
                viewer.update(obs)
                lag = obs["time"] / a.rate - (time.perf_counter() - t0)
                if lag > 0:
                    time.sleep(lag)
                if all(obs["collisions"]):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
