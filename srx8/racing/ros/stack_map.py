"""Files the UNICORN racestack needs to drive on a track of this simulator (flat track, walls on both edges).

    python -m racing.ros.stack_map TRACK OUT --racestack ~/ur-racestack [--vmax 3]

OUT gets an ament prefix: share/stack_master (a copy of the stack's own, read only source) with maps/sim_track/
(2D map drawn from the centre line, raceline with speeds, one sector) and slam.yaml (slam_node localises; the
stack gets no true pose). The raceline and speed functions are those of stack_line.py.
"""
import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image

from racing.ros import stack_line

NAME, RES = "sim_track", 0.05                       # map name, m per pixel


def draw_map(c, folder):
    """Occupancy image: free inside the road, a wall line on both edges, unknown elsewhere."""
    x, y, yaw, half = np.array(c["x"]), np.array(c["y"]), np.array(c["yaw"]), c["width"] / 2
    origin = np.array([x.min(), y.min()]) - 1.5
    size = ((np.array([x.max(), y.max()]) + 1.5 - origin) / RES).astype(int)
    image = np.full((size[1], size[0]), 205, np.uint8)

    def paint(offsets, value):
        for d in offsets:
            p = np.stack([x - np.sin(yaw) * d, y + np.cos(yaw) * d], 1)
            i = ((p - origin) / RES).astype(int)
            image[i[:, 1], i[:, 0]] = value

    paint(np.arange(-half, half + 1e-9, RES / 3), 254)
    paint([-half - RES / 2, -half, half, half + RES / 2], 0)
    Image.fromarray(image[::-1]).save(folder / f"{NAME}.png")               # row 0 of the file is the largest y
    meta = dict(image=f"{NAME}.png", resolution=RES, origin=[float(origin[0]), float(origin[1]), 0.0], negate=0,
                occupied_thresh=0.65, free_thresh=0.196)
    (folder / f"{NAME}.yaml").write_text(yaml.safe_dump(meta))


def waypoints(c, folder, vmax):
    """global_waypoints.json: centre line and a smooth raceline with a speed for every point (every 0.1 m)."""
    step = max(1, round(0.1 / c["ds"]))
    x, y, yaw = (np.array(c[k])[::step] for k in ("x", "y", "yaw"))
    n, half, zero = len(x), c["width"] / 2, np.zeros(len(x))
    s_c, _, psi_c, kap_c = stack_line.geometry(x, y)
    d = stack_line.min_curv(x, y, yaw, max(half - 0.3, 0.05))
    px, py = x - np.sin(yaw) * d, y + np.cos(yaw) * d
    s, length, psi, kap = stack_line.geometry(px, py)
    ds = np.r_[s[1:], length] - s
    v, ax, _ = stack_line.speed(kap, zero, zero, zero, ds, SimpleNamespace(vmax=vmax, alat=2.5, ax=2.0, crest_margin=0.8), False)
    head = {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": "map"}
    line = lambda *a: {"header": head, "wpnts": stack_line.wpnts(range(n), *a)}
    out = {"map_info_str": {"data": NAME}, "est_lap_time": {"data": float(np.sum(ds / v))}, "trackbounds_markers": {"markers": []},
           "centerline_markers": stack_line.markers(x, y, np.full(n, 0.05), (0.0, 0.0, 1.0)),
           "centerline_waypoints": line(s_c, zero, x, y, zero + half, zero + half, psi_c, kap_c, zero, zero)}
    for name in ("iqp", "sp"):                                              # the stack wants two; here they are the same
        out[f"global_traj_markers_{name}"] = stack_line.markers(px, py, v / 10, (1.0, 0.0, 0.0))
        out[f"global_traj_wpnts_{name}"] = line(s, d, px, py, half - d, half + d, psi, kap, v, ax)
    (folder / "global_waypoints.json").write_text(json.dumps(out))
    sector = {"save_params": False, "global_limit": 1.0, "n_sectors": 1, "fix_sector_compounding": True,
              "Sector0": {"start": 0, "end": n - 1, "scaling": 1.0, "only_FTG": False, "no_FTG": False}}
    (folder / "speed_scaling.yaml").write_text(yaml.safe_dump({"speed_sector_tuner": {"ros__parameters": sector}}))
    overtaking = {"save_params": False, "n_sectors": 1, "yeet_factor": 1.25, "spline_len": 30, "ot_sector_begin": 0.5,
                  "Overtaking_sector0": {"start": 0, "end": n - 1, "ot_flag": False}}
    (folder / "ot_sectors.yaml").write_text(yaml.safe_dump({"ot_sector_tuner": {"ros__parameters": overtaking}}))
    return out["est_lap_time"]["data"]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("track")
    a.add_argument("out", type=Path)
    a.add_argument("--racestack", type=Path, required=True)
    a.add_argument("--vmax", type=float, default=3.0, help="speed limit of the raceline [m/s]")
    a = a.parse_args()
    c = json.loads((Path(a.track) / "centerline.json").read_text())
    source = a.racestack / "ros" / ".install" / "share" / "stack_master"
    share = a.out / "share" / "stack_master"
    shutil.rmtree(share, ignore_errors=True)                                 # our own earlier output
    for name in ("config", "launch", "scripts"):
        shutil.copytree(source / name, share / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("package.xml", "CMakeLists.txt"):
        shutil.copy2(source / name, share / name)
    marker = a.out / "share" / "ament_index" / "resource_index" / "packages"
    marker.mkdir(parents=True, exist_ok=True)
    (marker / "stack_master").write_text("")
    folder = share / "maps" / NAME
    folder.mkdir(parents=True)
    draw_map(c, folder)
    lap = waypoints(c, folder, a.vmax)
    state = yaml.safe_load((source / "config" / "state_machine_params.yaml").read_text())
    state["state_machine"]["ros__parameters"]["force_GBTRACK"] = True        # time trial: follow the raceline
    (share / "config" / "state_machine_params.yaml").write_text(yaml.safe_dump(state, sort_keys=False))
    slam = yaml.safe_load((a.racestack / "ros" / "config" / "slam_real_car_sim.yaml").read_text())
    slam["slam_node"]["ros__parameters"].update(stack_line.SLAM_OVERRIDES)
    (a.out / "slam.yaml").write_text(yaml.safe_dump(slam, sort_keys=False))
    print(f"prior for {a.track}: raceline lap estimate {lap:.1f} s at vmax {a.vmax} m/s -> {a.out}")


if __name__ == "__main__":
    main()
