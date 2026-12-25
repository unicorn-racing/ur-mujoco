"""Look at saved logs in the browser. Several logs play on top of each other in different colours.

    python -m racing.viewer.replay LOG.npz [MORE.npz ...] [--host 127.0.0.1] [--port 8890]
                                   [--assets FOLDER] [--track FOLDER]     when the folders in the log have moved

Then open the printed address. Keys: space play/pause, left/right 1 s back/forward, c camera mode.
From another computer: ssh -L 8890:127.0.0.1:8890 this-machine, then open http://127.0.0.1:8890/
"""
import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from racing.viewer import common


def lap_edges(progress, dt, length):
    """Times [s] at which the car crossed the lap line: ROLL metres after the start, then every track length."""
    p, edges = np.maximum.accumulate(progress), []
    for m in np.arange(common.ROLL, p[-1], length):
        k = int(np.argmax(p >= m))
        a = p[k - 1] if k else 0.0
        edges.append(float((k + (m - a) / max(p[k] - a, 1e-6)) * dt))
    return edges


def read_log(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    return meta, {k: d[k] for k in ("qpos", "vis", "cmd", "state", "progress", "done", "hit", "wall") if k in d}


def log_bytes(meta, log, track):
    """One log as the page wants it: per car pose, wheels, speed, steering, place on the track, laps and exits."""
    line = common.model.Line(track, "track")
    T, n = log["qpos"].shape[:2]
    _, index = cKDTree(line.p).query(log["qpos"][:, :, :3])
    arrays = dict(qpos=log["qpos"], vis=log["vis"], speed=log["state"][:, :, 0], steer=log["cmd"][:, :, 0], command=log["cmd"][:, :, 1], s=index * line.ds)
    cars = []
    for i in range(n):
        car = meta["cars"][i]
        cars.append(dict(driver=car["driver"], laps=car["laps"], clean=car["clean"],
                         edges=lap_edges(log["progress"][:, i], meta["dt"], meta["length"]),
                         exits=(np.flatnonzero(log["done"][:, i] == 1) * meta["dt"]).round(2).tolist(),
                         hits=(np.flatnonzero(np.diff(np.r_[0, (log["hit"] + log.get("wall", 0))[:, i] > 0.05].astype(int)) > 0) * meta["dt"]).round(2).tolist()))
    return common.pack(dict(dt=meta["dt"], steps=T, K=meta["K"], truth=meta["truth"], sensors=meta["sensors"], names=meta["names"], cars=cars), arrays)


def make_pages(paths, assets=None, track=None):
    """The web pages for these logs."""
    logs = [read_log(p) for p in paths]
    meta = logs[0][0]
    assets = Path(assets or meta["assets"])
    track = Path(track or meta["track"])
    for folder, what in ((assets, "--assets"), (track, "--track")):
        if not folder.is_dir():
            raise SystemExit(f"the folder {folder} named in the log is missing: give {what}")
    for path, (m, _) in zip(paths, logs):
        if Path(m["track"]).resolve() != Path(meta["track"]).resolve():
            print(f"warning: {path} was driven on another track ({m['track']}); it is drawn on {track}")
    config = dict(mode="replay", logs=[Path(p).stem for p in paths])
    pages = {"/config.json": json.dumps(config).encode(),
             "/scene.bin": lambda: common.scene_bytes(str(assets), str(track), meta["scene"]),
             "/deck.png": lambda: (track / "deck_tex.png").read_bytes()}
    for i, (m, log) in enumerate(logs):
        pages[f"/log{i}.bin"] = lru_cache(maxsize=1)(lambda m=m, log=log: log_bytes(m, log, track))
    return pages


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("logs", nargs="+")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int)
    a.add_argument("--no-browser", action="store_true", help="do not open the page (it opens by itself on Windows)")
    a.add_argument("--assets")
    a.add_argument("--track")
    a = a.parse_args()
    pages = make_pages(a.logs, a.assets, a.track)
    port = common.free_ports(a.host, 1, a.port)[0]
    common.serve_http(a.host, port, pages)
    print(f"open {common.url(a.host, port)}   (Ctrl+C to stop)", flush=True)
    common.show(a.host, port, a.no_browser)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
