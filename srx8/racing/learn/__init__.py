"""Learning tools on top of the PPO examples (examples/common.py and train_*.py, imported, never copied).

    randomize.py     domain randomization around any Env
    multi_track.py   many tracks side by side in one world
    train_robust.py  PPO with both of the above
    unseen.py        drive policies on tracks they never saw, at several grips
    imitate.py       behaviour cloning and DAgger from a teacher driver or a recorded drive
    export.py        policy -> ONNX, check and CPU latency
    test_learn.py    checks all of it in about a minute

Run from srx8/:  python -m racing.learn.<name> ...
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # srx8
for p in (str(ROOT), str(ROOT / "examples")):
    if p not in sys.path:
        sys.path.append(p)

import common  # noqa: E402,F401  examples/common.py: Config, Policy, proprio, train, evaluate, load


def sensor_parts(sensor):
    """(observe, encoder) of examples/train_<sensor>.py."""
    module = importlib.import_module(f"train_{sensor}")
    return module.observe, module.encoder


def default_scene(sensor):
    return "track_wall" if sensor == "lidar2d" else "track"      # the 2D LiDAR needs walls to see the road
