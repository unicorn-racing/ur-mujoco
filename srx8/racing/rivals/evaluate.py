"""Overtaking test: our car starts behind a bot and has to get past it.

    python -m racing.rivals.evaluate ASSETS [--ego overtake "overtake?rivals=lidar"] [--tracks FOLDER ...] [--races 32] [--seconds 20] [--save race.npz]

One line per track, driver and bot:
    passed          share of the races in which our car came 0.6 m in front (one car length + 0.16 m) and was still in front 1 s later
    clean           passed without any contact until then, and while the bot was on the road (a bot that fell off is no overtaking)
    time to pass    median over the races with a pass, from the standing start
    contacts        per race, over the whole test. A contact counts for both cars, whoever caused it
    exits           of our car per race. It is put back on the road and goes on
"""
import argparse
import json
from pathlib import Path

import numpy as np

from racing import core

BOTS = {"steady 2 m/s": "bot?speed=2", "steady 3 m/s": "bot?speed=3", "race line 3 m/s": "bot?speed=3,style=race_line", "weave 2.5 m/s": "bot?speed=2.5,style=weave",
        "block 2.5 m/s": "bot?speed=2.5,style=block", "slow corner 4 m/s": "bot?speed=4,style=slow_corner", "mistakes 2.5 m/s": "bot?speed=2.5,style=mistakes"}


def score(result):
    """Numbers for one run with the drivers [bot, ego]."""
    progress, done, hit, dt = result.log["progress"], result.log["done"], result.log["hit"] > 0.05, result.meta["dt"]
    lead = progress[:, 1::2] - progress[:, 0::2]
    second = int(round(1 / dt))
    passed, clean, times = [], [], []
    for i in range(lead.shape[1]):
        front = lead[:, i] > 0.6
        stays = [k for k in np.flatnonzero(front) if front[k:k + second].all()]
        passed.append(bool(stays))
        if stays:
            k = stays[0]
            times.append(k * dt)
            clean.append(not hit[:k + 1, 2 * i].any() and not (done[:k + 1, 2 * i] == 1).any())
    contacts = [c["hits"] for c in result.cars[1::2]]
    exits = [c["exits"] for c in result.cars[1::2]]
    return dict(races=lead.shape[1], passed=float(np.mean(passed)), clean=float(np.sum(clean) / lead.shape[1]), time=float(np.median(times)) if times else None,
                contacts=float(np.mean(contacts)), exits=float(np.mean(exits)), speed=float(np.mean([c["speed"] for c in result.cars[1::2]])))


def evaluate(assets, ego="overtake", tracks=(None,), bots=None, races=32, seconds=20, gap=1.5, physics="auto", save=None):
    """gap: distance between the cars on the grid [m]. save: file for the log of the first run."""
    rows = []
    for track in tracks:
        for name, bot in (bots or BOTS).items():
            result = core.run([core.load(bot), core.load(ego)], assets, names=[name, ego], track=track, cars=2 * races, seconds=seconds, grid_gap=gap, physics=physics, log=bool(save))
            rows.append(dict(track=Path(track).name if track else "default", ego=ego, bot=name, **score(result)))
            if save:
                result.save(save)
                save = None
    return rows


def table(rows):
    out = ["| track | driver | bot | races | passed | clean | time to pass [s] | contacts per race | exits per race | mean speed [m/s] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        time = "-" if r["time"] is None else f"{r['time']:.1f}"
        out.append(f"| {r['track']} | {r['ego']} | {r['bot']} | {r['races']} | {100 * r['passed']:.0f}% | {100 * r['clean']:.0f}% | {time} | {r['contacts']:.2f} | {r['exits']:.2f} | {r['speed']:.2f} |")
    return "\n".join(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--ego", nargs="+", default=["overtake"], help="drivers to test")
    a.add_argument("--tracks", nargs="+", default=["default"], help="track folders, default = the track in ASSETS")
    a.add_argument("--races", type=int, default=32)
    a.add_argument("--seconds", type=float, default=20)
    a.add_argument("--physics", default="auto", choices=("auto", "cpu", "warp"))
    a.add_argument("--save", type=Path, help="log of the first run (.npz), and the table as .json next to it")
    a = a.parse_args()
    rows = []
    for ego in a.ego:
        rows += evaluate(a.assets, ego, [None if t == "default" else t for t in a.tracks], races=a.races, seconds=a.seconds, physics=a.physics, save=a.save)
        a.save and a.save.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    print(table(rows))
