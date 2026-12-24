"""Picture of an overtaking manoeuvre from a race log (Result.save or racing.rivals.evaluate --save).

    python -m racing.rivals.picture race.npz pass.png [--race 3] [--seconds 3.2]

Top: the road from above with both cars every 0.4 s. Bottom: how far our car is in front of the other one.
Without --race the first race with a pass and no contact is taken. The log must hold races of two cars, [bot, our car].
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from racing.rivals.road import CAR_CENTRE, CAR_LENGTH, CAR_WIDTH

EGO, BOT, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"


def outline(x, y, yaw):
    """Corners of the car body, (5, 2)."""
    a = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]]) * [CAR_LENGTH / 2, CAR_WIDTH / 2] + [CAR_CENTRE, 0]
    return a @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]) + [x, y]


def find_pass(log, race=None):
    """(race, step) of the moment our car gets 0.6 m in front."""
    lead = log["progress"][:, 1::2] - log["progress"][:, 0::2]
    kept = log["qpos"].shape[1] // 2
    for i in range(kept) if race is None else [race]:
        k = np.flatnonzero(lead[:, i] > 0.6)
        clean = len(k) and not (log["hit"][:k[0] + 10, 2 * i] > 0.05).any() and not (log["done"][:k[0] + 10, 2 * i:2 * i + 2] > 0).any()
        if len(k) and (clean or race is not None):
            return i, int(k[0])
    raise SystemExit("no race with a clean pass in this log")


def draw(path, out, race=None, seconds=3.2):
    log = np.load(path)
    meta = json.loads(str(log["meta"]))
    race, middle = find_pass(log, race)
    dt = meta["dt"]
    first = max(0, middle - int(0.7 * seconds / dt))
    steps = np.arange(first, min(first + int(seconds / dt), len(log["qpos"])))
    c = json.loads((Path(meta["track"]) / "centerline.json").read_text())
    centre, yaw = np.stack([c["x"], c["y"]], 1), np.array(c["yaw"])
    left = np.stack([-np.sin(yaw), np.cos(yaw)], 1) * c["width"] / 2

    fig, (ax, low) = plt.subplots(2, 1, figsize=(10, 8), height_ratios=(3, 1))
    q = log["qpos"][:, 2 * race:2 * race + 2]
    angle = np.arctan2(2 * (q[..., 3] * q[..., 6] + q[..., 4] * q[..., 5]), 1 - 2 * (q[..., 5] ** 2 + q[..., 6] ** 2))
    for side in (left, -left):
        ax.plot(*(centre + side).T, color=GREY, lw=1)
    for car, color, name in ((0, BOT, meta["names"][0]), (1, EGO, meta["names"][1])):
        ax.plot(*q[steps, car, :2].T, color=color, lw=2, label=name)
        for n, k in enumerate(steps[::int(round(0.4 / dt))]):
            box = outline(*q[k, car, :2], angle[k, car])
            ax.fill(*box.T, facecolor=color, alpha=0.35, edgecolor=color, lw=1.2)
            ax.text(*box[:4].mean(0), str(n), ha="center", va="center", fontsize=8, color=INK)
    box = q[steps][..., :2].reshape(-1, 2)
    ax.set(xlim=(box[:, 0].min() - 1, box[:, 0].max() + 1), ylim=(box[:, 1].min() - 1, box[:, 1].max() + 1), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax.set_title("Same number = same moment, 0.4 s apart", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False)

    lead = log["progress"][:, 2 * race + 1] - log["progress"][:, 2 * race]
    low.axhline(0, color=GREY, lw=0.8)
    low.axvspan(steps[0] * dt, steps[-1] * dt, color="#efefef", lw=0)
    low.plot(np.arange(len(lead)) * dt, lead, color=EGO, lw=2)
    low.set(xlabel="time [s]", ylabel="lead [m]", xlim=(0, len(lead) * dt))
    low.set_title(f"Lead of {meta['names'][1]} (grey: the part shown above)", fontsize=11, color=INK, loc="left")
    for a in (ax, low):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(colors=GREY)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return race


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("log", type=Path)
    a.add_argument("picture", type=Path)
    a.add_argument("--race", type=int)
    a.add_argument("--seconds", type=float, default=3.2)
    a = a.parse_args()
    print("race", draw(a.log, a.picture, a.race, a.seconds), "->", a.picture)
