"""Checks for bots, detection, prediction, following, overtaking and self-play, about a minute:

    python -m racing.test_rivals ASSETS [--policy FILE.pt] [--physics warp]
"""
import argparse
import sys
import tempfile
import time

import numpy as np
import torch

import model
from racing import core
from racing.drivers import bot, follow, overtake
from racing.rivals import detect, evaluate, predict
from racing.rivals.road import Road

bad, T0 = [], time.time()


def check(name, ok, text):
    print(f"{time.time() - T0:4.0f} s  " + ("PASS " if ok else "FAIL ") + f"{name}: {text}", flush=True)
    bad.extend([] if ok else [name])


def coordinates(assets):
    road = Road(model.Line(assets, "track"))
    s = torch.rand(500) * road.length
    lateral = torch.rand(500) * 0.6 - 0.3
    s2, lateral2 = road.locate(road.to_xy(s, lateral), near=s)
    check("track coordinates", (road.ahead(s, s2).abs().max() < 0.05) and (lateral - lateral2).abs().max() < 0.01, f"there and back within {road.ahead(s, s2).abs().max():.3f} m along, {(lateral - lateral2).abs().max():.3f} m aside")
    line = road.race_line(0.2)
    before, after = road.path_curvature(torch.zeros(road.n)).square().mean(), road.path_curvature(line).square().mean()
    check("race line", after < before and line.abs().max() <= 0.2 + 1e-5, f"mean squared curvature {before:.3f} -> {after:.3f}")


def bots(assets, physics):
    """All styles in one race, 5 m apart so that they do not meet."""
    drivers = [bot.Driver(speed=2.0, style=style) for style in bot.STYLES]
    result = core.run(drivers, assets, names=list(bot.STYLES), cars=12, seconds=8, log=False, physics=physics, grid_gap=5.0)
    progress = result.log["progress"]
    speed = ((progress[-1] - progress[0]) / 8.0).reshape(-1, len(drivers)).mean(0)
    exits = {r["driver"]: r["exits"] for r in result.summary()}
    check("bots", all(n == 0 for name, n in exits.items() if name != "mistakes") and speed.min() > 1.2,
          ", ".join(f"{name} {v:.2f} m/s" for name, v in zip(exits, speed)) + f", exits {sum(exits.values())}")


def kalman():
    """A car that drives a circle at 2 m/s, seen with 2 cm noise: the filter must find its speed."""
    random, tracker, error = np.random.default_rng(0), detect.Tracker(0.05, accel=(5, 5)), []
    for k in range(100):
        a = k * 0.05 * 2.0 / 3.0                                                      # radius 3 m
        z = 3 * np.array([np.cos(a), np.sin(a)]) + random.normal(0, 0.02, 2)
        cars = tracker.update([(*z, 1.0)])
        if k > 20:
            error.append(np.linalg.norm(cars[0].x[2:] - 2 * np.array([-np.sin(a), np.cos(a)])))
    check("Kalman filter", len(tracker.cars) == 1 and np.mean(error) < 0.35, f"velocity error {np.mean(error):.2f} m/s")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--policy", help="also race this self-play policy")
    a.add_argument("--physics", default="auto", choices=("auto", "cpu", "warp"))
    a = a.parse_args()
    start = time.time()
    coordinates(a.assets)
    kalman()
    bots(a.assets, a.physics)

    rows = predict.evaluate(a.assets, seconds=10, cars=16, physics=a.physics, styles=("slow_corner 4 m/s",))
    far = {method: along for _, method, ahead, along, _, _ in rows if ahead == 2.0}
    check("prediction", far["profile"] < min(far["constant"], 1.0), f"error after 2 s: constant speed {far['constant']:.2f} m, with the race-line speed {far['profile']:.2f} m")

    rows, alarms = detect.evaluate(a.assets, races=6, seconds=6, physics=a.physics)
    for method, least in (("with map", 0.9), ("without map", 0.7)):
        near = next(r for r in rows if r["method"] == method and r["distance"] == "1 - 2")
        wrong = alarms[method]["groups_per_minute"]
        check(f"detection {method}", near["tracked"] > least and near["position"] < 0.08 and wrong < 20, f"1 - 2 m: tracked {100 * near['tracked']:.0f}%, position error {near['position']:.3f} m, speed error {near['speed']:.2f} m/s, {wrong:.1f} false alarms per minute")

    r = core.run([bot.Driver(speed=1.8), follow.Driver()], a.assets, cars=16, seconds=12, physics=a.physics, log=False)
    gap = (r.log["progress"][120:, 0::2] - r.log["progress"][120:, 1::2])
    check("follow", r.cars[1]["hits"] == 0 and 0.5 < gap.min() and gap.max() < 2.5, f"{gap.min():.2f} .. {gap.max():.2f} m behind, {sum(c['hits'] for c in r.cars[1::2])} contacts")

    r = core.run([bot.Driver(speed=2.0, offset=0.15), overtake.Driver()], a.assets, cars=16, seconds=12, physics=a.physics, grid_gap=1.5)
    s = evaluate.score(r)
    check("overtake", s["passed"] >= 0.75, f"passed {100 * s['passed']:.0f}%, clean {100 * s['clean']:.0f}%, {s['time'] or 0:.1f} s, {s['contacts']:.2f} contacts per race")
    with tempfile.TemporaryDirectory() as folder:
        with np.load(r.save(f"{folder}/race.npz")) as z:                          # closed again: Windows cannot delete an open file
            path = z["debug_1_path"]
        check("log", path.shape[1:] == (8, 25, 2), f"planned path in the log {path.shape}")

    r = core.run([bot.Driver(speed=2.0, offset=0.15), overtake.Driver(rivals="lidar")], a.assets, cars=8, seconds=12, physics=a.physics, grid_gap=1.5, log=False)
    s = evaluate.score(r)
    check("overtake with LiDAR", s["passed"] >= 0.5, f"passed {100 * s['passed']:.0f}%, clean {100 * s['clean']:.0f}%")

    if a.policy:
        from racing import train_selfplay
        d = train_selfplay.duel(a.assets, f"selfplay?policy={a.policy}", "bot?speed=2", ("selfplay", "bot"), races=8, seconds=12, physics=a.physics)
        check("self-play", d["won"] > 0.5, f"won {100 * d['won']:.0f}% against a bot with 2 m/s, {d['speed']:.2f} m/s, {d['contacts_per_km']:.1f} contacts per km")
    print(f"{time.time() - start:.0f} s. " + ("ALL PASS" if not bad else f"FAILED: {bad}"))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
