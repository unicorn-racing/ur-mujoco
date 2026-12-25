"""Drive trained policies on tracks they never saw, at several tyre grips, and print one table per sensor.

    python -m racing.learn.unseen ASSETS --policy one-track=a_s0.pt --policy one-track=a_s1.pt --policy robust=b.pt

Policies with the same label are averaged (training seeds). Tracks: 10 random ones (seeds 900..909, four of them with a bridge; training uses 100..199)
and the default track of ASSETS. The random tracks come from the same distribution as the training tracks. Policies of examples/ were trained on the default track, so it is not unseen for them.

A car "completes a lap" when it drives one full lap before it first leaves the road (as in common.evaluate). Cars start
standing, evenly spaced. Lap time is the time to the first full lap, mean over the cars that completed one, so it includes
the start and says nothing about the cars that failed. Inputs as in training: sensor picture with the standard noise, and the
true vx, vy, yaw rate. --errors adds the command delay, steering / speed errors, sensor latency and state noise of
randomize.py (grip stays as listed).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from racing.learn import common, sensor_parts
from env import Env, fast_physics
from racing.learn.multi_track import make_tracks
from racing.learn.randomize import Randomized, Ranges

UNSEEN_SEEDS = range(900, 910)
GRIPS = (0.7, 0.85, 1.0)


@torch.no_grad()
def drive_track(assets, track, cfg, policies, observe, grips, cars, seconds, errors=False, renderer=None):
    """All policies and grips side by side in one Env. Returns arrays (policies, grips, cars): lap time [s] or nan."""
    shape = (len(policies), len(grips), cars)
    n = int(np.prod(shape))
    env = Env(assets, n, physics=fast_physics(), sensors=(cfg.sensor,), renderer=renderer or cfg.renderer, scene=cfg.scene,
              noise=True, seed=cfg.seed, max_steps=10 ** 6, random_start=False, track=track)
    env.vmax = cfg.top_speed
    mu = torch.tensor(grips, dtype=torch.float32).repeat_interleave(cars).repeat(len(policies)).to(env.torch_dev)
    env.set_friction(mu)
    drive = Randomized(env, Ranges(friction=None)) if errors else env
    line = env.line
    obs = drive.reset(np.tile(np.arange(cars) * line.n // cars, len(policies) * len(grips)))
    last = env.out["idx"].clone()
    points = torch.zeros(n, device=env.torch_dev)
    alive = torch.ones(n, dtype=torch.bool, device=env.torch_dev)
    lap = torch.full((n,), float("nan"), device=env.torch_dev)
    block = n // len(policies)
    for k in range(int(seconds * 20)):
        picture, numbers = observe(obs), common.proprio(obs, env)
        action = torch.cat([p(picture[i * block:(i + 1) * block], numbers[i * block:(i + 1) * block])[0]
                            for i, p in enumerate(policies)])
        obs, _, done = drive.step(drive.scale(action))
        alive &= done == 0
        move = (env.out["idx"] - last + line.n // 2) % line.n - line.n // 2
        last = env.out["idx"].clone()
        points += move * alive
        lap = torch.where((points >= line.n) & lap.isnan(), torch.full_like(lap, (k + 1) * 0.05), lap)
        if not (alive & lap.isnan()).any():          # every car has finished or left the road
            break
    env.close()
    return lap.cpu().numpy().reshape(shape)


def compare(assets, policies, work, grips=GRIPS, cars=32, seconds=90.0, seeds=UNSEEN_SEEDS, errors=False, renderer=None):
    """policies: list of (label, path to .pt). Returns rows of dicts, one per (sensor, label, grip)."""
    tracks = make_tracks(work, seeds)
    groups = {}
    for label, path in policies:
        c = torch.load(path, map_location="cpu", weights_only=True)["config"]
        groups.setdefault((c["sensor"], c["scene"], c["top_speed"]), []).append((label, path))
    rows = []
    for (sensor, scene, top), members in groups.items():
        observe, encoder = sensor_parts(sensor)
        loaded = [common.load(path, encoder) for _, path in members]
        cfg = loaded[0][1]
        laps = []                                                   # one (policies, grips, cars) per track
        for track in [*tracks, None]:                               # None = default track, kept last
            laps.append(drive_track(assets, track, cfg, [p for p, _ in loaded], observe, grips, cars, seconds, errors, renderer))
            print(f"  {sensor}: track {track.name if track else 'default'} done", flush=True)
        laps = np.stack(laps)                                       # (tracks, policies, grips, cars)
        for label in dict.fromkeys(label for label, _ in members):
            mine = [i for i, (name, _) in enumerate(members) if name == label]
            for g, grip in enumerate(grips):
                unseen, default = laps[:-1, mine, g], laps[-1:, mine, g]
                row = dict(sensor=sensor, scene=scene, policy=label, grip=grip, policies=len(mine), errors=errors)
                for name, t in (("unseen", unseen), ("default", default)):
                    ok = ~np.isnan(t)
                    row[f"{name}_laps"] = float(ok.mean())
                    row[f"{name}_lap_s"] = float(t[ok].mean()) if ok.any() else None
                if len(tracks) > 1:
                    share = (~np.isnan(unseen)).mean((1, 2))
                    row["worst_track_laps"] = float(share.min())
                    row["per_track_laps"] = [round(float(x), 3) for x in share]
                rows.append(row)
    return rows


def table(rows):
    time = lambda v: "-" if v is None else f"{v:.1f}"
    out = ["| sensor | policy | grip | unseen: cars with a clean lap | worst track | lap time [s] | default track: clean lap | lap time [s] |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['sensor']} | {r['policy']} (x{r['policies']}) | {r['grip']:.2f} | {100 * r['unseen_laps']:.0f} % | "
                   f"{100 * r.get('worst_track_laps', r['unseen_laps']):.0f} % | {time(r['unseen_lap_s'])} | "
                   f"{100 * r['default_laps']:.0f} % | {time(r['default_lap_s'])} |")
    return "\n".join(out)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--policy", action="append", required=True, metavar="LABEL=FILE.pt")
    a.add_argument("--work", type=Path, default=Path("runs/unseen"), help="folder for the tracks and the result")
    a.add_argument("--cars", type=int, default=32, help="per track, grip and policy")
    a.add_argument("--seconds", type=float, default=90.0)
    a.add_argument("--tracks", type=int, default=10)
    a.add_argument("--grips", type=float, nargs="+", default=list(GRIPS))
    a.add_argument("--errors", action="store_true")
    a.add_argument("--renderer", help="default: the one the first policy was trained with")
    a = a.parse_args()
    policies = [tuple(p.split("=", 1)) for p in a.policy]
    rows = compare(a.assets, policies, a.work, tuple(a.grips), a.cars, a.seconds, UNSEEN_SEEDS[:a.tracks], a.errors, a.renderer)
    name = "unseen_errors" if a.errors else "unseen"
    (a.work / f"{name}.json").write_text(json.dumps(rows, indent=1))
    text = table(rows)
    (a.work / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
