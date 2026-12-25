"""PPO self-play: learn to race against older versions of the own policy. NVIDIA GPU.

    python -m racing.train_selfplay ASSETS --out runs --minutes 10                 compact state (true pose and rival)
    python -m racing.train_selfplay ASSETS --out runs --minutes 10 --input lidar   2D LiDAR, wheel speeds, IMU
    python -m racing.train_selfplay ASSETS --load runs/selfplay_state.pt           only the test races

Every race has one learning car; the others are opponents. The races are split into equal groups, each with another opponent:
the policy of now, two older versions drawn from a pool (a copy is added every 20 s), and one bot (racing/drivers/bot.py).

Reward per step: own progress [m] + half of the progress gained on the nearest rival [m] - contacts - leaving the road.
The race ends for all when one car leaves the road. For a car that did nothing wrong (done 3) this counts like the time limit:
the value of the state is added, as if the race had gone on. Pushing the other car off counts like leaving the road.
The price of a contact rises from 1 to --contact during the first 60% of the time: first learn to pass, then to pass cleanly.
With the price 1 all the time the policy pushes its way past; with 5 from the start it never dares to pass.
Afterwards: test races of the last policy against older ones and against bots.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from racing import core
from racing.drivers import bot, selfplay
from racing.rivals.road import Road
from env import Env, fast_physics

BOTS = [dict(speed=1.8), dict(speed=2.5, style="race_line"), dict(speed=2.5, style="weave"), dict(speed=3.0, style="block"), dict(speed=3.5, style="slow_corner")]


def watch(env, obs, slot, sensors):
    """Observation of car number `slot` of every race, in the form that drivers get."""
    pick = slice(slot, None, env.K)
    truth = {k: v[pick] for k, v in core.truth(env).items()}
    command = env.out["state"][pick, 5:7]                                             # zero after a new start
    return dict(truth, **{k: obs[k][pick] for k in sensors}, cmd=command)


def train(assets, out, kind="state", minutes=10.0, cars=4096, race=2, track=None, top_speed=5.0, contact=5.0, seed=0, checkpoints=(1, 2, 4, 7),
          horizon=24, epochs=3, minibatches=4, lr=5e-4, gamma=0.99, lam=0.95, clip=0.2, entropy=0.002):
    torch.manual_seed(seed)
    random.seed(seed)
    sensors = selfplay.SENSORS[kind]
    env = Env(assets, cars, physics=fast_physics(), sensors=sensors, scene=selfplay.SCENE[kind], noise=True, seed=seed, max_steps=400, race=race, track=track)
    dev, n = env.torch_dev, cars // race
    road = Road(env.line, dev)
    look = lambda obs, slot: watch(env, obs, slot, sensors)
    see = lambda o: selfplay.inputs(kind, o, road, env.max_delta)

    obs = env.reset()
    x, p = see(look(obs, 0))
    policy = selfplay.network(kind, x.shape[1:]).to(dev)
    optim = torch.optim.Adam(policy.parameters(), lr)
    pool = [copy.deepcopy(policy)]
    bots = [bot.Driver(**b) for b in BOTS]
    group = n // 4                                                                    # races per opponent
    for b in bots:
        b.start(core.Sim(env, group * (race - 1)))
    ours = torch.arange(0, cars, race, device=dev)

    X = torch.zeros(horizon, *x.shape, dtype=x.dtype, device=dev)
    P, A = torch.zeros(horizon, n, 5, device=dev), torch.zeros(horizon, n, 2, device=dev)
    logp, value, reward, done = (torch.zeros(horizon, n, device=dev) for _ in range(4))
    log, todo, steps, start, last_copy, updates = [], sorted(m for m in checkpoints if m < minutes), 0, time.perf_counter(), 0.0, 0

    def save(tag=""):
        path = Path(out) / f"selfplay_{kind}{tag}.pt"
        torch.save(dict(policy=policy.state_dict(), shape=tuple(x.shape[1:]), input=kind, top_speed=top_speed), path)
        return path

    @torch.no_grad()
    def opponents(obs, rivals):
        """Commands (n, race - 1, 2) of all other cars."""
        out = torch.zeros(n, race - 1, 2, device=dev)
        for slot in range(1, race):
            o = look(obs, slot)
            rx, rp = see(o)
            for g, rival in enumerate(rivals):
                part = slice(g * group, (g + 1) * group)
                if isinstance(rival, bot.Driver):
                    if slot == 1:                                                     # one bot object drives the cars of all slots
                        every = [{k: v[part] for k, v in look(obs, j).items()} for j in range(1, race)]
                        a = rival.act({k: torch.cat([e[k] for e in every]) for k in every[0]})
                        out[part] = a.view(race - 1, group, 2).transpose(0, 1)
                else:
                    out[part, slot - 1] = selfplay.scale(rival(rx[part], rp[part])[0], env.max_delta, top_speed)
        return out

    while (elapsed := (time.perf_counter() - start) / 60) < minutes:
        optim.param_groups[0]["lr"] = lr * (1 - 0.8 * elapsed / minutes)
        if updates % 10 == 0:                                                          # new opponents, about every 5 s
            rivals = [policy, random.choice(pool), random.choice(pool), random.choice(bots)]
        updates += 1
        price = 1 + (contact - 1) * min(1.0, elapsed / (0.6 * minutes))

        # 1. race
        gain = falls = touches = 0.0
        for t in range(horizon):
            with torch.no_grad():
                mean, v = policy(x, p)
                a = mean + policy.log_std.exp() * torch.randn_like(mean)
                X[t], P[t], A[t], value[t], logp[t] = x, p, a, v, policy.log_prob(mean, a)
            command = torch.zeros(n, race, 2, device=dev)
            command[:, 0] = selfplay.scale(a, env.max_delta, top_speed)
            command[:, 1:] = opponents(obs, rivals)
            obs, r, d = env.step(command.view(cars, 2))
            r, d = r.clone(), d.clone()
            hit = core.wp.to_torch(env.hit)[ours]                                      # push in N s; 5 N s change the speed by 1 m/s
            driven = r.clamp(min=-0.3).view(n, race)
            ahead = driven[:, 0] - driven[:, 1:].mean(1)
            ahead = torch.where(d[ours] == 0, ahead, 0.0)
            touch = 0.1 * (hit > 0.05) + 0.05 * hit.clamp(max=10)
            pushed = (d[ours] == 3) & (hit > 0.05)                                     # we pushed the other car off the road
            own = torch.where((d[ours] == 1) | pushed, -2.0, r[ours])
            reward[t] = own + 0.5 * ahead - price * touch + gamma * v * ((d[ours] >= 2) & ~pushed)      # 2 = time limit, 3 = ended by another car
            done[t] = (d[ours] > 0).float()
            for rival in rivals:
                if isinstance(rival, bot.Driver):
                    rival.restart((d.view(n, race)[3 * group:, 1:] > 0).T.flatten())
            gain, falls, touches = gain + r[ours].clamp(min=0).mean(), falls + (d[ours] == 1).float().mean(), touches + (hit > 0.05).float().mean()
            x, p = see(look(obs, 0))

        # 2. advantages (GAE)
        with torch.no_grad():
            adv, g, nxt = torch.zeros_like(reward), 0.0, policy(x, p)[1]
            for t in reversed(range(horizon)):
                g = reward[t] + gamma * nxt * (1 - done[t]) - value[t] + gamma * lam * (1 - done[t]) * g
                adv[t], nxt = g, value[t]
            target = (adv + value).flatten()
            adv = adv.flatten()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # 3. update
        fx, fp, fa, fl = X.flatten(0, 1), P.flatten(0, 1), A.flatten(0, 1), logp.flatten()
        for _ in range(epochs):
            for i in torch.randperm(horizon * n, device=dev).chunk(minibatches):
                mean, v = policy(fx[i], fp[i])
                ratio = (policy.log_prob(mean, fa[i]) - fl[i]).exp()
                loss = -torch.min(ratio * adv[i], ratio.clamp(1 - clip, 1 + clip) * adv[i]).mean()
                loss = loss + 0.5 * (v - target[i]).pow(2).mean() - entropy * policy.log_std.sum()
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optim.step()

        # 4. keep a copy as a future opponent
        steps += horizon * cars
        seconds = time.perf_counter() - start
        if seconds - last_copy > 20:
            last_copy = seconds
            pool.append(copy.deepcopy(policy))
            pool = pool if len(pool) <= 12 else [random.choice(pool[:4])] + pool[4:]    # mostly recent ones, one old
        log.append(dict(seconds=seconds, steps=steps, speed=float(gain) / horizon / 0.05, falls_per_s=float(falls) / horizon / 0.05, contact_share=float(touches) / horizon))
        if len(log) % 50 == 0:
            q = log[-1]
            print(f"{seconds:6.0f} s  {steps / 1e6:6.1f} M steps  {steps / seconds:8,.0f} step/s  {q['speed']:.2f} m/s  {q['falls_per_s']:.4f} off/s  in contact {100 * q['contact_share']:.2f}% of the time", flush=True)
        while todo and seconds / 60 >= todo[0]:
            save(f"_{todo.pop(0):g}min")
    path = save()
    path.with_suffix(".json").write_text(json.dumps(log))
    env.close()
    return path


def duel(assets, first, second, names, track=None, races=32, seconds=30, physics=None):
    """Races of two drivers, half of them with swapped places on the grid. Result of the first driver: ahead at the end = won."""
    wins = contacts = exits = other_exits = 0
    distance = 0.0
    for order in ((0, 1), (1, 0)):
        drivers = [core.load(d) if isinstance(d, str) else d() for d in (first, second)]
        r = core.run([drivers[i] for i in order], assets, names=[names[i] for i in order], track=track, cars=races, seconds=seconds, log=False, physics=physics or fast_physics())
        me, other = order.index(0), order.index(1)
        end = r.log["progress"][-1]
        wins += int((end[me::2] > end[other::2]).sum())
        mine, theirs = r.cars[me::2], r.cars[other::2]
        contacts += sum(c["hits"] for c in mine)
        exits += sum(c["exits"] for c in mine)
        other_exits += sum(c["exits"] for c in theirs)
        distance += sum(c["distance"] for c in mine)
    count = 2 * (races // 2)
    return dict(first=names[0], second=names[1], races=count, won=wins / count, speed=distance / count / seconds, contacts_per_km=1000 * contacts / distance, exits_per_km=1000 * exits / distance, rival_exits=other_exits)


def test(assets, path, track=None, seconds=30, races=32, bots=True):
    """The last policy against older versions and against bots."""
    path = Path(path)
    me = f"selfplay?policy={path}"
    older = sorted(path.parent.glob(f"{path.stem}_*min.pt"), key=lambda f: float(f.stem.split("_")[-1][:-3]))
    against = [(f"itself after {f.stem.split('_')[-1][:-3]} min", f"selfplay?policy={f}") for f in older]
    if bots:
        against += [("bot 1.8 m/s", "bot?speed=1.8"), ("bot 3 m/s race line", "bot?speed=3,style=race_line"), ("bot 3 m/s block", "bot?speed=3,style=block"),
                    ("bot 5 m/s race line", "bot?speed=5,style=race_line"), ("overtake (planner)", "overtake")]
    rows = [duel(assets, me, driver, ("selfplay", name), track=track, races=races, seconds=seconds) for name, driver in against]
    return rows


def table(rows):
    out = ["| opponent | races | won | mean speed [m/s] | contacts per km | own exits per km | exits of the opponent |", "|---|---|---|---|---|---|---|"]
    return "\n".join(out + [f"| {r['second']} | {r['races']} | {100 * r['won']:.0f}% | {r['speed']:.2f} | {r['contacts_per_km']:.1f} | {r['exits_per_km']:.1f} | {r['rival_exits']} |" for r in rows])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--out", type=Path, default=Path("runs"))
    a.add_argument("--input", default="state", choices=("state", "lidar"))
    a.add_argument("--minutes", type=float, default=10)
    a.add_argument("--cars", type=int, default=4096)
    a.add_argument("--race", type=int, default=2, help="cars per race")
    a.add_argument("--track", help="train on another track")
    a.add_argument("--contact", type=float, default=5.0, help="price of a contact at the end, 1 = rough")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--load", type=Path, help="test this policy instead of training")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.load or train(a.assets, a.out, a.input, a.minutes, a.cars, a.race, a.track, contact=a.contact, seed=a.seed)
    print(table(test(a.assets, path, a.track)))
