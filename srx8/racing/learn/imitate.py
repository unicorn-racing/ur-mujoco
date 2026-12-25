"""Imitation learning: a network with one sensor learns to drive like a teacher.

    python -m racing.learn.imitate ASSETS --sensor depth                          # BC against DAgger, table
    python -m racing.learn.imitate ASSETS --sensor lidar2d --teacher "pure_pursuit?speed=2.5"
    python -m racing.learn.imitate ASSETS --sensor depth --log drive.npz          # learn from a recorded (human) drive
    python -m racing.learn.imitate ASSETS --sensor depth --record drive.npz       # write such a log with the teacher

Teacher: any driver (racing.core.load), it may use the true state. Student: the network of examples/common.py on the sensor of
examples/train_<sensor>.py, plus the speed vx (true value). Output in [-1, 1]: steering / largest angle, speed between 1 and
--top_speed m/s. Loss: squared difference to the teacher.

The network also has inputs for vy, yaw rate and the last command (PPO uses them). Here they are cut off: the teacher's
steering shows in the yaw rate and in the last command, so a student that copies them fits the recorded drive very well and
then leaves the road, because on its own it only copies itself. --all_numbers keeps them, to see this happen.

    BC (behaviour cloning)  the teacher drives, the student copies.
    DAgger                  the teacher drives only in the first round. After that the student drives (and makes its own
                            mistakes), the teacher says what it would have done there, and the student is trained again.
Both get the same number of samples and the same final training; only who drove while collecting differs.

Log format (.npz): obs_<sensor> (T, N, ...) what the driver saw, cmd (T, N, 2) [rad, m/s] what it then commanded (20 Hz).
Optional: state (T, N, 3+) vx, vy, yaw rate; or obs_wheels and obs_imu (speed and yaw rate are taken from them, vy = 0);
done (T, N) > 0 where a car was put back after that row. Rows with speed command <= 0.05 m/s are dropped.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from racing.learn import common, default_scene, sensor_parts
from env import Env
from racing import core


class Collector:
    """An Env with a teacher next to it. collect() returns what the student sees and what the teacher would do."""

    def __init__(self, assets, cfg, observe, teacher="pure_pursuit", cars=32, track=None, record=False):
        self.teacher, self.observe, self.record = core.load(teacher), observe, record
        sensors = tuple(dict.fromkeys((cfg.sensor, *self.teacher.sensors)))
        scene = "track_wall" if "track_wall" in (cfg.scene, self.teacher.scene) else "track"
        assert scene == cfg.scene, f"the teacher needs walls: use --scene {scene}"
        env = self.env = Env(assets, cars, physics="cpu" if cars <= 256 else "warp", sensors=sensors, renderer=cfg.renderer,
                             scene=scene, noise=True, seed=cfg.seed, track=track, max_steps=400, threads=8)
        env.vmax = cfg.top_speed
        self.sensor, self.n, self.k = cfg.sensor, cars, 0
        self.teacher.start(core.Sim(env, cars))
        self.cmd = torch.zeros(cars, 2, device=env.torch_dev)          # last applied command
        self.obs = env.reset()
        self.teacher.restart(torch.ones(cars, dtype=torch.bool, device=env.torch_dev))

    def expert(self):
        """Teacher command [rad, m/s] for the present moment."""
        o = {s: self.obs[s] for s in self.teacher.sensors}
        if self.teacher.truth:
            o.update(core.truth(self.env))
        o.update(cmd=self.cmd, time=self.k * self.env.dt)
        return self.teacher.act(o).to(self.env.torch_dev).float()

    def normalize(self, command):
        """[rad, m/s] -> network output in [-1, 1] (the inverse of env.scale)."""
        steer = command[:, 0] / self.env.max_delta
        speed = (command[:, 1] - 1.0) / (self.env.vmax - 1.0) * 2 - 1
        return torch.stack([steer, speed], 1).clamp(-1, 1)

    @torch.no_grad()
    def collect(self, samples, student=None):
        """student None: the teacher drives. Returns picture (M, ...), numbers (M, 5), target (M, 2) on the CPU."""
        X, P, A, rows = [], [], [], []
        for _ in range(math.ceil(samples / self.n)):
            picture, numbers = self.observe(self.obs), common.proprio(self.obs, self.env)
            expert = self.expert()
            expert[:, 0] = expert[:, 0].clamp(-self.env.max_delta, self.env.max_delta)      # the car cannot steer further
            X.append(picture.cpu())
            P.append(numbers.cpu())
            A.append(self.normalize(expert).cpu())
            command = expert if student is None else self.env.scale(student(picture, numbers)[0])
            if self.record:
                row = {f"obs_{self.sensor}": self.obs[self.sensor], "cmd": command, "state": self.obs["state"][:, :3]}
                rows.append({k: v.cpu().numpy().copy() for k, v in row.items()})
            self.obs, _, done = self.env.step(command)
            self.k += 1
            self.cmd = command.clone()
            if self.record:
                rows[-1]["done"] = done.cpu().numpy().copy()
            if (done > 0).any():
                self.cmd[done > 0] = 0
                self.teacher.restart(done > 0)
        if self.record:
            self.log = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        return tuple(torch.cat(v)[:samples] for v in (X, P, A))

    def close(self):
        self.env.close()


def fit(data, encoder, seed=0, steps=2000, batch=256, lr=1e-3, device=common.DEVICE, all_numbers=False):
    """Train a new student from scratch on data = (picture, numbers, target)."""
    torch.manual_seed(seed)
    X, P, A = (v.to(device) for v in data)
    if not all_numbers:                                   # numbers = vx, vy, yaw rate, last steering, last speed
        P = P.clone()
        P[:, 1:] = 0
    policy = common.Policy(encoder, X.shape[1:]).to(device)
    optim = torch.optim.Adam(policy.parameters(), lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, lr * 0.05)
    for _ in range(steps):
        i = torch.randint(len(X), (batch,), device=device)
        loss = (policy(X[i], P[i])[0] - A[i]).pow(2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        schedule.step()
    if not all_numbers:                                   # ignore the cut inputs for good, whoever drives this policy
        with torch.no_grad():
            policy.body[0].weight[:, -4:] = 0
    policy.eval()
    policy.train_loss = float(loss.detach())
    return policy


def behaviour_cloning(assets, cfg, teacher, samples, cars=32, steps=2000, track=None, all_numbers=False):
    observe, encoder = sensor_parts(cfg.sensor)
    c = Collector(assets, cfg, observe, teacher, cars, track)
    data = c.collect(samples)
    c.close()
    return fit(data, encoder, cfg.seed, steps, all_numbers=all_numbers), data


def dagger(assets, cfg, teacher, samples, rounds=5, cars=32, steps=2000, track=None, all_numbers=False):
    observe, encoder = sensor_parts(cfg.sensor)
    c = Collector(assets, cfg, observe, teacher, cars, track)
    data, student = None, None
    for r in range(rounds):
        new = c.collect(samples // rounds, student)
        data = new if data is None else tuple(torch.cat([a, b]) for a, b in zip(data, new))
        student = fit(data, encoder, cfg.seed, steps if r == rounds - 1 else max(steps // 2, 1), all_numbers=all_numbers)
    c.close()
    return student, data


def from_log(paths, cfg, observe, max_delta, device=common.DEVICE):
    """(picture, numbers, target) from recorded drives."""
    X, P, A = [], [], []
    clipped = total = 0
    for path in paths:
        z = np.load(path)
        picture, cmd = z[f"obs_{cfg.sensor}"], torch.from_numpy(z["cmd"].astype(np.float32))
        T, N = cmd.shape[:2]
        state = torch.zeros(T, N, 7)
        if "state" in z.files:
            state[..., :3] = torch.from_numpy(z["state"][..., :3].astype(np.float32))
        elif "obs_wheels" in z.files and "obs_imu" in z.files:
            state[..., 0] = torch.from_numpy(z["obs_wheels"].astype(np.float32)).mean(-1)
            state[..., 2] = torch.from_numpy(z["obs_imu"][..., 5].astype(np.float32))
        else:
            print(f"from_log: {path} has neither state nor obs_wheels + obs_imu: speed and yaw rate are 0")
        state[1:, :, 5:7] = cmd[:-1]                                            # last command
        if "done" in z.files:
            state[1:][torch.from_numpy(z["done"][:-1] > 0)] = 0
        keep = cmd[..., 1] > 0.05
        env = argparse.Namespace(max_delta=max_delta)
        numbers = common.proprio(dict(state=state[keep]), env)
        images = [observe({cfg.sensor: torch.from_numpy(np.ascontiguousarray(picture[t][keep[t].numpy()])).to(device)}).cpu()
                  for t in range(T) if keep[t].any()]
        target = cmd[keep]
        a = torch.stack([target[:, 0] / max_delta, (target[:, 1] - 1) / (cfg.top_speed - 1) * 2 - 1], 1)
        clipped += int((a.abs() > 1.001).any(1).sum())
        total += len(a)
        X.append(torch.cat(images))
        P.append(numbers)
        A.append(a.clamp(-1, 1))
    if clipped:
        print(f"from_log: {100 * clipped / total:.1f} % of the commands are outside the student's range "
              f"(steer +-{max_delta:.3f} rad, speed 1..{cfg.top_speed} m/s) and were clipped")
    return tuple(torch.cat(v) for v in (X, P, A))


def save(path, policy, data, cfg):
    torch.save(dict(policy=policy.state_dict(), shape=tuple(data[0].shape[1:]), config=vars(cfg)), path)


def score(assets, cfg, policy, seconds=90.0, cars=64):
    observe, _ = sensor_parts(cfg.sensor)
    return common.evaluate(assets, cfg, policy, observe, cars, seconds)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--sensor", default="depth", choices=("depth", "lidar2d", "lidar3d", "rgb"))
    a.add_argument("--teacher", default="pure_pursuit")
    a.add_argument("--samples", type=int, nargs="+", default=[4000, 8000, 16000, 32000])
    a.add_argument("--seeds", type=int, default=2)
    a.add_argument("--rounds", type=int, default=5)
    a.add_argument("--cars", type=int, default=32)
    a.add_argument("--steps", type=int, default=2000, help="gradient steps of the final training")
    a.add_argument("--all_numbers", action="store_true", help="also give the student vy, yaw rate and the last command")
    a.add_argument("--top_speed", type=float, default=5.0)
    a.add_argument("--renderer", default="warp")
    a.add_argument("--scene", help="default: track_wall for lidar2d, else track")
    a.add_argument("--out", type=Path, default=Path("runs/imitate"))
    a.add_argument("--log", nargs="+", help="learn from these recorded drives instead")
    a.add_argument("--record", type=Path, help="let the teacher drive and write a log")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    observe, encoder = sensor_parts(a.sensor)

    def config(seed):
        return common.Config(sensor=a.sensor, scene=a.scene or default_scene(a.sensor), renderer=a.renderer,
                             top_speed=a.top_speed, seed=seed)

    if a.record:
        c = Collector(a.assets, config(0), observe, a.teacher, a.cars, record=True)
        c.collect(max(a.samples))
        np.savez_compressed(a.record, **c.log)
        c.close()
        print(f"wrote {a.record}: " + ", ".join(f"{k} {v.shape}" for k, v in c.log.items()))
        return
    if a.log:
        cfg = config(0)
        max_delta = json.loads((Path(a.assets) / "params.json").read_text())["max_delta"]
        data = from_log(a.log, cfg, observe, max_delta)
        policy = fit(data, encoder, 0, a.steps, all_numbers=a.all_numbers)
        path = a.out / f"log_{a.sensor}.pt"
        save(path, policy, data, cfg)
        print(f"{len(data[0])} samples, final loss {policy.train_loss:.4f}, saved {path}")
        print(json.dumps(score(a.assets, cfg, policy)))
        return

    teacher = core.run(core.load(a.teacher), a.assets, cars=16, seconds=90, log=False,
                       scene=config(0).scene, renderer=a.renderer).summary()[0]
    print(f"teacher {a.teacher}: mean lap {teacher['mean_lap']} s, off road {teacher['exits']} times (16 cars, 90 s)")
    rows = []
    for n in a.samples:
        for name in ("BC", "DAgger"):
            for seed in range(a.seeds):
                cfg = config(seed)
                if name == "BC":
                    policy, data = behaviour_cloning(a.assets, cfg, a.teacher, n, a.cars, a.steps, all_numbers=a.all_numbers)
                else:
                    policy, data = dagger(a.assets, cfg, a.teacher, n, a.rounds, a.cars, a.steps, all_numbers=a.all_numbers)
                save(a.out / f"{name.lower()}_{a.sensor}_n{n}_s{seed}.pt", policy, data, cfg)
                r = dict(method=name, sensor=a.sensor, samples=len(data[0]), seed=seed, loss=policy.train_loss,
                         **score(a.assets, cfg, policy))
                rows.append(r)
                print("RESULT", json.dumps(r), flush=True)
                (a.out / f"imitate_{a.sensor}.json").write_text(json.dumps(dict(teacher=teacher, rows=rows), indent=1))
    text = table(rows)
    (a.out / f"imitate_{a.sensor}.md").write_text(text + "\n", encoding="utf-8")
    print(text)


def table(rows):
    out = ["| sensor | method | samples | seeds | cars with a clean lap (each seed) | no exit in 90 s | lap time [s] |",
           "|---|---|---|---|---|---|---|"]
    keys = dict.fromkeys((r["sensor"], r["method"], r["samples"]) for r in rows)
    for key in sorted(keys, key=lambda k: (k[0], k[2], k[1])):
        mine = [r for r in rows if (r["sensor"], r["method"], r["samples"]) == key]
        laps = [r["lap_s"] for r in mine if r["lap_s"]]
        each = ", ".join(f"{100 * r['one_lap']:.0f} %" for r in mine)
        out.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(mine)} | {each} | "
                   f"{100 * np.mean([r['no_exit'] for r in mine]):.0f} % | {f'{np.mean(laps):.1f}' if laps else '-'} |")
    return "\n".join(out)


if __name__ == "__main__":
    main()
