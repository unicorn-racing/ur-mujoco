"""Check every part of racing.learn with tiny runs, about a minute on a GPU. Nothing here is meant to drive well.

    python -m racing.learn.test_learn ASSETS
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from racing.learn import common, sensor_parts
from env import Env
from racing import core
from racing.learn import export, imitate, unseen
from racing.learn.multi_track import make_world
from racing.learn.randomize import Randomized, Ranges, noise_dict
from racing.learn.train_robust import train_robust


def check_randomize(assets):
    env = Env(assets, 16, physics="cpu", sensors=("lidar2d",), scene="track_wall", noise=noise_dict(2.0), threads=8)
    sent = []
    step = env.step
    env.step = lambda a: (sent.append(a.clone()), step(a))[1]                     # what reaches the car
    r = Randomized(env, Ranges(delay=2, latency=1, vy_missing=0.0, vy_noise=0.0, yaw_noise=0.0, vx_scale=0.0), seed=1)
    obs = r.reset()
    assert r.mu.min() >= 0.65 and r.mu.max() <= 1.05 and r.mu.std() > 0.05, "grip is not random"
    assert np.allclose(np.asarray(env.sim.mu), r.mu.cpu().numpy()), "grip did not reach the physics"
    r.delay[:] = torch.arange(16, device=r.device) % 3
    r.age[:] = torch.arange(16, device=r.device) % 2
    commands, pictures = [], [obs["lidar2d"].clone()]
    for k in range(4):
        c = torch.tensor([0.01 * (k + 1), 1.0 + 0.1 * k], device=r.device).repeat(16, 1)
        commands.append(c)
        obs, reward, done = r.step(c)
        assert not (done > 0).any()
        assert torch.allclose(obs["state"][:, 5:7], c), "the policy must see its own command"
        pictures.append(env.obs["lidar2d"].clone())
    want_speed = torch.stack([commands[3 - d][i, 1] for i, d in enumerate(r.delay.tolist())]) * r.speed_scale
    assert torch.allclose(sent[-1][:, 1], want_speed), "command delay is wrong"
    assert torch.equal(obs["lidar2d"][1], pictures[-2][1]) and torch.equal(obs["lidar2d"][0], pictures[-1][0]), "sensor latency is wrong"
    assert torch.allclose(obs["state"][:, 0], env.out["state"].to(r.device)[:, 0])
    env.close()


def check_multi_track(assets, folder):
    world = make_world(folder, (100, 101), drawn=False)
    env = Env(assets, 32, physics="cpu", sensors=("depth",), track=world, threads=8)
    env.reset()
    for _ in range(3):
        env.step(env.expert())
    loop = np.array(env.line.lo)[env.out["idx"].cpu().numpy()]
    assert len(set(loop)) == 2, "all cars are on the same track"
    env.close()


def main():
    assets = sys.argv[1]
    start = time.perf_counter()

    def done(name):
        print(f"ok  {name:12s} {time.perf_counter() - start:5.0f} s", flush=True)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        check_randomize(assets)
        done("randomize")
        check_multi_track(assets, folder / "tracks")
        done("multi_track")

        cfg = common.Config(sensor="depth", cars=64, minutes=0.05, minibatches=2, horizon=8)
        _, log = train_robust(assets, cfg, folder, tracks=2, work=folder / "tracks")
        pt = folder / "depth_track_s0.pt"
        assert pt.exists() and log[-1]["steps"] >= 512
        done("train_robust")

        rows = unseen.compare(assets, [("tiny", pt)], folder / "unseen", grips=(0.7, 1.0), cars=2, seconds=3, seeds=(900,))
        assert len(rows) == 2 and 0 <= rows[0]["unseen_laps"] <= 1 and "| depth | tiny" in unseen.table(rows)
        done("unseen")

        small = common.Config(sensor="depth")
        for method in (imitate.behaviour_cloning, imitate.dagger):
            extra = dict(rounds=2) if method is imitate.dagger else {}
            policy, data = method(assets, small, "pure_pursuit", 256, cars=8, steps=30, **extra)
            assert len(data[0]) == 256 and np.isfinite(policy.train_loss)
        observe, encoder = sensor_parts("depth")
        c = imitate.Collector(assets, small, observe, cars=4, record=True)
        recorded = c.collect(120)
        c.close()
        np.savez(folder / "drive.npz", **c.log)
        again = imitate.from_log([folder / "drive.npz"], small, observe, c.env.max_delta)
        assert len(again[0]) == len(recorded[0])
        for a, b in zip(recorded, again):                    # the log gives back what the student saw and should do
            assert torch.allclose(a.float(), b.float(), atol=1e-4), "log and live data differ"
        done("imitate")

        onnx_file, report = export.export(assets, pt, folder / "p.onnx")
        assert report["max_difference_steer_rad"] < 1e-4 and report["max_difference_speed_mps"] < 1e-3, report
        done("export")

        a, b = (core.run(core.load(f"policy?file={f},truth=1"), assets, cars=4, seconds=2, renderer="warp", noise=False)
                for f in (pt, onnx_file))
        assert np.abs(a.log["cmd"][:5] - b.log["cmd"][:5]).max() < 1e-3, ".pt and .onnx drive differently"
        d = core.load(f"policy?file={onnx_file}")
        assert not d.truth and d.sensors == ("depth", "wheels", "imu")
        r = core.run(d, assets, cars=4, seconds=2, renderer="warp", log=False)
        assert r.summary()[0]["truth"] is False
        done("driver")
    print("all passed" + (f" (GPU {wp.get_device().name})" if wp.get_device().is_cuda else ""))


if __name__ == "__main__":
    main()
