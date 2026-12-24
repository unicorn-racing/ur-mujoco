"""Turn a trained policy (.pt of PPO, BC or DAgger) into one ONNX file that takes raw values and returns a command.

    python -m racing.learn.export ASSETS policy.pt [--out policy.onnx]

Inputs of the graph (N cars):
    <sensor>  the sensor value as Env gives it: depth (N,64,64) m, lidar2d (N,361) m, lidar3d (N,16,360) m, rgb (N,64,64,4) uint8 BGRA
    state     (N,5) vx [m/s], vy [m/s], yaw rate [rad/s], last steering command [rad], last speed command [m/s]
Output:
    command   (N,2) steering [rad], speed [m/s]
The preprocessing of examples/train_<sensor>.py and common.proprio, and Env.scale, are inside the graph. The largest steering
angle comes from ASSETS/params.json; it, the sensor, the scene and the top speed are stored as metadata.

After writing, the script compares onnxruntime with torch on pictures from a short drive and on random numbers, and times one
car on one CPU thread. Run the file as a driver:  python -m racing.compare ASSETS "policy?file=policy.onnx"
"""
import argparse
import json
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from racing.learn import common, sensor_parts
from env import Env


class Exported(nn.Module):
    def __init__(self, policy, sensor, max_delta, top_speed):
        super().__init__()
        self.policy, self.sensor = policy, sensor
        self.observe = sensor_parts(sensor)[0]
        self.car = SimpleNamespace(max_delta=max_delta, vmax=top_speed)

    def forward(self, picture, state):
        full = torch.cat([state[:, :3], torch.zeros_like(state[:, :2]), state[:, 3:]], 1)       # layout of obs["state"]
        image = self.observe({self.sensor: picture})
        mean = self.policy(image, common.proprio(dict(state=full), self.car))[0]
        return Env.scale(self.car, mean)


def load(assets, path):
    """(module, metadata) of a .pt policy, on the CPU."""
    c = torch.load(path, weights_only=True, map_location="cpu")
    cfg = c["config"]
    _, encoder = sensor_parts(cfg["sensor"])
    policy = common.Policy(encoder, c["shape"])
    policy.load_state_dict(c["policy"])
    meta = dict(sensor=cfg["sensor"], scene=cfg["scene"], top_speed=cfg["top_speed"],
                max_delta=json.loads((Path(assets) / "params.json").read_text())["max_delta"])
    return Exported(policy, meta["sensor"], meta["max_delta"], meta["top_speed"]).eval(), meta


def session(path):
    """onnxruntime on one CPU thread."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def samples(assets, module, meta, cars=16, steps=40):
    """Sensor pictures and states from a short drive with the policy."""
    env = Env(assets, cars, physics="cpu", sensors=(meta["sensor"],), scene=meta["scene"], noise=True, renderer="warp", threads=8)
    obs = env.reset()
    pictures, states = [], []
    command = torch.zeros(cars, 2)
    for _ in range(steps):
        picture = obs[meta["sensor"]].cpu().clone()
        state = obs["state"].cpu()
        state = torch.cat([state[:, :3], command], 1)
        pictures.append(picture)
        states.append(state)
        command = module(picture, state)
        obs, _, done = env.step(command.to(env.torch_dev))
        command[done.cpu() > 0] = 0
    env.close()
    return torch.cat(pictures), torch.cat(states)


@torch.no_grad()
def export(assets, path, out=None, check=True):
    """Write the .onnx next to the .pt (or to out). Returns (path, report dict)."""
    import onnx
    path = Path(path)
    out = Path(out or path.with_suffix(".onnx"))
    module, meta = load(assets, path)
    shape = {"depth": (64, 64), "lidar2d": (361,), "lidar3d": (16, 360), "rgb": (64, 64, 4)}[meta["sensor"]]
    example = torch.zeros(1, *shape, dtype=torch.uint8 if meta["sensor"] == "rgb" else torch.float32)
    with warnings.catch_warnings():                     # dynamo=False: the old exporter needs no extra package
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(module, (example, torch.zeros(1, 5)), str(out), input_names=[meta["sensor"], "state"],
                          output_names=["command"], opset_version=17, dynamo=False,
                          dynamic_axes={meta["sensor"]: {0: "cars"}, "state": {0: "cars"}, "command": {0: "cars"}})
    model = onnx.load(str(out))
    for key, value in meta.items():
        model.metadata_props.add(key=key, value=str(value))
    onnx.checker.check_model(model)
    onnx.save(model, str(out))
    report = dict(file=str(out), kilobytes=round(out.stat().st_size / 1024), **meta)
    if not check:
        return out, report

    pictures, states = samples(assets, module, meta)
    s = session(out)
    run = lambda p, x: s.run(None, {meta["sensor"]: p.numpy(), "state": x.numpy()})[0]
    difference = np.abs(run(pictures, states) - module(pictures, states).numpy())
    random = torch.randn(len(states), 5) * torch.tensor([3.0, 1.0, 3.0, 0.3, 3.0])
    noise = torch.randint(0, 256, pictures.shape, dtype=torch.uint8) if meta["sensor"] == "rgb" else torch.rand_like(pictures) * 12
    difference = np.maximum(difference, np.abs(run(noise, random) - module(noise, random).numpy()))
    report.update(samples=2 * len(states), max_difference_steer_rad=float(difference[:, 0].max()),
                  max_difference_speed_mps=float(difference[:, 1].max()))

    one_p, one_s = pictures[:1].numpy(), states[:1].numpy()
    times = []
    for i in range(1100):
        start = time.perf_counter()
        s.run(None, {meta["sensor"]: one_p, "state": one_s})
        times.append(time.perf_counter() - start)
    times = 1000 * np.array(times[100:])
    report.update(cpu_ms_median=round(float(np.median(times)), 3), cpu_ms_p99=round(float(np.percentile(times, 99)), 3))
    return out, report


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("policy", nargs="+", type=Path)
    a.add_argument("--out", type=Path, help="only with one policy")
    a = a.parse_args()
    for path in a.policy:
        print(json.dumps(export(a.assets, path, a.out)[1]))


if __name__ == "__main__":
    main()
