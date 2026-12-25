"""Turn saved logs into a video: the car from behind, with driver name, speed and lap time.

    python -m racing.film OUT.mp4 LOG.npz [LOG2.npz ...] [--car 0 1] [--start 0] [--seconds 20] [--title "text" ...]

Logs come from `racing.compare --save` or the recorder of the viewer. Several logs are shown next to each other.
--car     which car of each log the camera follows (in a race the others are visible too)
--renderer egl works everywhere, optix is faster on NVIDIA
"""
import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import warp as wp
from PIL import Image, ImageDraw, ImageFont

from racing import core  # noqa: F401  (puts srx8/ on the path)
import model
import sensors

FPS = 60
FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")      # comes with matplotlib on every system


def between(a, times):
    """Values of the log rows a (T, ...) at fractional rows `times`."""
    i = np.clip(times.astype(int), 0, len(a) - 2)
    f = (times - i).reshape(-1, *[1] * (a.ndim - 1))
    return (1 - f) * a[i] + f * a[i + 1]


def poses(qpos, vis, done, times):
    """Smooth poses at 60 frames per second. No interpolation where a car was put back on the road."""
    q = qpos.copy()
    for t in range(1, len(q)):                                          # quaternions: same sign as the row before
        q[t, :, 3:] *= np.where((q[t, :, 3:] * q[t - 1, :, 3:]).sum(-1, keepdims=True) < 0, -1, 1)
    out, i = between(q, times), np.clip(times.astype(int), 0, len(q) - 2)
    jump = done[i + 1] > 0
    out[jump] = q[i][jump]
    out[..., 3:] /= np.linalg.norm(out[..., 3:], axis=-1, keepdims=True)
    return out.astype(np.float32), np.where(jump[..., None], vis[i], between(vis, times)).astype(np.float32)


def film(path, car, start, seconds, size, renderer, title=None):
    """Yields pictures (H, W, 3)."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    dt, K = meta["dt"], meta["K"]
    group = slice(car // K * K, car // K * K + K)
    qpos, vis, done, speed = z["qpos"][:, group], z["vis"][:, group], z["done"][:, group], z["state"][:, car, 0]
    times = np.arange(start / dt, min((start + seconds) / dt, len(qpos) - 1), 1 / (FPS * dt))
    q, v = poses(qpos, vis, done, times)
    sensors.m_folder[0] = meta["assets"]
    m = model.build(meta["assets"], meta["scene"], track=meta["track"], rivals=K - 1)
    batch = 16
    # egl draws stripes in the shadow on thin walls
    camera = sensors.RENDERERS[renderer](m, dict(width=size[0], height=size[1]), batch * K, spp=3, shadows=renderer != "egl" or meta["scene"] != "track_wall", view="chase", **(dict(procs=4) if renderer == "egl" else {}))
    big, small = ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 18)
    name = title or meta["names"][car % K]
    while big.getlength(name) > size[0] - 270:                                     # keep clear of the numbers on the right
        name = name.removesuffix("...")[:-1] + "..."
    laps = np.maximum.accumulate(z["progress"][:, car]) - core.ROLL
    for k in range(0, len(times), batch):
        i = np.minimum(np.arange(k, k + batch), len(times) - 1)
        a, b = q[i].reshape(-1, 7), v[i].reshape(-1, 10)
        camera.launch(*((a, b) if renderer == "egl" else (wp.array(a, dtype=float), wp.array(b, dtype=float))))
        rows = camera.rgb.numpy()[car % K::K, :, :, 2::-1]
        for j in range(min(batch, len(times) - k)):
            t = times[k + j]
            im = Image.fromarray(np.ascontiguousarray(rows[j]))
            d = ImageDraw.Draw(im, "RGBA")
            d.rectangle((0, 0, size[0], 44), fill=(15, 20, 30, 190))
            d.text((14, 7), name, font=big, fill="white")
            lap = int(max(laps[int(t)], 0) // meta["length"]) + 1
            d.text((size[0] - 14, 12), f"{between(speed, times[k + j:k + j + 1])[0]:.1f} m/s   lap {lap}   {t * dt:.1f} s", font=small, fill="white", anchor="ra")
            yield np.asarray(im)
    camera.close()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("logs", nargs="+")
    a.add_argument("--car", type=int, nargs="+", default=[0])
    a.add_argument("--start", type=float, nargs="+", default=[0.0])
    a.add_argument("--seconds", type=float, default=20.0)
    a.add_argument("--title", nargs="+")
    a.add_argument("--size", type=int, nargs=2, help="of one picture, default 1280 720, or 640 540 with several logs")
    a.add_argument("--renderer", default="egl")
    a = a.parse_args()
    n = len(a.logs)
    size = tuple(a.size or ((1280, 720) if n == 1 else (640, 540)))
    pick = lambda values, i: values[i] if len(values) > 1 else values[0]
    films = [film(p, pick(a.car, i), pick(a.start, i), a.seconds, size, a.renderer, a.title[i] if a.title else None) for i, p in enumerate(a.logs)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0] * n}x{size[1]}", "-r", str(FPS), "-i", "-",
                             "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
    count = 0
    for pictures in zip(*films):
        pipe.stdin.write(np.concatenate(pictures, 1).tobytes())
        count += 1
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{a.out}: {count / FPS:.1f} s")


if __name__ == "__main__":
    main()
