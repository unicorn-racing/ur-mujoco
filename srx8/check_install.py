"""Does the installation work? Drives a few cars with the physics, the LiDAR and every camera that this computer can use. About a minute.

    python check_install.py [--cuda]          --cuda: it is an error when the NVIDIA card is not used
"""
import sys
import time

import torch
import warp as wp

wp.config.quiet = True
from env import Env, fast_physics  # noqa: E402


def run(name, cars, **kw):
    env = Env("assets", cars, physics=fast_physics(), **kw)
    env.reset()
    action = torch.tensor([[0.0, 1.0]], device=env.torch_dev).repeat(cars, 1)
    for k in range(60):
        if k == 20:
            wp.synchronize()
            start = time.perf_counter()
        obs, _, _ = env.step(action)
    wp.synchronize()
    seconds, speed = time.perf_counter() - start, float(obs["state"][:, 0].mean())
    env.close()
    if not speed > 0.3:
        raise RuntimeError(f"the cars do not move ({speed:.2f} m/s)")
    print(f"   ok  {name}: {cars * 40 / seconds:,.0f} steps per second with {cars} cars", flush=True)


def main():
    cuda = torch.cuda.is_available() and not wp.get_device().is_cpu
    if "--cuda" in sys.argv and not cuda:
        raise SystemExit(f"   The NVIDIA card is not used: PyTorch finds it: {torch.cuda.is_available()}, Warp finds it: {not wp.get_device().is_cpu}")
    print("   calculating on:", torch.cuda.get_device_name() if cuda else "the processor", flush=True)
    run("physics and 2D LiDAR", 1024 if cuda else 16, sensors=("lidar2d",))
    working = 0
    for renderer in ("optix", "warp", "egl") if cuda else ("egl", "warp"):
        try:
            run(f"camera ({renderer})", 64 if cuda else 8, sensors=("rgb",), renderer=renderer)
            working += 1
        except Exception as e:
            print(f"   --  camera ({renderer}) does not work here: {type(e).__name__}: {str(e)[:200]}", flush=True)
    raise SystemExit(0 if working else "   no camera works")


if __name__ == "__main__":
    main()
