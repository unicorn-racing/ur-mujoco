# Installation

## CPU or NVIDIA (Linux, Python 3.12)

```bash
python3 -m venv ~/venvs/srx8 && source ~/venvs/srx8/bin/activate
pip install -r requirements.txt
```

You need a C++ compiler (`g++`). The CPU physics is compiled by itself at the first start.

**Faster cameras on NVIDIA:** add OptiX. It works with driver 595.112.07 and did not open with driver 580.

```bash
pip install warp-optix==0.4.0
```

**No GPU:** cameras are drawn with software OpenGL (Mesa). On a computer that also has the NVIDIA driver, you may have to pick the Mesa device
with `MUJOCO_EGL_DEVICE_ID` (`1` on our test computer).

**Also needed for some tools:** `ffmpeg` for videos, docker for ROS 2.

## AMD (experimental)

Needs the ROCm build of Warp, installed separately. Tested with Warp 1.17.0.dev4 (ROCm) on a Radeon 8060S. Set `MJW_BVH_CONSTRUCTOR=sah` and
`MJW_NO_GRAPH_CONDITIONAL=1` before you start. This version has no antialiasing (`spp`).

## Apple Silicon (experimental)

Needs the unofficial `warp-metal` wheel from GitHub. Tested with warp-lang 1.17.0, warp-metal 1.17.0.3, mujoco 3.11.0 and mujoco-warp 3.11.0.

Experimental means: it needs an unofficial Warp version and can break when versions change. The racing tools were tested on Linux with NVIDIA
and on the CPU only.

## Check the installation and measure the speed

```bash
python test_physics.py assets                                     # CPU and GPU physics, about 1 min
python bench.py assets out.jsonl warp mesh optix rgb 64,1024      # physics, LiDAR, camera, sensors, numbers of cars
python bench.py assets out.jsonl cpu mesh optix rgb 64,1024
```

Use the combination with the largest `sps`.

## Options of `Env`

- `sensors`: `lidar2d`, `lidar3d`, `rgb`, `depth`
- `renderer`: `warp`, `optix`, `egl`. The physics stays the same.
- `noise=True`: sensor noise, at almost no cost
- `spp=2`: antialiasing. `shadows=True`: shadows. Both are cheap with `optix`.

RGB 64×64, 1024 cars, RTX 4080 SUPER, steps per second with physics:

| Quality | `warp` | `optix` |
|---|---|---|
| default | 45,614 | 161,919 |
| `spp=3` | 4,875 | 66,464 |
| `spp=3`, `shadows=True` | 3,405 | 51,759 |

`samples_per_pixel` of MuJoCo Warp 4.1 draws the road texture wrongly with OptiX. This code avoids it: it draws a larger picture and averages.

## GPU memory (learning from RGB with a small network)

| Resolution | 256 cars | 1024 | 4096 |
|---|---|---|---|
| 64×64 | 0.9 GB | 1.8 GB | 5.7 GB |
| 128×72 | | 3.4 GB | |
| 320×192 | 5.3 GB | more than 16 GB | |

Larger networks and longer rollouts need more.
