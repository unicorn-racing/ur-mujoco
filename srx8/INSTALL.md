# Installation

## CPU or NVIDIA (Linux, Python 3.12)

```bash
python3 -m venv ~/venvs/srx8 && source ~/venvs/srx8/bin/activate
pip install -r requirements.txt
```

You need a C++ compiler (`g++`). The CPU physics is compiled by itself at the first start.

**Faster cameras on NVIDIA:** add OptiX. It works with driver 595.112.07 and did not open with driver 580.

**Older NVIDIA driver (below 580):** the packages in `requirements.txt` need CUDA 13 and fall back to the CPU. Update the driver, or use the CUDA 12
builds. Tested with driver 550 on an RTX 4070: `torch==2.14.1` from `https://download.pytorch.org/whl/cu126` and the `warp_lang-1.20.0+cu12` wheel from
the [Warp release](https://github.com/NVIDIA/warp/releases/tag/v1.20.0).

```bash
pip install warp-optix==0.4.0
```

**No GPU:** cameras are drawn with software OpenGL (Mesa). On a computer that also has the NVIDIA driver, you may have to pick the Mesa device
with `MUJOCO_EGL_DEVICE_ID` (`1` on our test computer).

**Also needed for some tools:** `ffmpeg` for videos, docker for ROS 2.

## Windows (native, no WSL)

Tested on Windows 11 with Python 3.12 and Visual Studio Build Tools 2022, on two computers: an AMD Radeon 860M (physics, LiDAR and learning on the CPU,
cameras on the GPU through OpenGL) and an NVIDIA RTX 5080 (Warp physics and the `optix` camera on the GPU).

**The easy way:** double-click `install_windows.bat` in the main folder of the repository, or in PowerShell:

```powershell
git clone https://github.com/unicorn-racing/ur-mujoco.git; cd ur-mujoco
powershell -ExecutionPolicy Bypass -File install_windows.ps1          # -Ros: also ROS 2, -Cpu: without the NVIDIA card, -Yes: no questions
```

It installs both simulators into `.venv`. Missing programs (Python 3.12, the C++ compiler) are installed with winget after asking. With an NVIDIA card
it checks the driver and installs PyTorch with CUDA and OptiX, without one the CPU version. At the end it runs a short test. Run it again after a
driver update, after an interruption or to add ROS 2. An AMD or Intel graphics chip draws the camera pictures; physics and learning then run on the processor.

**By hand:**

```powershell
cd srx8
winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
py -3.12 -m venv $HOME\venvs\srx8; & $HOME\venvs\srx8\Scripts\Activate.ps1
pip install -r requirements.txt
python -m racing.viewer.drive assets
```

- The compiler is found by itself, no special command prompt needed. The CPU physics is compiled at the first start (`build\car_cpu_*.dll`).
- `renderer="egl"` means "MuJoCo's OpenGL": on Windows it uses the normal graphics driver (GLFW). Do not set `MUJOCO_GL`. OpenGL needs a graphics
  driver; over SSH it worked on the RTX 5080 with a user logged in at the computer.
- **NVIDIA:** `requirements.txt` installs torch without CUDA on Windows, and then everything runs on the processor. Install torch with CUDA after it:
  `pip install torch==2.15.0 --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu134`
  For the `optix` camera also `pip install warp-optix==0.4.0`.
- Videos: `winget install Gyan.FFmpeg`.

### ROS 2 on Windows

As on Linux: the simulator runs natively, ROS 2 Jazzy in a docker container. `racing.ros.windows` replaces the `.sh` files.

```powershell
winget install Docker.DockerDesktop                        # then start it and wait for "Engine running" (its engine uses WSL 2 internally)
python -m racing.ros.windows build                         # once: the ROS 2 image, about 1.3 GB
python -m racing.ros.windows demo assets                   # one lap through ROS 2
python -m racing.ros.windows bridge assets --camera rgb    # only the simulator and its topics: drive it with your own node
```

In a second terminal, while it runs:

```powershell
python -m racing.ros.windows ros2 topic list
$env:WORK = "C:\path\to\my_nodes"                         # set this BEFORE starting `bridge`: the folder appears as /work in the container
python -m racing.ros.windows python3 /work/my_node.py
```

- The car is shown in the browser, which opens by itself (`--no-browser`: only the address is printed). The page can only look; ROS drives.
- `demo`, `bridge` and `stack` keep their terminal busy, and only one of them runs at a time. Ctrl+C ends it with its container.
- The UNICORN racestack: `python -m racing.ros.windows stack-build` once (about 10 min and several GB, kept in the docker volume `ur-racestack`),
  then `python -m racing.ros.windows stack assets FLAT`, with a flat track from `racing.tracks`.
- Use PowerShell: Git Bash rewrites arguments such as `/work/...` and `/scan`.
- ROS nodes must run in this container. It has its own network, so nodes elsewhere (WSL, another computer) do not see its topics.
- Without ROS use the `external` driver, with a Python or C++ client.

## AMD (experimental)

Needs the ROCm build of Warp, installed separately. Tested with Warp 1.17.0.dev4 (ROCm) on a Radeon 8060S. Set `MJW_BVH_CONSTRUCTOR=sah` and
`MJW_NO_GRAPH_CONDITIONAL=1` before you start. This version has no antialiasing (`spp`).

## Apple Silicon (experimental)

Needs the unofficial `warp-metal` wheel from GitHub. Tested with warp-lang 1.17.0, warp-metal 1.17.0.3, mujoco 3.11.0 and mujoco-warp 3.11.0.

Experimental means: it needs an unofficial Warp version and can break when versions change. The racing tools were tested on Linux with NVIDIA
and on the CPU only.

## Check the installation and measure the speed

```bash
python check_install.py                                           # physics, LiDAR and cameras, short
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
