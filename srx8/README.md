# SRX8: a 1:10-size race car on hilly tracks, on CPU and GPU

A second simulator in this repository, next to the `ur_mujoco` package: a suspended 4WD car on 3D tracks with hills, banks and
bridges. It has 2D and 3D LiDAR, RGB, depth, IMU and wheel speeds, and runs thousands of cars at once for learning.

The same car runs on the CPU (MuJoCo C) and on the GPU (MuJoCo Warp). After 4 s of driving the two differ by less than 0.04 mm.

> **Not checked against a real car yet.** Tyres and suspension are provisional values. Do not carry lap times or settings over to a real car.

```bash
cd srx8 && pip install -r requirements.txt               # Python 3.12, C++ compiler. More: INSTALL.md
python -m racing.compare assets onboard follow_gap       # table of driving algorithms
python -m racing.viewer.drive assets                     # drive it yourself in the browser
```

- **[racing/](racing/README.md)**: driving algorithms, tracks, localization, overtaking, learning, viewer, ROS 2
- [examples/](examples/README.md): reinforcement learning, one file per sensor
- [INSTALL.md](INSTALL.md): installation, options, GPU memory

`assets/` holds the car and the default track (128 m, hills, banks and a bridge).

## Which combination to use

| Computer | Cars at once | `physics` | `renderer` | Support |
|---|---|---|---|---|
| NVIDIA | up to 256 | `cpu` | `optix` | full |
| NVIDIA | from 1024 | `warp` | `optix` | full |
| AMD Strix Halo | any | `cpu` | `egl` | experimental |
| Apple M4 | any | `warp` | `warp` | experimental |
| no GPU | about 64 | `cpu` | `egl` | full, cameras only for demos |

- Leave `lidar` at `auto`: it picks the right one for the computer.
- `renderer` matters only with cameras. `optix` is NVIDIA only. Without it use `warp`: same picture, slower.
- Where CPU and GPU break even (between 256 and 1024 cars) depends on your hardware. Measure it with `bench.py` ([INSTALL.md](INSTALL.md)).

```python
from env import Env
env = Env("assets", 1024, physics="warp", renderer="optix", sensors=("lidar2d", "rgb"), noise=True)
obs = env.reset()
obs, reward, done = env.step(action)         # (N, 2): steering [rad], speed [m/s], at 20 Hz
```

The 2D LiDAR needs a track with walls (`scene="track_wall"`). Without walls it cannot see where the road ends.

## Speed

Steps per second of the recommended combinations, sensors included, learning excluded. One step is one car driving 50 ms. Cameras are 64×64.

**NVIDIA RTX 4080 SUPER and a 16-core CPU** (CPU physics up to 256 cars, all on the GPU from 1024)

| Sensor | 64 cars | 256 | 1024 | 4096 |
|---|---|---|---|---|
| 2D LiDAR | 44,365 | 82,118 | 170,275 | 405,881 |
| 3D LiDAR | 36,679 | 55,178 | 78,817 | 108,923 |
| RGB | 37,728 | 64,649 | 161,919 | 339,492 |
| depth | 37,745 | 80,455 | 167,549 | 364,152 |
| all four | 27,119 | 45,972 | 66,729 | 89,345 |

**Other computers**

| Sensor | AMD Halo, 256 cars | Apple M4, 256 cars | CPU only (16 cores), 64 cars |
|---|---|---|---|
| 2D LiDAR | 40,810 | 14,950 | 20,032 |
| 3D LiDAR | 9,432 | 8,953 | 2,220 |
| RGB | 8,812 | 4,491 | 430 |
| depth | 8,559 | 4,933 | 430 |

LiDAR and camera together were not measured on AMD.
