<!-- ur-header:start -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-light.png" alt="UNICORN Racing" width="150">
  </picture>
</p>

<h1 align="center">UR-Mujoco</h1>

<p align="center"><b>The UNICORN race car on any computer: CPU, no NVIDIA, the same car model and sensors as <a href="https://github.com/unicorn-racing/sim-isaac">sim-isaac</a></b></p>

<p align="center">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-2ED47A?style=flat-square">
  <img alt="MuJoCo" src="https://img.shields.io/badge/MuJoCo-CPU-6E8BFF?style=flat-square">
  <img alt="status: in development" src="https://img.shields.io/badge/status-in%20development-F2A93B?style=flat-square">
</p>
<!-- ur-header:end -->

**In development.** A light version of [sim-isaac](https://github.com/unicorn-racing/sim-isaac): the same car model
and sensors on any computer (CPU; Linux, macOS and Windows), with the interface of f1tenth_gym. Plain Python: no ROS.

<p align="center"><img src="docs/viewer_lap.gif" width="640" alt="a car laps the duct oval in the viewer; inset shows the front camera the agent sees"></p>

| Part | Status |
|---|---|
| Car model (`ur_mujoco.vehicle`) | done: same trajectories as sim-isaac to 1e-9 (`tests/test_equivalence.py`) |
| Tracks: map_server maps, duct tracks, polylines -> MuJoCo walls (`ur_mujoco.world`) | done |
| 2D lidar (Hokuyo, GL-5), chassis IMU (with the real IMU's noise), wheel speed | done |
| `RaceEnv` (`reset` / `step`, f1tenth_gym style), wall and car contacts, laps | done |
| Camera (MuJoCo render) and the lab hall (from sim-assets) | done |
| Looks: the real car's meshes (wheels steer and spin), duct tubes with hoops, brighter light, chase view | done |
| Live web viewer (`ur-mujoco view`: three.js / WebGL in any browser, any GPU vendor) | done |

## SRX8: hilly tracks, thousands of cars on the GPU

<p align="center"><img src="docs/srx8.gif" width="480" alt="the SRX8 car drives over hills and a bridge with 3D LiDAR, IMU and wheel speeds"></p>

[`srx8/`](srx8/README.md) is a second simulator in this repository. A car with suspension drives on 3D tracks with hills, banks and bridges, on the CPU
(MuJoCo) or on the GPU (MuJoCo Warp). It comes with driving algorithms, localization, overtaking, reinforcement learning, a browser viewer and a
ROS 2 bridge. It has its own [installation](srx8/INSTALL.md) and is not part of the `ur_mujoco` package. It has not been compared with a real car yet.

## Install

```bash
git clone https://github.com/unicorn-racing/ur-mujoco.git && cd ur-mujoco
pip install -e ".[test,viz]"   # numpy, pyyaml, mujoco, pillow, scipy (+ pytest, matplotlib)
pytest                         # about 10 s
python examples/pure_pursuit.py --track hall_oval_v1 --speed 3.5 --gif lap.gif
```

**Windows** (native, no WSL): double-click `install_windows.bat`. It sets up both simulators and finds out by itself whether there is an NVIDIA card.
By hand: the same commands in PowerShell, best in a virtual environment. Nothing to compile, rendering uses the normal
graphics driver. Do not set `MUJOCO_GL`. [`srx8/`](srx8/INSTALL.md#windows-native-no-wsl) also needs the Microsoft C++ compiler.

```powershell
py -3.12 -m venv $HOME\venvs\ur-mujoco; & $HOME\venvs\ur-mujoco\Scripts\Activate.ps1
pip install -e ".[test,viz,view]"
ur-mujoco view          # opens the browser by itself (--no-browser: not); runs until Ctrl+C
```

## Drive

```python
import numpy as np
from ur_mujoco import RaceEnv

env = RaceEnv("f", num_agents=1, timestep=0.01, tires="normal", lidar="hokuyo")   # or "hall_oval_v1", a Track
obs, step_reward, done, info = env.reset()                                       # or reset(poses=[[x, y, theta]])
while not done:
    obs, step_reward, done, info = env.step(np.array([[0.1, 2.0]]))              # [steering angle rad, speed m/s]
```

- `obs` has f1tenth_gym's keys (`scans`, `poses_x`, `poses_y`, `poses_theta`, `linear_vels_x`, `linear_vels_y`,
  `ang_vels_z`, `collisions`, `lap_times`, `lap_counts`, `ego_idx`) plus `time`, `scan_time`, `imu_gyro`, `imu_accel`,
  `wheel_speed`, `erpm`, `steering_angle`. Poses are those of `base_link` (rear-axle centre, at wheel-centre height 0.0525 m), as on the car; sensor mounts are
  measured from it (the lidar is 0.18 m above the floor).
- Actions are Ackermann commands. `command_map="vesc_yaml"` (default) converts them like the real car's low-level stack,
  which is a little off (the car pulls about 2.5 deg right); `command_map="calibrated"` makes the steady-state wheel angle
  and speed equal to the command.
- Synchronous: the world only moves inside `step`. The car steps every `physics_dt` (10 ms, the step it was identified
  with; 5 ms also works); `timestep` is a multiple of it.
- Cars see each other in their scans and can hit walls and each other. A step that pushes a car further into something is
  undone and the car stops (it can back out); `collisions` stays 1 and `done` follows the ego car.

| Sensor | Settings |
|---|---|
| `lidar="hokuyo"` | 1081 beams, 270 deg, 40 Hz, 3 mm noise, no return = 65.533, range 0.01-60 m (the car's urg_node) |
| `lidar="gl5"` | SOSLAB GL-5: 1500 beams, 270 deg, 40 Hz, range 0.05-10 m: it detects up to 10 m although its driver reports 25 m, the car's key limit on long straights (`GL5.with_(range_max=25.0)` for 25 m); noise not measured yet: 0 |
| IMU | gyro and specific force at the IMU mount; `imu_noise="cv7"` adds the real IMU's white noise, bias and vibration |
| wheel speed | `wheel_speed` [m/s], `erpm` (motor), `steering_angle` (wheel angle) |
| `camera="front"` | 640 x 480 RGB, 25 Hz, about 129 x 115 deg (focal 5 mm, aperture 20.955 mm): `images` (num_agents, 480, 640, 3), `image_time`. **Mount provisional**: on the detection box's front face, (0.066, 0, 0.24) m from base_link, 10 deg down, so the car's own front and front wheels are in the image (the real camera is moving there; replace with the measured mount) |

A scan is cast from one pose (no motion during the sweep yet). Speed on one CPU core: one step with a 40 Hz Hokuyo scan
about 0.75 ms on the duct oval and about 1.6 ms on map f (616 wall boxes).

## Watch it live in a browser

<p align="center"><img src="docs/viewer.jpg" width="720" alt="ur-mujoco viewer in a browser: chase view of the car on the duct oval in the lab hall, the GL-5 scan in red"></p>

```bash
pip install -e ".[view]"           # websockets; three.js is in the repo (no npm, no internet needed)
ur-mujoco fetch-hall && ur-mujoco fetch-car
ur-mujoco view                      # a demo race at real time -> open http://127.0.0.1:8765 (next free port if taken)
```

- The browser draws everything (three.js, WebGL: NVIDIA, AMD, Intel, Apple), with soft shadows and lit materials, so the
  simulation step does not get slower. Keys: `1` chase, `2` orbit (drag, scroll), `3` top, `[` `]` other car.
- With a camera (`ur-mujoco view` turns it on; `--no-camera` turns it off) the image the agent gets, MuJoCo's render as it
  is, is shown small in the top right corner (JPEG, at most at the camera rate), so the browser's nicer drawing is not
  mistaken for what the agent sees.
- In your own loop: `viewer = Viewer(env)` once, then `viewer.update(obs)` after each `env.step` (cheap; the browser gets
  the newest state 30 times a second).
- It listens on 127.0.0.1 only. `--host 0.0.0.0` (or `Viewer(env, host="0.0.0.0")`) opens it to other computers on the
  network: anyone who can reach the port can watch.
- `ur-mujoco view --track f --cars 3 --speeds 3,2.5,2 --lidar hokuyo --no-hall` and so on; `--rate 2` runs at twice real time.

## Camera and the lab hall

<p align="center"><img src="docs/camera_views.png" width="720" alt="front camera: in the lab hall behind another car on the duct oval (left), on map f (right)"></p>

```bash
ur-mujoco fetch-hall                                          # once: the hall, about 2 MB from the GitHub release
ur-mujoco fetch-car                                           # once: the car's meshes, 0.7 MB
                                                             # both sha256-checked, into ~/.local/share/ur-mujoco (or $UR_MUJOCO_ASSETS)
```

To make the hall and the car yourself from sim-assets instead: `pip install -e ".[tools]"` (usd-core, fast-simplification),
then `python tools/convert_hall.py <sim-assets folder>` and `python tools/convert_car.py <sim-assets folder>`
(`tools/pack_hall.py` packs it into the release archive, reproducibly).

```python
env = RaceEnv("hall_oval_v1", camera="front", hall=True)    # the duct oval where it lies in the hall
obs, *_ = env.reset()
obs["images"][0]                                             # (480, 640, 3) uint8
```

- Rendering needs OpenGL from any GPU vendor (or none). macOS, Windows and a Linux desktop work as they are. On Linux without a display set `MUJOCO_GL=egl`
  before importing ur_mujoco: EGL works with NVIDIA and with Mesa drivers (AMD, Intel). `MUJOCO_GL=osmesa` renders on the
  CPU without a GPU but needs the OSMesa library (`sudo apt install libosmesa6`; not tested here).
- The camera works on any track; the hall is optional. The lidar sees the hall too (walls, curtains, objects).
- Cars are drawn with the real car's meshes (UNICORN_5 from sim-assets, the SRC_dw chassis decimated to ~41k triangles;
  the camera and NUC as plain stand-ins, no Mid-360, see NOTICE; front wheels steer, all wheels spin) when `ur-mujoco fetch-car` has been run, else as boxes (`car_visual=False` forces boxes). Contacts and
  the lidar always use the box. The camera's own car is hidden in its image.
- Every car carries the RoboRacer **detection box** over its rear axle (130 x 126.5 x 205 mm, 0.12-0.32 m above the
  floor; sim-assets `car/devices/detection_box`, drawn as a closed white box with the team logo on its front). It is part of the car for contacts and other cars' lidars:
  RoboRacer asks every car to fill at least 12 x 12 cm in every horizontal slice 10-30 cm above the floor.
- Duct tracks are drawn as fabric tubes with dark hoops every 10 cm (sim-isaac's duct geometry); contacts and the lidar
  use the capsule chain. `env.render_camera(0, "chase")` gives a view from 1 m behind the car.
- One step with a 40 Hz scan, two cars with 25 Hz cameras and the hall: about 2 ms (GPU through EGL).

## Tracks

- `Track.from_map_yaml(path)`: an occupancy-grid map in the map_server file format (yaml + image, as f1tenth_gym uses; no ROS needed); occupied cells become wall
  boxes 0.3 m high.
- `Track.from_duct_layout(path)`: a duct track (`track.json`: duct axes, centre line), ducts as capsules (0.4 m).
- `Track.from_polylines(walls, thickness)`.
- Built in: `"f"` (the stack's map f, with its centre line) and `"hall_oval_v1"` (the 9 x 13 m duct oval).

## The car

```python
from ur_mujoco.vehicle import SingleTrackModel

car = SingleTrackModel(condition="normal")      # tire set: "normal" (grip), "slick", "taped" (most slippery)
s = car.init_state()                            # at rest; init_state(n=64) for 64 cars in parallel
for k in range(400):
    s = car.step(s, car.from_ackermann(speed=4.0, steering_angle=0.1), dt=0.01)
print(s["x"], s["y"], s["yaw"], s["vx"], s["vy"], s["r"])
```

- Single-track body with Pacejka tires per axle (combined slip, load transfer), the steering servo (about 55 ms delay
  and 10 ms lag) and the VESC speed controller and drivetrain, identified on the real car (SRX_R_1) from 40 runs on three
  tire sets (peak friction about 1.3, 0.6 and 0.4). Parameters: `ur_mujoco/vehicle/params/vehicle_params_v2.yaml`.

## Where it comes from

The car model, its parameters and the IMU noise model are copied unchanged from sim-isaac (commit `572782c`, unchanged at
`c2caa53`); the tracks come from sim-isaac and ur-racestack. Sources and commits are listed in `NOTICE`.
`tools/make_reference.py` runs the sim-isaac car model on the command sequences of `tests/reference_cases.py` and stores
the result in `tests/data/reference_sim_isaac.npz`; `tests/test_equivalence.py` checks ur-mujoco against it (the difference
is exactly 0; a 1e-9 relative change in one tire coefficient already fails the test). The other tests compute their
expected values (room geometry, centripetal acceleration) instead of storing reference data.

## License

MIT (`LICENSE`), Copyright (c) 2026 UNICORN Racing (HMCLab, UNIST).
