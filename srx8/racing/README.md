# Racing examples and tools

Every driving algorithm has the same form: sensor values in, steering and speed out. So you can compare them under the same conditions and let them
race each other.

Run everything from `srx8/`. `assets` holds the car and the default track. The top of each file explains its options.

## Start here

```bash
python -m racing.compare assets onboard mpc follow_gap --seconds 75 --save runs/    # table of lap times
python -m racing.viewer.live assets onboard "raceline?safety=0.7"                   # watch live in the browser
python -m racing.viewer.drive assets --rivals "bot?speed=2"                         # drive with the keyboard or a gamepad
python -m racing.film out.mp4 runs/onboard.npz --seconds 20                         # turn a saved drive into a video
```

All of this works without a GPU. Only drivers with a camera are slow then.

## Driving algorithms

Call them by name and change settings with `"name?setting=value"`. Lap times are on the default track (128 m, hills and a bridge), without leaving the road.

| Name | Input | Map | Mean lap |
|---|---|---|---|
| **`onboard`** (3D localization + MPC) | 3D LiDAR, IMU, wheel speeds | yes | **25.0 s** |
| **`policy?file=racing/policies/lidar2d.onnx`** (reinforcement learning) | 2D LiDAR, IMU, wheel speeds | no | **29.6 s** |
| `follow_gap` | 2D LiDAR | no | 32.6 s |
| `disparity` | 2D LiDAR | no | 35.3 s |
| `wall_follow` | 2D LiDAR | no | 36.2 s |
| `depth_road?speed=4` | depth | no | 41.1 s |
| `localized` (localization + pure pursuit at 2 m/s) | LiDAR, IMU, wheel speeds | yes | 65 s |
| `mpc` | true position | yes | 22.5 s |
| `mppi` | true position | yes | 22.6 s |
| `stanley` | true position | yes | 25.1 s |
| `raceline` (pure pursuit on the race line) | true position | yes | 25.6 s |

- Drivers with the **true position** get it from the simulator, so a real car cannot use them as they are. Tables mark them with **truth**.
  `onboard` is the fair comparison: it estimates the position from sensors.
- On flat tracks `onboard?by=pf2d` needs only the 2D LiDAR instead of the 3D one.
- On a slippery road (`--friction 0.8`) `mpc`, `mppi` and `stanley` leave the road with their default settings. Lower `safety`.
- Also there: `policy` (a trained network), `external` (another program), `bot`, `follow`, `overtake`, `selfplay`.

## Add your own

Write a `Driver` in `racing/drivers/name.py` and call it `name`.

```python
from racing import core

class Driver(core.OneCar):              # one car at a time in numpy. For many cars at once in torch: core.Driver
    sensors = ("lidar2d", "imu")        # lidar2d lidar3d rgb depth imu wheels
    scene = "track_wall"                # the 2D LiDAR needs walls to see the road
    def drive(self, obs):
        return steer_rad, speed_mps
```

- Set `truth = True` to get the true position as well.
- C++ and other languages connect through `external` (UDP). Examples: `ros/external_client.py`, `ros/external_client.cpp`.
- A car that leaves the road is put back on the centre line, standing. Laps with an exit or a wall hit do not count for the mean lap time.

## Tracks

```bash
python -m racing.tracks random OUT --seed 3 --hills 0.3 --bank 8       # random
python -m racing.tracks random OUT --seed 3 --bridges --lift 0.15      # crosses over itself on bridges
python -m racing.tracks file   OUT track.json                          # editor file, or CSV: x,y,z,bank
python -m racing.tracks map    OUT map.yaml                            # 2D map of a real track
python -m racing.tracks join   OUT TRACK1 TRACK2 ...                   # several tracks in one world, for learning
python -m racing.tracks show   OUT picture.png
python -m racing.plan assets --track OUT --picture line.png            # race line and speeds
```

Every tool takes the new folder with `--track OUT`. A track has the same width everywhere. A map needs an inner and an outer wall.

## Localization and maps

```bash
python -m racing.locate.evaluate assets --quick                        # position errors of all methods
python -m racing.locate.slam drive assets log.npz --track FLAT         # drive one lap without a map and record
python -m racing.locate.slam map log.npz MAP                           # make a 2D map from the record
```

| Method | Sensors | Where | Median error |
|---|---|---|---|
| `pf2d` (particle filter) | 2D LiDAR, IMU, wheel speeds | tracks with walls | 2–5 cm |
| `track3d` | 3D LiDAR, IMU, wheel speeds | hills, bridges | 2–5 cm |
| SLAM | 2D LiDAR, IMU, wheel speeds | flat tracks only | 3–4 cm (map) |

At the start the localizer gets a rough position (off by 30 cm and 10 degrees), as when a person sets it on a real car.

## Racing and overtaking

```bash
python -m racing.compare assets --race "bot?speed=2,style=weave" overtake       # race on one track
python -m racing.rivals.evaluate assets --ego overtake "overtake?rivals=lidar"  # table of overtaking success
python -m racing.train_selfplay assets --out runs --minutes 10 --input lidar    # learn by racing against itself
```

- Cars hit each other and see each other with LiDAR and cameras. The 2D LiDAR looks over the car body, so rivals carry a blue box that it can see.
- `overtake` passes 69–100% of the bots, depending on their style, and 44–84% without any contact. With rivals found by LiDAR it passes 44–100%.
  Its own position is the true one in both cases.
- `selfplay` beats every bot up to 3 m/s, but still bumps into them often.

## Learning

The basic examples for each sensor are in [`examples/`](../examples/README.md). These are the next steps.

```bash
python -m racing.learn.train_robust assets --sensor lidar2d --minutes 12   # many tracks and randomized cars
python -m racing.learn.unseen assets --policy name=policy.pt               # test on 10 tracks it has never seen
python -m racing.learn.imitate assets --sensor depth                       # imitation learning (BC, DAgger)
python -m racing.learn.imitate assets --sensor depth --log my_drive.npz    # from your own driving
python -m racing.learn.export assets policy.pt --out policy.onnx           # ONNX file for a car
python -m racing.compare assets "policy?file=policy.onnx"                  # drive on sensors only
```

`racing/policies/lidar2d.onnx` was trained for 12 minutes on 32 tracks. On tracks it had never seen:

| Unseen tracks | Cars that finished a lap without leaving the road |
|---|---|
| 10 random ones (0.9–1.6 m wide, some with bridges) | 100% (grip 0.7–1.0) |
| the default track (128 m, hills and a bridge) | 100% at grip 0.85–1.0, 3% at grip 0.7 |

Depth policies do not get there yet: after 24 minutes 58–75% on the random tracks and 0% on the default track. To drive with a camera, train on
the track you want to drive (`examples/`, 96% after 5 minutes).

The ONNX file takes raw sensor values and gives steering [rad] and speed [m/s]. Steering differs from PyTorch by at most 3e-7 rad. One step takes
0.05 ms on the CPU.

## Watching and videos

```bash
python -m racing.viewer.replay runs/mpc.npz runs/raceline.npz              # saved drives on top of each other
python -m racing.film out.mp4 a.npz b.npz --title "A" "B" --seconds 15     # side by side in a video
```

- From another computer: `ssh -L 8890:127.0.0.1:8890 -L 8891:127.0.0.1:8891 this-computer`, then open the printed address.
- On NVIDIA `film` is faster with `--renderer optix`.

## ROS 2 and safety stop

```bash
IMAGE=my_ros_image bash racing/ros/run_demo.sh assets                                 # one lap through ROS 2
IMAGE=my_ros_image RACESTACK=~/ur-racestack bash racing/ros/run_stack.sh assets FLAT  # the UNICORN racestack drives the car
python -m racing.compare assets "racing.safety:Safe?driver=follow_gap"                # any driver with a safety stop around it
```

- Needs docker and an image with ROS 2 Jazzy, `ackermann_msgs` and CycloneDDS.
- On Windows use `python -m racing.ros.windows demo assets` and `... stack assets FLAT` instead: see [INSTALL](../INSTALL.md#ros-2-on-windows).
- Publishes `/scan` (33 Hz), `/imu/data` and `/vesc/odom` (100 Hz), and listens to `/vesc/ackermann_cmd`.
- `python -m racing.ros.sim assets --view` also shows the cars in the browser.
- The car stops when no command comes for 0.25 s.
- The safety stop looks ahead with the 2D LiDAR and stops 12–16 cm before a wall at 1–4 m/s. On the default track it also brakes 3–8 times per km for no
  reason. It does not protect reversing.

## What does not work or was not tested

- **Nothing was compared with a real car.** Tyres and suspension are provisional.
- 2D SLAM fails on the default track because of its hills.
- `depth_road` needs a road at least 5 cm above the floor.
- The UNICORN racestack was tested on a flat track only.
- Depth policies often leave unseen tracks in tight corners. RGB and 3D LiDAR policies were not tested on unseen tracks.
- Not tested: a real gamepad, imitation learning from a human drive, and the safety stop behind another car.
- Most learning results come from a single training run.

## Tests

```bash
python test_race.py assets                     # several cars, contacts, walls (needs an NVIDIA GPU)
python test_racing.py assets                   # drivers, tracks, IMU
python -m racing.test_control assets
python -m racing.test_rivals assets
python -m racing.locate.test_locate assets
python -m racing.learn.test_learn assets
python -m racing.viewer.test_viewer assets
python -m racing.ros.test_safety assets
python -m racing.ros.test_ros assets --track FLAT      # needs docker
```
