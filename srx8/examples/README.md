# Reinforcement learning, one file per sensor

PPO examples that drive the track with a single sensor. Each file holds only the sensor processing and the network. PPO and the evaluation are in
`common.py`. Run them from `srx8/`.

| File | Sensor | Track |
|---|---|---|
| `train_lidar2d.py` | 2D LiDAR, 361 beams | with walls (without them the road edge is invisible) |
| `train_lidar3d.py` | 3D LiDAR, 16×360 | without walls |
| `train_rgb.py` | RGB 64×64 | without walls |
| `train_depth.py` | depth 64×64 | without walls |

```bash
python examples/train_rgb.py assets --minutes 2                       # train, then evaluate
python examples/train_rgb.py assets --load runs/rgb_track_s0.pt       # evaluate a saved policy
```

After 5 minutes of training (mean of 3 runs, tested on the track it was trained on):

| Sensor | 90 s without leaving the road | One lap |
|---|---|---|
| 2D LiDAR (walls) | 96% | 27.4 s |
| 3D LiDAR | 96% | 27.0 s |
| RGB | 95% | 27.1 s |
| depth | 96% | 27.5 s |

- The network also gets the true speed and yaw rate of the car.
- The evaluation spreads 64 cars over the track and drives 90 s. `one_lap` is the share that finished a lap without leaving the road, `no_exit` the
  share that never left it.
- On NVIDIA `--renderer optix` is faster: RGB training went from 32,528 to 67,182 steps/s on an RTX 4080 SUPER.
- Not enough GPU memory: lower `--cars`.
- For your own sensor processing or network, change only `observe` and `encoder`.

These policies know one track. For tracks they have never seen, go on with [racing/](../racing/README.md#learning).
