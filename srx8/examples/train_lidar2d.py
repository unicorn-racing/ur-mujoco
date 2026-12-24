"""2D LiDAR: 361 distances around the car. It only sees things that stand up, so it needs a track with walls.

    python examples/train_lidar2d.py ASSETS                    # track with walls (default)
    python examples/train_lidar2d.py ASSETS --scene track      # open road: the LiDAR cannot see the road edge
"""
import torch
import torch.nn as nn

from common import main


def observe(obs):
    return (obs["lidar2d"].clamp(max=10) * 25.5).to(torch.uint8)[:, None]        # 0..10 m, 4 cm steps: (N, 1, 361)


def encoder(shape):
    return nn.Sequential(
        nn.Conv1d(1, 16, 7, 3), nn.ELU(),
        nn.Conv1d(16, 32, 5, 3), nn.ELU(),
        nn.Conv1d(32, 32, 3, 2), nn.ELU(),
        nn.Flatten())


if __name__ == "__main__":
    main("lidar2d", observe, encoder, scene="track_wall")
