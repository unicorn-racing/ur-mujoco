"""3D LiDAR: 16 rings of 360 distances. Sees the road surface and its edge, so an open road is enough.

    python examples/train_lidar3d.py ASSETS
"""
import torch
import torch.nn as nn

from common import main


def observe(obs):
    return (obs["lidar3d"].clamp(max=10) * 25.5).to(torch.uint8)[:, None]        # 0..10 m: (N, 1, 16, 360)


def encoder(shape):
    return nn.Sequential(                                                        # rings are few, columns are many
        nn.Conv2d(1, 16, (3, 5), (1, 3)), nn.ELU(),
        nn.Conv2d(16, 32, (3, 5), (2, 3)), nn.ELU(),
        nn.Conv2d(32, 32, 3, 2), nn.ELU(),
        nn.Flatten())


if __name__ == "__main__":
    main("lidar3d", observe, encoder)
