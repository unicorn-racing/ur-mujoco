"""RGB camera, 64 x 64, with exposure and pixel noise.

    python examples/train_rgb.py ASSETS
"""
import torch.nn as nn

from common import main


def observe(obs):
    return obs["rgb"][..., :3].permute(0, 3, 1, 2).contiguous()                  # already 8-bit: (N, 3, 64, 64)


def encoder(shape):
    return nn.Sequential(
        nn.Conv2d(3, 16, 8, 4), nn.ELU(),
        nn.Conv2d(16, 32, 4, 2), nn.ELU(),
        nn.Conv2d(32, 32, 3, 1), nn.ELU(),
        nn.Flatten())


if __name__ == "__main__":
    main("rgb", observe, encoder)
