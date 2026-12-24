"""Depth camera, 64 x 64, with depth noise and missing pixels.

    python examples/train_depth.py ASSETS
"""
import torch
import torch.nn as nn

from common import main


def observe(obs):
    return (obs["depth"].clamp(max=8) * (255 / 8)).to(torch.uint8)[:, None]      # 0..8 m, 3 cm steps: (N, 1, 64, 64)


def encoder(shape):
    return nn.Sequential(
        nn.Conv2d(1, 16, 8, 4), nn.ELU(),
        nn.Conv2d(16, 32, 4, 2), nn.ELU(),
        nn.Conv2d(32, 32, 3, 1), nn.ELU(),
        nn.Flatten())


if __name__ == "__main__":
    main("depth", observe, encoder)
