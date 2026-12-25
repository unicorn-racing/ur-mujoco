"""2D map of the walls for LiDAR localization: wall points, places where a car can be, and a distance field.

    from_track(folder)      the walls of a track folder (known beforehand, not the simulator state)
    from_ros(map.yaml)      an occupancy map, for example one made by slam.py
    write_ros(...)          writes map.yaml + map.png

The distance field holds the distance to the nearest wall on a grid, so one lookup per LiDAR beam is enough.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy.spatial import cKDTree

from racing import tracks


class WallMap:
    def __init__(self, walls, road, heading=None, cell=0.05, margin=1.0, device="cpu"):
        """walls (n,2) points on the walls, at most a few cm apart. road (m,2) points where a car can stand,
        heading (m) direction of the road there if it is known (then a global search knows the driving direction)."""
        self.walls, self.cell = np.asarray(walls), cell
        self.low = self.walls.min(0) - margin
        self.size = np.ceil((np.ptp(self.walls, axis=0) + 2 * margin) / cell).astype(int) + 1            # nx, ny
        x, y = np.meshgrid(self.low[0] + cell * np.arange(self.size[0]), self.low[1] + cell * np.arange(self.size[1]))
        far = cKDTree(self.walls).query(np.stack([x, y], -1).reshape(-1, 2), workers=4)[0]
        as_torch = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.field = as_torch(far.reshape(1, 1, *x.shape))                                              # (1, 1, ny, nx)
        self.low_t = as_torch(self.low)
        self.scale = as_torch(2 / ((self.size - 1) * cell))
        self.road = as_torch(road)
        self.heading = None if heading is None else as_torch(heading)

    def distance(self, xy):
        """Distance [m] to the nearest wall for points (..., 2). Points outside the grid get the value at its border."""
        grid = (xy - self.low_t) * self.scale - 1
        out = F.grid_sample(self.field, grid.reshape(1, 1, -1, 2), align_corners=True, padding_mode="border")
        return out.reshape(xy.shape[:-1])


def road_edges(folder, step=0.02):
    """Left and right road edge of a track folder, seen from above: two arrays (n, 2), and the centre line dictionary."""
    c = json.loads((Path(folder) / "centerline.json").read_text())
    centre = np.stack([c["x"], c["y"], c["z"]], 1)
    left = tracks.frames(c)[:, :, 1]
    return [(centre + side * c["width"] / 2 * left)[:, :2] for side in (1, -1)], c


def from_track(folder, device="cpu", cell=0.05):
    edges, c = road_edges(folder)
    across = np.linspace(0.2, 0.8, 7)[:, None, None]
    road = (edges[0] * across + edges[1] * (1 - across)).reshape(-1, 2)
    return WallMap(np.vstack(edges), road, np.tile(c["yaw"], 7), cell, device=device)


def from_ros(path, device="cpu"):
    """Dark cells are walls, bright cells are road. The driving direction is not known."""
    path = Path(path)
    info = yaml.safe_load(path.read_text(encoding="utf-8"))
    image = np.array(Image.open(path.parent / info["image"]).convert("L"))[::-1] / 255.0                 # row 0 = lowest y
    occupied = image if info.get("negate", 0) else 1 - image
    points = lambda mask: (np.argwhere(mask)[:, ::-1] + 0.5) * info["resolution"] + info["origin"][:2]
    walls, road = points(occupied > info["occupied_thresh"]), points(occupied < info["free_thresh"])
    road = road[cKDTree(walls).query(road)[0] > 0.2]                                                     # a car is not inside a wall
    return WallMap(walls, road, None, device=device)


def write_ros(folder, occupied, free, resolution, origin):
    """Boolean grids (ny, nx), row 0 = lowest y -> map.png + map.yaml. Unknown cells become grey."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    image = np.full(occupied.shape, 205, np.uint8)
    image[free], image[occupied] = 254, 0
    Image.fromarray(image[::-1]).save(folder / "map.png")
    info = dict(image="map.png", resolution=float(resolution), origin=[float(origin[0]), float(origin[1]), 0.0], negate=0, occupied_thresh=0.65, free_thresh=0.19)
    (folder / "map.yaml").write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")
    return folder / "map.yaml"
