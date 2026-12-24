"""Stay on the road with the depth camera alone: no map, no walls, no position.

    python -m racing.compare ASSETS depth_road "depth_road?speed=4"

Input: "depth" (N, H, W) in metres along the camera axis, and where the camera sits on the car.

1. Every pixel becomes a point in the car frame.
2. A pixel is a road edge when it lies near the height of the road and the depth of the pixel next to it jumps away:
   there the picture falls from the road down to the floor. Pixels of the own car (hood, front wheels) are left out.
3. The car steers along the arc that stays furthest away from all edge points (locate/arcs.py). Between two edges that is the middle.

Limits: it needs a road that lies at least about 5 cm higher than the floor around it. Where the road touches the floor
there is no edge in a depth picture and the car drives off. The default track is at least 16 cm high everywhere.
"""
import math

import torch

from racing import core
from racing.locate.arcs import clearest_arc


class Driver(core.Driver):
    sensors = ("depth",)
    scene = "track"

    def __init__(self, speed=2.0, side=2.5, reach=1.8, jump=0.15, farthest=2.5, most=128):
        """speed: the most [m/s]. side: slower in bends, so that the sideways acceleration stays below this [m/s2].
        reach: length of the steering arcs [m]. farthest: edges further away are ignored [m]. most: number of edge points kept, the nearest ones.
        jump: depth step between two pixels that counts as an edge, as a share of the depth."""
        self.speed, self.side, self.reach, self.jump, self.farthest, self.most = speed, side, reach, jump, farthest, most

    def rays(self, H, W, device):
        """Direction of every pixel in the car frame (x ahead, y left, z up), scaled so that point = camera + depth * ray."""
        specs = self.sim.specs
        focal = 0.5 * H / math.tan(math.radians(specs["rgb"]["fovy"]) / 2)
        down = math.radians(specs["depth"]["rpy_deg"][1])
        right = (torch.arange(W, device=device) + 0.5 - W / 2) / focal
        below = (torch.arange(H, device=device) + 0.5 - H / 2) / focal
        below, right = torch.meshgrid(below, right, indexing="ij")
        x = math.cos(down) - below * math.sin(down)
        z = -math.sin(down) - below * math.cos(down)
        return torch.stack([x, -right, z], -1), torch.tensor(specs["depth"]["xyz"], dtype=torch.float32, device=device)

    def edges(self, depth):
        """Nearest edge points (N, most, 2) in the car frame, and which of them are real."""
        N, H, W = depth.shape
        ray, camera = self.rays(H, W, depth.device)
        near = torch.nn.functional.pad(depth[:, None], (1, 1, 1, 1), mode="replicate")
        depth = near.unfold(2, 3, 1).unfold(3, 3, 1).reshape(N, H, W, 9).median(3).values            # missing pixels are single ones
        point = camera + depth[..., None] * ray
        x, z = point[..., 0], point[..., 2]
        road = (z.abs() < 0.06 + 0.15 * x) & (x < self.farthest)                                     # slopes up to 15 %
        road &= ~((x < 0.6) & (z > 0.03)) & ~((x < 0.5) & (point[..., 1].abs() < 0.22))              # not the own car
        falls = depth[:, :, 1:] - depth[:, :, :-1]                                                   # > 0: the right one of two pixels is further away
        step = self.jump * torch.minimum(depth[:, :, 1:], depth[:, :, :-1])
        edge = torch.zeros_like(road)
        edge[:, :, :-1] |= falls > step
        edge[:, :, 1:] |= falls < -step
        edge = (edge & road).flatten(1)
        order = torch.where(edge, x.flatten(1), 1e3).topk(self.most, 1, largest=False).indices
        return point.flatten(1, 2)[..., :2].gather(1, order[..., None].expand(-1, -1, 2)), edge.gather(1, order)

    def act(self, obs):
        points, seen = self.edges(obs["depth"])
        bend, _ = clearest_arc(points, seen, self.reach)
        steer = torch.atan(self.sim.wheelbase * bend)
        self.debug = {"edges": torch.where(seen[..., None], points, float("nan"))}
        speed = torch.sqrt(self.side / bend.abs().clamp(min=1e-3)).clamp(max=self.speed)
        return torch.stack([steer, speed], 1)
