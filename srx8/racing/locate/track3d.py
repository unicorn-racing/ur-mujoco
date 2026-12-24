"""Localization on a 3D road with hills, banks and a bridge, with a 3D LiDAR, IMU and wheel speeds, for N cars at once (torch).

Input: "lidar3d", "imu", "wheels" and the known 3D shape of the road (track folder). No walls needed.

A 2D map fails where one road crosses over another and where the LiDAR tilts. Here a particle lives on the road surface:
    s        metres along the centre line        lateral  metres to the left        heading  against the road direction
so height and slope follow from the known road, and the upper and the lower road of a bridge are different places. Each step:
1. move the particles along the road by the odometry (yaw rate about the road normal, minus the bend of the road),
2. weigh them with the LiDAR: points must lie on the road, on its sides and pillars, on walls (if there are any) or on the floor,
   found in a 3D distance field. Roll and pitch come from the IMU (odometry.py),
3. weigh them with the slope: the "up" direction of the IMU must match the slope and bank of the road at the particle,
4. resample and average, as in particle_filter.py.

Limits: on a flat road without walls there is nothing to see, so use walls=true there.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

import model  # model.py
from racing import tracks
from racing.locate.odometry import attitude, wrap
from racing.locate.particle_filter import ParticleFilter, fit_of, step_error


def read_obj(path):
    """Vertices (n, 3) and triangles (m, 3) of an .obj file."""
    lines = [line.split() for line in open(path)]
    vertices = np.array([w[1:4] for w in lines if w and w[0] == "v"], float)
    return vertices, np.array([[int(v.split("/")[0]) - 1 for v in w[1:4]] for w in lines if w and w[0] == "f"])


def surface_points(track, walls, per_m2=4000):
    """Random dense points on the road, on its sides and pillars, and on the walls."""
    rng = np.random.default_rng(0)
    meshes = [read_obj(Path(track) / name) for name in ("road_top.obj", "sides.obj")] + (model.walls(track) if walls else [])
    out = []
    for vertices, triangles in meshes:
        a, b, c = (vertices[triangles[:, k]] for k in range(3))
        count = rng.poisson(per_m2 * np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2)
        a, b, c = (np.repeat(p, count, 0) for p in (a, b, c))
        u, v = rng.random((2, len(a), 1))
        flip = u + v > 1
        u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
        out.append(a + u * (b - a) + v * (c - a))
    return np.vstack(out)


class Track3D(ParticleFilter):
    """The loop of ParticleFilter with particles (s, lateral, heading) on the road surface."""
    sensors = ("lidar3d", "imu", "wheels")

    def __init__(self, walls=False, start="near", particles=600, beams=240, sigma=0.05, trust=0.15, fit_needed=0.7, cell=0.05):
        """walls: the scene has walls on the road edges. The other arguments: see particle_filter.py."""
        super().__init__(None, start, particles, beams, sigma, trust, fit_needed)
        self.scene = "track_wall" if walls else "track"
        self.walls, self.cell = walls, cell

    def prepare(self, sim):
        tensor = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=sim.device)
        c = json.loads((Path(sim.track) / "centerline.json").read_text())
        R = tracks.frames(c)
        self.ds, self.n, self.half = c["ds"], len(c["x"]), c["width"] / 2
        self.length = self.n * self.ds
        self.centre, self.frame, self.yaw = tensor(np.stack([c["x"], c["y"], c["z"]], 1)), tensor(R), tensor(c["yaw"])
        change = (np.roll(R[:, :, 0], -1, 0) - np.roll(R[:, :, 0], 1, 0)) / (2 * self.ds)
        self.bend = tensor((change * R[:, :, 1]).sum(1))                                    # curvature inside the road surface, 1/m

        # 3D grid with the distance to the nearest surface. The floor z = 0 is added in distance().
        points = surface_points(sim.track, self.walls)
        low = points.min(0) - 0.5
        size = np.ceil((np.ptp(points, axis=0) + 1.0) / self.cell).astype(int) + 1
        full = np.zeros(size, bool)
        full[tuple(np.round((points - low) / self.cell).astype(int).T)] = True
        self.field = tensor(np.minimum(distance_transform_edt(~full) * self.cell, 0.5)).flatten()
        self.low, self.size = tensor(low), torch.tensor(size, device=sim.device)

        spec = sim.specs["lidar3d"]
        azimuth = np.radians(-spec["fov"] / 2 + np.arange(spec["columns"]) * spec["fov"] / spec["columns"])
        e, a = np.meshgrid(np.radians(spec["elevations"]), azimuth, indexing="ij")
        self.beam = tensor(np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3))
        self.mount, self.far = tensor(spec["xyz"]), min(spec["max"], 12.0)                  # beyond 12 m a small tilt error is too large

    def points(self, obs):
        scan = obs["lidar3d"].flatten(1)
        some = torch.randint(scan.shape[1], (self.beams,), device=scan.device)                # other beams every step
        r = scan[:, some]
        return self.mount + r[..., None] * self.beam[some], r < self.far - 0.1

    def distance(self, p):
        """Distance [m] from points (..., 3) to the nearest surface, at most 0.5."""
        i = ((p - self.low) / self.cell).round().long()
        inside = ((i >= 0) & (i < self.size)).all(-1)
        i = torch.minimum(i.clamp(min=0), self.size - 1)
        d = self.field[(i[..., 0] * self.size[1] + i[..., 1]) * self.size[2] + i[..., 2]]
        return torch.minimum(torch.where(inside, d, 0.5), p[..., 2].abs())

    def on_road(self, particles):
        """Particles (..., 3) -> position on the road surface (..., 3), driving direction (..., 3), road frame (..., 3, 3)."""
        i = (particles[..., 0] / self.ds).long() % self.n
        R, rest = self.frame[i], particles[..., 0:1] % self.ds
        position = self.centre[i] + rest * R[..., 0] + particles[..., 1:2] * R[..., 1]
        ahead = torch.cos(particles[..., 2:]) * R[..., 0] + torch.sin(particles[..., 2:]) * R[..., 1]
        return position, ahead, R

    def score(self, particles, points, hit, sigma):
        """From the LiDAR points (N, B, 3, car frame) and from the slope."""
        position, ahead, R = self.on_road(particles)
        up = self.odometry.up[self.car, None].expand(-1, particles.shape[1], -1)
        car = attitude(up, torch.atan2(ahead[..., 1], ahead[..., 0]))
        world = position[:, :, None] + torch.einsum("npij,nbj->npbi", car, points)
        reach = points.norm(dim=2)[:, None]
        d = self.distance(world)
        log_weight, fit = fit_of(d / (sigma + 0.012 * reach), d < 0.1 + 0.012 * reach, hit)     # a tilt error moves far points more
        normal = R[..., 2]
        road_up = torch.stack([ahead[..., 2], torch.linalg.cross(normal, ahead)[..., 2], normal[..., 2]], -1)
        slope = (road_up - up).norm(dim=2) / 0.05                                            # 0.05 rad: the springs let the car roll and pitch
        return log_weight - 0.5 * slope.clamp(max=5) ** 2, fit

    def advance(self, particles, noise):
        """Along the road by the last odometry step."""
        forward, left = (self.odometry.velocity[:, k, None] * self.dt for k in (0, 1))
        turn = self.odometry.rate[:, 2, None] * self.dt                                     # the gyro turns about the road normal
        error = noise * step_error(forward, turn)
        forward, left, turn = forward + error[..., 0], left + error[..., 1], turn + error[..., 2]
        s, lateral, heading = particles.unbind(2)
        bend = self.bend[(s / self.ds).long() % self.n]
        middle = heading + turn / 2
        along = (forward * torch.cos(middle) - left * torch.sin(middle)) / (1 - bend * lateral).clamp(min=0.3)
        side = forward * torch.sin(middle) + left * torch.cos(middle)
        lateral = (lateral + side).clamp(-self.half - 0.1, self.half + 0.1)
        return torch.stack([(s + along) % self.length, lateral, wrap(heading + turn - bend * along)], 2)

    def random(self, tries):
        """Anywhere on the road, looking along the road within 60 deg."""
        size = torch.tensor([self.length, 1.6 * self.half, 2.0], device=self.pose.device)
        return (torch.rand(tries, 3, device=self.pose.device) - torch.tensor([0, 0.5, 0.5], device=self.pose.device)) * size

    def difference(self, a, b):
        d = a - b
        return torch.stack([torch.remainder(d[..., 0] + self.length / 2, self.length) - self.length / 2, d[..., 1], wrap(d[..., 2])], -1)

    def from_pose(self, pose):
        """x y yaw -> s, lateral, heading of the nearest place. The heading separates the two roads of a crossing."""
        gap = (pose[:, None, :2] - self.centre[:, :2]).norm(dim=2)
        turn = wrap(pose[:, 2:] - self.yaw)
        i = (gap + 0.5 * turn.abs()).argmin(1)
        lateral = ((pose[:, :2] - self.centre[i, :2]) * self.frame[i, :2, 1]).sum(1)
        return torch.stack([i * self.ds, lateral, turn.gather(1, i[:, None])[:, 0]], 1)

    def to_pose(self, particle):
        position, ahead, _ = self.on_road(particle)
        return torch.cat([position[:, :2], torch.atan2(ahead[:, 1], ahead[:, 0])[:, None]], 1)
