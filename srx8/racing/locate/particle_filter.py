"""Monte Carlo localization with a 2D LiDAR on a known map of the walls, for N cars at once (torch).

Input: "lidar2d", "imu", "wheels" and a map (wallmap.py). The map is known beforehand, from the track folder or from slam.py.

Every car has a cloud of guesses (particles) x, y, yaw. Each control step:
1. move all particles by the odometry, with random errors,
2. put the LiDAR points on the map from every particle. A particle whose points lie on walls gets a high weight,
3. draw new particles in proportion to the weights when only few particles carry the weight,
4. the estimate is the mean of the particles around the best one.

Start: near a given pose, or anywhere on the road (start="global"). In the second case thousands of poses
all over the road are tried against the scan. One scan can fit several places, so the cloud may need some metres of driving
to agree on one; `sure` tells when it has.

Lost: when the scan does not fit the map for one second, the search over the whole road starts again.

Limits: the scan is treated as horizontal. On hills and banked roads the beams hit the road or pass over the walls.
"""
import numpy as np
import torch

from racing.locate import wallmap
from racing.locate.odometry import Odometry, moved, wrap


def pick(weight, count):
    """Systematic resampling: indices (N, count) drawn in proportion to weight (N, P), with little random scatter."""
    total = torch.cumsum(weight, 1)
    step = (torch.arange(count, device=weight.device) + torch.rand(len(weight), 1, device=weight.device)) / count
    return torch.searchsorted(total, step * total[:, -1:]).clamp(max=weight.shape[1] - 1)


def take(values, index):
    """values (N, P, D) at index (N, Q) -> (N, Q, D)."""
    return torch.gather(values, 1, index[..., None].expand(-1, -1, values.shape[2]))


def fit_of(d, close, hit):
    """d (N, P, B): distance to the map in sigmas. Log weight (N, P), and the share of beams that end close to the map."""
    like = torch.log(0.9 * torch.exp(-0.5 * d ** 2) + 0.1)                 # 0.1: beams that hit something that is not on the map
    hit, n = hit[:, None], hit.sum(1).clamp(min=1)[:, None]
    return (like * hit).sum(2), (close & hit).sum(2) / n


def step_error(way, turn):
    """Standard deviation of the odometry in one step: forward [m], left [m], turn [rad]."""
    way, turn = way.abs(), turn.abs()
    return torch.stack([0.004 + 0.10 * way, 0.004 + 0.05 * way, 0.003 + 0.05 * way + 0.05 * turn], -1)


class ParticleFilter:
    """2D filter. track3d.py uses the same loop with other particles: it replaces the functions between start() and restart()."""
    sensors = ("lidar2d", "imu", "wheels")
    scene = "track_wall"
    spread = (0.2, 0.2, 0.12)                                       # standard deviation of a given start pose, m m rad

    def __init__(self, map=None, start="near", particles=1000, beams=60, sigma=0.05, trust=0.2, fit_needed=0.8):
        """map: a map.yaml, default the walls of the track folder. sigma: how far a scan point may be from a wall [m].
        trust < 1: beams next to each other see the same wall, so they count less than independent measurements.
        fit_needed: share of the beams that must end on a wall of the map, otherwise the car is lost and searches the whole road."""
        self.map_file, self.anywhere, self.count, self.beams = map, start == "global", particles, beams
        self.sigma, self.trust, self.fit_needed = sigma, trust, fit_needed

    def start(self, sim):
        n, device = sim.n, sim.device
        self.dt = sim.dt
        self.odometry = Odometry()
        self.odometry.start(sim)
        self.car = slice(None)                                         # the cars that score() is asked about
        self.prepare(sim)
        self.particles = torch.zeros(n, self.count, 3, device=device)
        self.weight = torch.full((n, self.count), 1 / self.count, device=device)
        self.pose = torch.zeros(n, 3, device=device)
        self.agree = torch.zeros(n, device=device)                    # steps since all particles are in one place
        self.misfit = torch.zeros(n, device=device)                   # steps since the scan does not fit the map
        no = torch.zeros(n, dtype=torch.bool, device=device)
        self.search, self.given, self.sure = no, no, no               # needs a global search, start pose was given, knows its place

    # ---- what a particle is and how the LiDAR sees the map
    def prepare(self, sim):
        self.map = wallmap.from_ros(self.map_file, sim.device) if self.map_file else wallmap.from_track(sim.track, sim.device)
        spec = sim.specs["lidar2d"]
        self.far, self.mount = spec["max"], spec["xyz"][0]
        angle = np.radians(np.linspace(-spec["fov"] / 2, spec["fov"] / 2, spec["columns"]))
        self.used = torch.linspace(0, spec["columns"] - 1, self.beams, device=sim.device).round().long()
        self.angle = torch.tensor(angle, dtype=torch.float32, device=sim.device)[self.used]

    def points(self, obs):
        """Some beams as points in the car frame (N, B, 2), and which of them hit something."""
        r = obs["lidar2d"][:, self.used]
        return torch.stack([self.mount + r * torch.cos(self.angle), r * torch.sin(self.angle)], -1), r < self.far - 0.1

    def score(self, particles, points, hit, sigma):
        """How well the scan fits the map from every particle: log weight (N, P) and the share of beams that end on a wall."""
        c, s = torch.cos(particles[..., 2:]), torch.sin(particles[..., 2:])
        x, y = points[:, None, :, 0], points[:, None, :, 1]
        world = torch.stack([particles[..., :1] + c * x - s * y, particles[..., 1:2] + s * x + c * y], -1)   # (N, P, B, 2)
        d = self.map.distance(world)
        return fit_of(d / sigma, d < 0.15, hit)

    def advance(self, particles, noise):
        """One step of the odometry, with an error that grows with the motion. noise (N, P, 3) standard normal."""
        move = self.odometry.move[:, None]
        return moved(particles, move + noise * step_error(move[..., 0], move[..., 2]))

    def random(self, tries):
        """Particles (tries, 3) anywhere on the road."""
        i = torch.randint(len(self.map.road), (tries,), device=self.pose.device)
        yaw = torch.rand(tries, device=self.pose.device) * 2 * torch.pi
        if self.map.heading is not None:                                # cars look along the road, not against it
            yaw = self.map.heading[i] + (yaw - torch.pi) / 3
        return torch.cat([self.map.road[i], yaw[:, None]], 1)

    def difference(self, a, b):
        d = a - b
        return torch.cat([d[..., :2], wrap(d[..., 2:])], -1)

    def from_pose(self, pose): return pose                              # x y yaw -> particle
    def to_pose(self, particle): return torch.cat([particle[:, :2], wrap(particle[:, 2:])], 1)

    # ---- the filter
    def restart(self, cars, pose):
        self.odometry.restart(cars, pose)
        self.agree, self.misfit = torch.where(cars, 0, self.agree), torch.where(cars, 0, self.misfit)
        self.weight = torch.where(cars[:, None], 1 / self.count, self.weight)
        if self.anywhere:
            self.search, self.given = self.search | cars, self.given & ~cars
        else:
            self.search, self.given = self.search & ~cars, self.given | cars
            cloud = self.from_pose(pose)[:, None] + torch.randn_like(self.particles) * torch.tensor(self.spread, device=pose.device)
            self.particles = torch.where(cars[:, None, None], cloud, self.particles)

    def scatter(self, points, hit, tries=40000):
        """Global search with one scan (1, B, ...). Random poses on the road are far too few to hit the right one exactly, so first a blurred map
        (large sigma) is used, the better poses are kept and shaken, and the map gets sharper from round to round."""
        guess = self.random(tries)[None]
        for sigma in (0.4, 0.2, 0.1):
            log_weight, _ = self.score(guess, points, hit, sigma)
            guess = take(guess, pick(torch.softmax(self.trust * log_weight, 1), tries))
            guess = guess + torch.randn_like(guess) * torch.tensor([sigma / 2, sigma / 2, sigma / 4], device=guess.device)
        log_weight, _ = self.score(guess, points, hit, self.sigma)
        return take(guess, pick(torch.softmax(self.trust * log_weight, 1), self.count))[0]

    def update(self, obs):
        self.odometry.update(obs)
        points, hit = self.points(obs)
        for car in torch.nonzero(self.search)[:, 0].tolist():
            self.car = slice(car, car + 1)
            self.particles[car], self.weight[car] = self.scatter(points[self.car], hit[self.car]), 1 / self.count

        self.car = slice(None)

        # 1. move   2. weigh, more carefully as long as the place is not sure
        self.particles = self.advance(self.particles, torch.randn_like(self.particles))
        log_weight, fit = self.score(self.particles, points, hit, self.sigma)
        trust = torch.where(self.sure, self.trust, self.trust / 2)[:, None]
        self.weight = torch.softmax(trust * log_weight + torch.log(self.weight + 1e-30), 1)

        # 4. estimate: mean of the particles within 0.5 m and 0.5 rad of the best one
        top = self.weight.argmax(1, keepdim=True)
        best, self.fit = take(self.particles, top), fit.gather(1, top)[:, 0]
        offset = self.difference(self.particles, best)
        near = self.weight * ((offset[..., :2].norm(dim=2) < 0.5) & (offset[..., 2].abs() < 0.5))
        self.mean = best[:, 0] + (offset * near[..., None]).sum(1) / near.sum(1, keepdim=True)
        self.pose = self.to_pose(self.mean)

        # sure: the start pose was given, or nearly all particles are in one place for one second
        self.agree = torch.where(near.sum(1) > 0.9, self.agree + 1, 0)
        # lost: too many beams do not end on a surface of the map, for one second
        self.misfit = torch.where(self.fit < self.fit_needed, self.misfit + 1, 0)
        self.search = self.misfit > 1 / self.dt
        self.misfit, self.agree = torch.where(self.search, 0, self.misfit), torch.where(self.search, 0, self.agree)
        self.given = self.given & ~self.search
        self.sure = self.given | (self.agree > 1 / self.dt)

        # 3. draw new particles where the weight sits on fewer than half of them
        few = 1 / (self.weight ** 2).sum(1) < self.count / 2
        self.particles = torch.where(few[:, None, None], take(self.particles, pick(self.weight, self.count)), self.particles)
        self.weight = torch.where(few[:, None], 1 / self.count, self.weight)
        return self.pose
