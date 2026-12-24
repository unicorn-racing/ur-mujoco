"""Track coordinates and speed limits, shared by the bots, follow, overtake and predict.

A place on the road is written as (s, lateral): s = metres along the centre line, lateral = metres to the left of it.
Everything here comes from the centre line of the track, a map that is known before the race. All tensors work on whole batches.
"""
import numpy as np
import torch

CAR_LENGTH, CAR_WIDTH = 0.444, 0.278       # m, body outline used by the contact model (race.py)
CAR_CENTRE = 0.166                         # m, middle of the body in front of the rear axle. The pose is the rear axle.
TIGHTEST = 1 / 1.09                        # 1/m, largest curvature the steering can do (0.289 rad, wheelbase 0.324 m)


class Road:
    def __init__(self, line, device="cpu"):
        """line: sim.line of a driver, or model.Line(track_folder, "track")."""
        tensor = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.n, self.ds, self.length, self.width, self.device = line.n, line.ds, line.n * line.ds, line.width, device
        self.p, self.yaw = tensor(line.p), tensor(line.yaw)
        self.left = torch.stack([-torch.sin(self.yaw), torch.cos(self.yaw)], 1)       # unit vector to the left
        turn = np.angle(np.exp(1j * (np.roll(line.yaw, -5) - np.roll(line.yaw, 5))))
        self.curvature = tensor(turn / (10 * self.ds))                                # 1/m, > 0: left corner

    def index(self, s):
        return torch.round(s / self.ds).long() % self.n

    def to_xy(self, s, lateral):
        i = self.index(s)
        return self.p[i, :2] + lateral[..., None] * self.left[i]

    def locate(self, xy, near=None, window=1.5):
        """(s, lateral) of points (..., 2). near: s where to look, +- window metres (needed where the track crosses itself on a bridge)."""
        if near is None:
            i = torch.cdist(xy.reshape(-1, 2), self.p[:, :2]).argmin(1).view(xy.shape[:-1])
        else:
            m = int(window / self.ds)
            around = self.index(near)[..., None] + torch.arange(-m, m + 1, device=self.device)
            around = around % self.n
            best = (self.p[around, :2] - xy[..., None, :]).square().sum(-1).argmin(-1, keepdim=True)
            i = around.gather(-1, best)[..., 0]
        return i * self.ds, ((xy - self.p[i, :2]) * self.left[i]).sum(-1)

    def ahead(self, s_from, s_to):
        """Signed distance along the road from s_from to s_to, the short way round the lap."""
        return (s_to - s_from + self.length / 2) % self.length - self.length / 2

    def path_curvature(self, lateral):
        """Curvature of a path given as lateral offset (..., n) for every centre-line point."""
        path = self.p[:, :2] + lateral[..., None] * self.left
        step = 10                                                                    # 0.2 m: smooths the 2 cm grid
        before, after = torch.roll(path, step, -2), torch.roll(path, -step, -2)
        a, b, c = path - before, after - path, after - before
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        return 2 * cross / (a.norm(dim=-1) * b.norm(dim=-1) * c.norm(dim=-1)).clamp(min=1e-9)

    def speed_limit(self, lateral, top_speed, grip, brake=4.0):
        """Fastest speed (..., n) on a path: v^2 * curvature <= grip [m/s2], and slow enough to brake [m/s2] for what comes next."""
        path = self.p[:, :2] + lateral[..., None] * self.left
        step = (torch.roll(path, -1, -2) - path).norm(dim=-1).cpu().numpy()
        k = self.path_curvature(lateral).abs().cpu().numpy()
        v2 = np.minimum(top_speed ** 2, grip / np.maximum(k, 1e-3))
        for i in range(2 * self.n - 1, -1, -1):                                      # backwards, twice round the closed lap
            a, b = i % self.n, (i + 1) % self.n
            v2[..., a] = np.minimum(v2[..., a], v2[..., b] + 2 * brake * step[..., a])
        return torch.tensor(np.sqrt(v2), dtype=torch.float32, device=self.device)

    def race_line(self, room):
        """Lateral offset (n) of the path with the least curvature inside +- room metres.
        Least squares on the second derivative of the path, repeated because the distance between the points depends on the path."""
        from scipy.interpolate import CubicSpline
        from scipy.optimize import lsq_linear
        m = int(round(self.length / 0.3))                                            # one unknown every 30 cm
        pick = np.round(np.arange(m) * self.n / m).astype(int)
        centre, left = self.p[pick, :2].cpu().numpy(), self.left[pick].cpu().numpy()
        after, before = np.roll(np.eye(m), 1, 1), np.roll(np.eye(m), -1, 1)
        d = np.zeros(m)
        for _ in range(5):
            path = centre + d[:, None] * left
            ahead = np.linalg.norm(np.roll(path, -1, 0) - path, axis=1)[:, None]
            back = np.roll(ahead, 1, 0)
            bend = 2 / (ahead + back) * ((after - np.eye(m)) / ahead - (np.eye(m) - before) / back)
            A = np.vstack([bend * left[:, 0], bend * left[:, 1], 0.02 * np.eye(m)])
            b = -np.r_[bend @ centre[:, 0], bend @ centre[:, 1], np.zeros(m)]
            d = (d + lsq_linear(A, b, bounds=(-room, room)).x) / 2
        curve = CubicSpline(np.r_[pick, self.n], np.r_[d, d[0]], bc_type="periodic")
        return torch.tensor(curve(np.arange(self.n)).clip(-room, room), dtype=torch.float32, device=self.device)


def steer_along(road, obs, lateral_at, stiffness=5.7, damping=0.8, understeer=0.0245, delay=0.1, wheelbase=0.324):
    """Steering angle that keeps the car on a path: steering for the bend of the path + correction of the distance and the direction error.
    lateral_at(s) gives the wanted lateral offset (N) at the places s (N). obs needs pose, velocity and s (true pose, or a localization).

    stiffness   how fast a distance error is pulled back [rad/s], damping 1 = without swinging over
    understeer  extra steering per lateral acceleration [rad per m/s2]: the front tyres slip in fast corners
    delay       the errors are taken where the car will be after this time [s], because the steering is slow
    The four numbers are the best of 384 random draws on three tracks (mean error 2 - 5 cm at up to 5 m/s)."""
    v, turn, yaw = obs["velocity"][:, 0].clamp(min=0), obs["velocity"][:, 2], obs["pose"][:, 3]
    x = obs["pose"][:, 0] + v * delay * torch.cos(yaw + turn * delay / 2)
    y = obs["pose"][:, 1] + v * delay * torch.sin(yaw + turn * delay / 2)
    yaw, s = yaw + turn * delay, obs["s"] + v * delay

    back, here, front = (road.to_xy(s + d, lateral_at(s + d)) for d in (-0.25, 0.0, 0.25))
    direction = torch.atan2(front[:, 1] - back[:, 1], front[:, 0] - back[:, 0])
    a, b = here - back, front - here
    bend = torch.atan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)) * 2 / (a.norm(dim=1) + b.norm(dim=1))
    distance = -(x - here[:, 0]) * torch.sin(direction) + (y - here[:, 1]) * torch.cos(direction)           # > 0: car left of the path
    angle = torch.remainder(yaw - direction + torch.pi, 2 * torch.pi) - torch.pi

    slow = v.clamp(min=1.5)                                                           # no huge gains when standing
    feedback = stiffness ** 2 * wheelbase / slow ** 2 * distance + 2 * damping * stiffness * wheelbase / slow * angle
    return torch.atan(wheelbase * bend) + understeer * v ** 2 * bend - feedback
