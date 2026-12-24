"""Safety layer that can be put around any driver: watchdog, rate limits, automatic emergency braking (AEB).

    python -m racing.compare ASSETS "racing.safety:Safe?driver=pure_pursuit" --seconds 60
    python -m racing.compare ASSETS "racing.safety:Safe?driver=pure_pursuit,speed=3"      other arguments go to the inner driver

Input of the safety layer itself: 2D LiDAR and wheel speeds only (no true pose). The inner driver may use more;
if it uses the truth, the wrapper is marked **truth** in the table too. The road needs walls (scene "track_wall").

  1. Watchdog: speed 0 if the command is too old, is NaN / infinite, or is outside a sanity envelope.
  2. AEB: follows the arc of the current steering angle, finds the first LiDAR point the car body would hit, and
     brakes when the free distance is no longer enough to stop. Also caps the speed to what can still be stopped.
     It looks forward only: reversing is not protected.
  3. Rate limits on steering and speed (emergency braking is not rate limited).

Braking was MEASURED on the flat plane of this simulator (2 ms physics, command -1 m/s until standstill):
    speed [m/s]           1      2      3      4      5
    grip 1.0, distance  0.15   0.46   0.91   1.51   2.25 m
    grip 0.7, distance  0.15   0.48   0.97   1.65   2.49 m
Command 0 instead of -1 needs 0.06-0.10 m more. stop_distance() below fits these numbers. They hold for the
provisional tyre values of the car file, not for the real car.
"""
import math

import torch

from racing import core

FRONT = 0.388          # front bumper ahead of the car origin (rear axle), m  (hull box of srx_rl.xml)
HALF_WIDTH = 0.139     # half width of the hull box, m
T_BRAKE, A_BRAKE = 0.08, 6.0      # fit of the measured braking distances: delay [s], deceleration [m/s2]


def stop_distance(v):
    """Distance [m] the car still travels after the brake command at speed v [m/s] (tensor)."""
    v = v.clamp(min=0)
    return T_BRAKE * v + v * v / (2 * A_BRAKE)


def safe_speed(distance, delay):
    """Largest speed [m/s] from which the car stops within `distance` [m], reacting `delay` [s] late."""
    t = T_BRAKE + delay
    return A_BRAKE * (torch.sqrt(t * t + 2 * distance.clamp(min=0) / A_BRAKE) - t)


class Watchdog:
    """check(cmd, age) -> (cmd, stopped). cmd (N,2) [steer rad, speed m/s], age (N,) seconds since it was sent."""

    def __init__(self, timeout=0.25, max_steer=1.6, min_speed=-2.0, max_speed=8.0):
        self.timeout, self.max_steer, self.min_speed, self.max_speed = timeout, max_steer, min_speed, max_speed

    def check(self, cmd, age=None):
        steer, speed = cmd[:, 0], cmd[:, 1]
        steer_ok = torch.isfinite(steer) & (steer.abs() <= self.max_steer)    # more than the car can turn (0.29 rad): a broken command
        speed_ok = torch.isfinite(speed) & (speed >= self.min_speed) & (speed <= self.max_speed)
        bad = ~(steer_ok & speed_ok)
        if age is not None:
            bad |= age > self.timeout
        steer = torch.where(steer_ok, steer, torch.zeros_like(steer))             # keep a sane steering angle while stopping
        speed = torch.where(bad, torch.zeros_like(speed), speed)
        return torch.stack([steer, speed], 1), bad


class RateLimit:
    """Limit how fast steering [rad/s] and speed [m/s2] commands may change."""

    def __init__(self, steer_rate=8.0, accel=6.0, decel=10.0):
        self.steer_rate, self.accel, self.decel = steer_rate, accel, decel

    def __call__(self, cmd, last, dt):
        steer = last[:, 0] + (cmd[:, 0] - last[:, 0]).clamp(-self.steer_rate * dt, self.steer_rate * dt)
        speed = last[:, 1] + (cmd[:, 1] - last[:, 1]).clamp(-self.decel * dt, self.accel * dt)
        return torch.stack([steer, speed], 1)


class AEB:
    """Automatic emergency braking from one 2D LiDAR scan."""

    def __init__(self, lidar_spec, device, gap=0.10, side=0.0, release=0.15):
        """gap: distance [m] left in front of the bumper when stopped. side: extra half width [m]. 0: brake only if the
        body itself would hit; a margin adds false brakes where a driver passes a wall by a few cm.
        release: extra free distance [m] needed before the brake is let go."""
        f = math.radians(lidar_spec["fov"]) / 2
        angle = torch.linspace(-f, f, lidar_spec["columns"], device=device)
        self.cos, self.sin = torch.cos(angle), torch.sin(angle)
        self.x0, self.y0 = lidar_spec["xyz"][0], lidar_spec["xyz"][1]
        self.far = lidar_spec["max"] - 0.02
        self.gap, self.half, self.release = gap, HALF_WIDTH + side, release

    def free_distance(self, scan, steer):
        """(N,) metres the car can go on the arc of `steer` before a LiDAR point touches its body (inf: nothing)."""
        px, py = self.x0 + scan * self.cos, self.y0 + scan * self.sin             # points in the car frame
        ahead = (scan < self.far) & (px > self.x0 - 0.02)                          # points beside and behind do not count
        k = torch.tan(steer) / core.WHEELBASE                                       # curvature of the rear axle path, 1/m
        k = torch.where(k.abs() < 1e-3, torch.full_like(k, 1e-3), k)[:, None]
        r = 1 / k.abs()                                                             # turning radius
        y = py * torch.sign(k)                                                      # mirrored so that the turn is to the left
        rho = torch.hypot(px, r - y)                                                # distance of the point from the turn centre
        in_path = ahead & (rho >= r - self.half) & (rho <= torch.hypot(r + self.half, torch.full_like(r, FRONT)))
        angle = torch.atan2(px, r - y) - torch.asin((FRONT / rho.clamp(min=FRONT)))  # turn until the bumper reaches it
        distance = torch.where(in_path, (angle * r).clamp(min=0), torch.full_like(px, math.inf))
        return distance.topk(2, dim=1, largest=False).values[:, 1]                  # second nearest: ignore one stray beam


class Safe(core.Driver):
    """Watchdog + rate limits + AEB around another driver."""
    scene = "track_wall"

    def __init__(self, driver="pure_pursuit", aeb=True, gap=0.10, timeout=0.25, max_speed=8.0, steer_rate=8.0, accel=6.0, **inner):
        if isinstance(driver, str):
            name = driver + ("?" + ",".join(f"{k}={v}" for k, v in inner.items()) if inner else "")
            driver = core.load(name)
        self.inner, self.use_aeb, self.gap = driver, bool(aeb), gap
        self.truth = driver.truth
        self.sensors = tuple(dict.fromkeys(tuple(driver.sensors) + ("lidar2d", "wheels")))
        self.watchdog = Watchdog(timeout=timeout, max_speed=max_speed)
        self.rate = RateLimit(steer_rate=steer_rate, accel=accel)

    def start(self, sim):
        super().start(sim)
        self.inner.start(sim)
        self.aeb = AEB(sim.specs["lidar2d"], sim.device, gap=self.gap)
        zero = torch.zeros(sim.n, device=sim.device)
        self.v, self.last = zero.clone(), torch.zeros(sim.n, 2, device=sim.device)
        self.braking = zero.bool()
        self.count = dict(brake=0, cap=0, watchdog=0)      # how often each part stepped in (starts of an intervention)
        self.was = dict(brake=zero.bool(), cap=zero.bool(), watchdog=zero.bool())

    def restart(self, cars):
        self.inner.restart(cars)
        self.v[cars], self.last[cars], self.braking[cars] = 0, 0, False

    def _count(self, name, now):
        self.count[name] += int((now & ~self.was[name]).sum())
        self.was[name] = now.clone()

    def act(self, obs):
        cmd = self.inner.act(obs).to(self.sim.device).float()
        cmd, stopped = self.watchdog.check(cmd, getattr(self.inner, "age", None))
        self._count("watchdog", stopped)
        # speed from the wheels; a braking wheel can spin slower than the car moves, so it may fall only so fast
        self.v = torch.maximum(obs["wheels"].mean(1), self.v - 7.0 * self.sim.dt)
        out = self.rate(cmd, self.last, self.sim.dt)
        out[:, 1] = torch.where(stopped, cmd[:, 1], out[:, 1])
        cap = torch.zeros_like(stopped)
        if self.use_aeb:
            free = self.aeb.free_distance(obs["lidar2d"], out[:, 0].clamp(-self.sim.max_delta, self.sim.max_delta))
            need = stop_distance(self.v) + self.v * self.sim.dt + self.gap          # v*dt: the scan is one step old
            start = (self.v > 0.25) & (free < need)
            keep = self.braking & (self.v > 0.25) & (free < need + self.aeb.release)
            self.braking = (start | keep) & (out[:, 1] >= 0)
            limit = safe_speed(free - self.gap, self.sim.dt)
            limit = torch.where(limit < 0.35, torch.zeros_like(limit), limit)        # below 0.3 m/s the motor does not control
            cap = ~self.braking & (out[:, 1] > limit + 0.1)
            out[:, 1] = torch.where(out[:, 1] > 0, torch.minimum(out[:, 1], limit), out[:, 1])
            out[:, 1] = torch.where(self.braking, torch.full_like(free, -1.0), out[:, 1])
            self.debug = dict(aeb=self.braking.float(), cap=cap.float(), free=free.clamp(max=30))
        self._count("brake", self.braking)
        self._count("cap", cap)
        self.last = torch.where(self.braking[:, None], torch.stack([out[:, 0], torch.zeros_like(self.v)], 1), out)
        return out
