"""Dead reckoning: where the car is, from wheel speeds and the IMU alone. The error grows with the distance driven.

Input: "imu" and "wheels", at the control rate. Runs for N cars at once (torch).

1. Speed. The rear wheels give the forward speed. Tyres slip a little under load, and the accelerometer
   measures that load, so the slip is corrected with two constants of the car.
2. Attitude. The gyro turns the last "up" direction, the accelerometer (gravity) slowly corrects it.
3. Position. Speed and yaw rate are projected on the ground plane and added up.

Every localizer in this package has the same three functions, so that they can be exchanged:
    start(sim)             once
    restart(cars, pose)    cars (N) bool were put at pose (N,3) x y yaw, standing still
    update(obs) -> pose    one control step, returns the estimate (N,3) x [m], y [m], yaw [rad] of the rear axle
"""
import torch

# Slip constants of the SRX8 tyre model, fitted on drives at 2 m/s: v_left = -SIDE * v * a_left, v = v_wheel * (1 - ALONG * a_forward)
SIDE = 0.0177                                                # s2/m
ALONG = 0.0079                                               # s2/m


def wrap(angle):
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


def moved(pose, move):
    """Add a small motion (forward, left, turn) to poses (..., 3)."""
    yaw = pose[..., 2] + move[..., 2] / 2                    # mean heading of the step
    c, s = torch.cos(yaw), torch.sin(yaw)
    x = pose[..., 0] + c * move[..., 0] - s * move[..., 1]
    y = pose[..., 1] + s * move[..., 0] + c * move[..., 1]
    return torch.stack([x, y, wrap(pose[..., 2] + move[..., 2])], -1)


class Odometry:
    sensors = ("imu", "wheels")

    def __init__(self, tau=1.0):
        self.tau = tau                                       # s, how slowly the accelerometer corrects the attitude

    def start(self, sim):
        self.dt = sim.dt
        self.pose = torch.zeros(sim.n, 3, device=sim.device)
        self.up = torch.zeros(sim.n, 3, device=sim.device)   # "up" of the world seen from the car
        self.velocity = torch.zeros(sim.n, 3, device=sim.device)
        self.move = torch.zeros(sim.n, 3, device=sim.device)  # last step on the ground plane: forward [m], left [m], turn [rad]
        self.fresh = torch.ones(sim.n, dtype=torch.bool, device=sim.device)
        self.sure = torch.ones(sim.n, dtype=torch.bool, device=sim.device)  # dead reckoning never knows that it is wrong

    def restart(self, cars, pose):
        self.pose = torch.where(cars[:, None], pose, self.pose)
        self.fresh = self.fresh | cars

    def update(self, obs):
        force, rate = obs["imu"][:, :3], obs["imu"][:, 3:]
        wheel = obs["wheels"][:, 2:].mean(1)                 # rear axle: the mean of left and right does not depend on turning
        forward = wheel * (1 - ALONG * force[:, 0])
        velocity = torch.stack([forward, -SIDE * forward * force[:, 1], torch.zeros_like(forward)], 1)

        # attitude: up is fixed in the world, so in the car frame it turns against the car
        gravity = force - (velocity - self.velocity) / self.dt - torch.linalg.cross(rate, velocity)
        up = self.up - torch.linalg.cross(rate, self.up) * self.dt
        up = up + self.dt / self.tau * (gravity / 9.81 - up)
        up = torch.where(self.fresh[:, None], force, up)     # standing: the accelerometer shows gravity only
        self.up = up / up.norm(dim=1, keepdim=True)
        velocity = torch.where(self.fresh[:, None], 0, velocity)
        self.velocity = velocity

        # car axes projected on the ground plane
        ux, uy, uz = self.up.unbind(1)
        cos_pitch = torch.sqrt(1 - ux ** 2)
        ahead = velocity[:, 0] * cos_pitch - velocity[:, 1] * ux * uy / cos_pitch
        left = velocity[:, 1] * uz / cos_pitch
        turn = (rate[:, 1] * uy + rate[:, 2] * uz) / cos_pitch ** 2
        self.rate, self.fresh = rate, torch.zeros_like(self.fresh)
        self.move = torch.stack([ahead, left, turn], 1) * self.dt
        self.pose = moved(self.pose, self.move)
        return self.pose


def attitude(up, yaw):
    """Rotation matrix car -> world (..., 3, 3) from the "up" direction (..., 3) and the heading (...)."""
    ux, uy, uz = up.unbind(-1)
    cos_pitch = torch.sqrt(1 - ux ** 2)
    zero = torch.zeros_like(ux)
    # columns forward, left, up of the car in a frame that has the heading of the car but is level
    level = torch.stack([torch.stack([cos_pitch, -ux * uy / cos_pitch, -ux * uz / cos_pitch], -1),
                         torch.stack([zero, uz / cos_pitch, -uy / cos_pitch], -1),
                         torch.stack([ux, uy, uz], -1)], -2)
    c, s, one = torch.cos(yaw), torch.sin(yaw), torch.ones_like(yaw)
    zero = torch.zeros_like(yaw)
    turn = torch.stack([torch.stack([c, -s, zero], -1), torch.stack([s, c, zero], -1), torch.stack([zero, zero, one], -1)], -2)
    return turn @ level
