"""Drive the car yourself in the browser, with the keyboard or a gamepad, and record it for imitation learning.

    python -m racing.viewer.drive ASSETS [--track FOLDER] [--rivals pure_pursuit,pure_pursuit?speed=1.5]
    options: --no-walls  --no-camera  --record-sensors lidar2d,imu,wheels,rgb  --res 160 96  --limit 3
             --out recordings  --friction 0.8  --host 127.0.0.1  --port 8890

live and drive use two ports (page and websocket; both are printed). From another computer forward both with the
same numbers: ssh -L 8890:127.0.0.1:8890 -L 8891:127.0.0.1:8891 this-machine

Keys: up/W throttle, down/S slower and reverse, left/right or A/D steer, space brake, R put the car back on the road,
T restart from the grid, Enter start/stop recording, C camera mode. Gamepad: left stick steers, RT throttle, LT brake
and reverse, A brake, Y put back.

Rivals start 1.5 m ahead of you, one behind the other. A car that leaves the road (half a road width from the middle)
is put back, standing. With walls the car is stopped by them; --no-walls takes them away.

A recording is a normal log (open it with racing.viewer.replay) with extra arrays obs_<sensor> (steps, 1, ...) of your
car: obs_x[k] is what the car sensed when the command cmd[k, 0] = (steer [rad], speed [m/s]) was given. obs_rgb is
B G R A uint8 as Env returns it. A step with done[k, 0] == 1 means the car left the road or was put back.

The driver "Human" uses no true state: only your eyes on the screen (which shows the true scene).
"""
import argparse
import re
import time
from pathlib import Path

import torch

from racing import core
from racing.viewer.session import Session

ACCEL = 3.0             # speed target change while throttle is held [m/s2]
COAST = 1.5             # slowing down with no key [m/s2]
BRAKE = 8.0             # [m/s2]
REVERSE = 1.0           # fastest backwards [m/s]
STEER_RATE = 1.2        # how fast the steering follows the key [rad/s]
CENTER_RATE = 2.0       # how fast it returns to straight [rad/s]


class Human(core.Driver):
    """Turns the last keyboard / gamepad input into smooth steering and a speed command."""

    def __init__(self, sensors=("lidar2d", "imu", "wheels", "rgb"), limit=3.0):
        self.sensors, self.limit = tuple(sensors), limit
        self.analog = False
        self.release()

    def release(self):
        self.steer_input, self.throttle, self.brake, self.heard = 0.0, 0.0, False, time.monotonic()

    def control(self, message):
        """A message from the page (see session.py)."""
        if message["type"] == "input":
            self.steer_input = max(-1.0, min(1.0, float(message.get("steer", 0))))
            self.throttle = max(-1.0, min(1.0, float(message.get("throttle", 0))))
            self.brake = bool(message.get("brake"))
            self.analog = bool(message.get("analog"))
            self.heard = time.monotonic()
        elif message["type"] == "limit":
            self.limit = max(0.5, min(6.0, float(message["speed"])))
        elif message["type"] == "gone":
            self.release()

    def restart(self, cars):
        self.steer, self.speed = 0.0, 0.0

    def act(self, obs):
        dt = self.sim.dt
        if time.monotonic() - self.heard > 1.0:                     # the page stopped talking: stop the car
            self.throttle, self.steer_input, self.brake = 0.0, 0.0, False
        target = self.steer_input * self.sim.max_delta
        rate = (CENTER_RATE if abs(target) < abs(self.steer) or target * self.steer < 0 else STEER_RATE) * dt
        self.steer += max(-rate, min(rate, target - self.steer))
        if self.brake:
            goal, rate = 0.0, BRAKE
        elif self.throttle > 0.02:
            goal, rate = self.throttle * self.limit, ACCEL if self.speed < self.throttle * self.limit else COAST
        elif self.throttle < -0.02:
            goal, rate = self.throttle * REVERSE, BRAKE / 2 if self.speed > 0 else ACCEL
        else:
            goal, rate = 0.0, COAST
        self.speed += max(-rate * dt, min(rate * dt, goal - self.speed))
        self.speed = max(-REVERSE, min(self.limit, self.speed))
        return torch.tensor([[self.steer, self.speed]], dtype=torch.float32, device=self.sim.device)


def split_names(text):
    """"a,b?speed=2,look=1" -> ["a", "b?speed=2,look=1"]: a comma before key=value belongs to the arguments."""
    return [n for n in re.split(r",(?!\w+=)", text) if n]


def make_session(assets, rivals=(), *, track=None, walls=True, sensors=("lidar2d", "imu", "wheels", "rgb"), res=(160, 96), limit=3.0, friction=None, noise=True):
    human = Human(sensors, limit)
    drivers = [human] + [core.load(n) for n in rivals]
    return Session(assets, drivers, ["human", *rivals], race=len(drivers) > 1, track=track, scene="track_wall" if walls else "track", noise=noise, res=res, friction=friction, ahead=1.5)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--track")
    a.add_argument("--rivals", default="")
    a.add_argument("--no-walls", action="store_true", help="without walls the 2D LiDAR sees only other cars")
    a.add_argument("--no-camera", action="store_true")
    a.add_argument("--record-sensors", default="lidar2d,imu,wheels,rgb", help="lidar2d lidar3d rgb depth imu wheels")
    a.add_argument("--res", type=int, nargs=2, default=(160, 96), help="camera width height")
    a.add_argument("--limit", type=float, default=3.0, help="speed limit at the start [m/s]")
    a.add_argument("--out", type=Path, default=Path("recordings"))
    a.add_argument("--friction", type=float)
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int)
    a.add_argument("--no-browser", action="store_true", help="do not open the page (it opens by itself on Windows)")
    a = a.parse_args()
    sensors = [s for s in a.record_sensors.split(",") if s and not (a.no_camera and s in ("rgb", "depth"))]
    session = make_session(a.assets, split_names(a.rivals), track=a.track, walls=not a.no_walls, sensors=sensors, res=tuple(a.res), limit=a.limit, friction=a.friction)
    session.out_folder = a.out
    session.run(a.host, a.port, mode="drive", extra_pages={"/limit.json": str(a.limit).encode()}, no_browser=a.no_browser)


if __name__ == "__main__":
    main()
