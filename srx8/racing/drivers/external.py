"""A driver whose commands come from another program over UDP: any language, no ROS.

    terminal 1:  python -m racing.compare ASSETS external --cars 1 --seconds 75
    terminal 2:  python racing/ros/external_client.py                       (or the C++ one, external_client.cpp)

    python -m racing.compare ASSETS "external?port=47900,timeout=0.25,realtime=1,truth=1"

Protocol: binary, little endian, one UDP packet per message, on localhost.
  client -> simulator  b"URC1", uint32 step, uint32 car, float32 steer [rad, + left], float32 speed [m/s]     (20 bytes)
                       Send step = 0xFFFFFFFF once (or every second) to say hello: the simulator answers to that address.
  simulator -> client  b"URS1", uint32 step, uint32 car, uint32 n, float32 time [s],
                       float32 steer_cmd, speed_cmd, wheel_speed [m/s],
                       float32 ax ay az [m/s2], gx gy gz [rad/s],
                       float32 x y yaw          (NaN unless truth=1),
                       float32 range[n] [m]     beam i looks at -135 + 270 * i / (n - 1) degrees, + left
  Reply with the step number you got. One packet per car and control step (20 Hz).

Timing: by default the simulator waits for your answer (lockstep), at most `timeout` seconds, so a slow program
drives the same as a fast one. realtime=1: the simulator runs on the wall clock and does not wait, as a real car.
Watchdog (both modes): no command newer than `timeout` s, NaN or a nonsense value -> the car is told to stop.
The driver sees only sensors unless truth=1 (then it is marked **truth** in the tables).
"""
import socket
import struct
import time

import torch

from racing import core
from racing.safety import Watchdog

HELLO = 0xFFFFFFFF
CMD = struct.Struct("<4sIIff")
HEAD = struct.Struct("<4sIII13f")        # magic, step, car, n, time + 12 values; then n floats


class Driver(core.Driver):
    sensors = ("lidar2d", "imu", "wheels")
    scene = "track_wall"

    def __init__(self, port=47900, timeout=0.25, realtime=0, truth=0, connect=30.0):
        self.port, self.timeout, self.realtime = int(port), float(timeout), bool(realtime)
        self.truth, self.connect = bool(truth), float(connect)

    def start(self, sim):
        super().start(sim)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", self.port))
        self.client, self.step = None, 0
        self.cmd = torch.zeros(sim.n, 2)
        self.got = [-1] * sim.n                 # last step each car got an answer for
        self.got_wall = [-1e9] * sim.n
        self.age = torch.zeros(sim.n, device=sim.device)
        self.watchdog = Watchdog(timeout=self.timeout)
        self.answered = True                    # False after a missed step: then do not wait long again
        self.next_tick = None
        print(f"external driver: waiting for a client on udp://127.0.0.1:{self.port}", flush=True)

    def receive(self, wait):
        """Read one packet, waiting at most `wait` seconds. False if there was none."""
        self.sock.settimeout(max(wait, 1e-4))
        try:
            data, address = self.sock.recvfrom(64)
        except (socket.timeout, BlockingIOError):
            return False
        except ConnectionResetError:                 # Windows: the client that got the last packet is gone
            return True
        if len(data) == CMD.size and data[:4] == b"URC1":
            _, step, car, steer, speed = CMD.unpack(data)
            self.client = address
            if step != HELLO and car < self.sim.n and step <= self.step and step >= self.got[car]:
                self.cmd[car, 0], self.cmd[car, 1] = steer, speed
                self.got[car], self.got_wall[car] = step, time.perf_counter()
        return True

    def send(self, obs):
        o = {k: v.cpu() for k, v in obs.items() if torch.is_tensor(v)}
        nan = float("nan")
        for i in range(self.sim.n):
            pose = [o["pose"][i, k].item() for k in (0, 1, 3)] if self.truth else [nan] * 3
            values = [obs["time"], *o["cmd"][i].tolist(), o["wheels"][i].mean().item(), *o["imu"][i].tolist(), *pose]
            ranges = o["lidar2d"][i].numpy().astype("<f4")
            self.sock.sendto(HEAD.pack(b"URS1", self.step, i, len(ranges), *values) + ranges.tobytes(), self.client)

    def act(self, obs):
        if self.client is None:                  # wait for the first hello, once
            end = time.perf_counter() + self.connect
            while self.client is None and time.perf_counter() < end:
                self.receive(0.1)
            if self.client is None and self.connect > 0:
                print("external driver: no client, the cars stand still", flush=True)
            self.connect = 0.0
        while self.receive(0.0):
            pass
        if self.client is not None:
            self.send(obs)
        if self.realtime:
            self.next_tick = max(self.next_tick or time.perf_counter(), time.perf_counter() - self.sim.dt) + self.sim.dt
            while time.perf_counter() < self.next_tick:
                self.receive(self.next_tick - time.perf_counter())
            age = [time.perf_counter() - t for t in self.got_wall]
        else:
            end = time.perf_counter() + (self.timeout if self.answered else 0.002)
            while self.client is not None and min(self.got) < self.step and time.perf_counter() < end:
                self.receive(end - time.perf_counter())
            self.answered = min(self.got) == self.step
            age = [(self.step - g) * self.sim.dt if g >= 0 else 1e9 for g in self.got]
        self.step += 1
        self.age = torch.tensor(age, dtype=torch.float32, device=self.sim.device)
        cmd, _ = self.watchdog.check(self.cmd.to(self.sim.device), self.age)
        return cmd
