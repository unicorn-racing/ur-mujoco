"""Host side of the ROS 2 bridge: the simulator in real time, sensors out and drive commands in over UDP.

    cd srx8
    python -m racing.ros.sim ASSETS [--track FOLDER] [--race K] [--rivals "pure_pursuit?speed=1.5"] [--safety]
    bash racing/ros/run_demo.sh ASSETS [--track FOLDER]       (starts this and the docker side together)

Time step: substeps x 2 ms. Default 5 = 10 ms: IMU and odometry 100 Hz, LiDAR every 3rd step = 33 Hz.
Odometry is dead reckoned as on the real car: speed from the wheels, turning from the commanded steering. It
drifts. The true pose leaves only as /sim/truth/odom. A car that leaves the road is put back on the centre line.
One car runs on the CPU (0.5 ms a step, no waiting for a busy GPU); --device cuda:0 to change.
/sim/initialpose puts a car somewhere (a place off the road counts as leaving it).
No command for 0.25 s -> stop (safety.Watchdog). --safety also adds emergency braking and rate limits.
"""
import argparse
import json
import math
import os
import signal
import socket
import sys
import time

import mujoco
import numpy as np
import torch
import warp as wp

from racing import core, safety
from racing.ros import wire
from racing.ros.place import place

SENSORS = ("lidar2d", "imu", "wheels")

if sys.platform == "win32":                      # time.time() has 16 ms steps there before Python 3.13: too coarse for 100 Hz
    now = lambda start=time.time() - time.perf_counter(): start + time.perf_counter()
else:
    now = time.time


class FromRos(core.Driver):
    """The last command received for each car, and how old it is."""
    sensors = SENSORS

    def start(self, sim):
        super().start(sim)
        self.cmd = torch.zeros(sim.n, 2, device=sim.device)
        self.stamp = [-1e9] * sim.n
        self.age = torch.zeros(sim.n, device=sim.device)

    def set(self, car, steer, speed):
        self.cmd[car, 0], self.cmd[car, 1] = steer, speed
        self.stamp[car] = now()

    def act(self, obs):
        t0 = now()
        self.age = torch.tensor([t0 - t for t in self.stamp], dtype=torch.float32, device=self.sim.device)
        return self.cmd


def quat_xyzw(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return [q[1], q[2], q[3], q[0]]


def mounts(specs, res, cameras):
    """Sensor positions in base_link (the car origin: rear axle, on the floor) and the scan / camera layout."""
    lidar, cam = specs["lidar2d"], specs["rgb"]
    fov = math.radians(lidar["fov"])
    pitch = math.radians(cam["rpy_deg"][1])
    tilt = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])                  # camera: z forward, x right, y down
    frames = dict(laser=[lidar["xyz"], [0, 0, 0, 1]], imu_link=[[0, 0, 0], [0, 0, 0, 1]])
    conf = dict(frames=frames, scan=dict(angle_min=-fov / 2, angle_increment=fov / (lidar["columns"] - 1),
                range_min=float(lidar["min"]), range_max=float(lidar["max"])))
    if cameras:
        frames["camera_optical_frame"] = [cam["xyz"], quat_xyzw(tilt @ optical)]
        f = res[1] / 2 / math.tan(math.radians(cam["fovy"]) / 2)
        conf["camera"] = dict(width=res[0], height=res[1], f=f)
    return conf


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--track")
    a.add_argument("--race", type=int, default=1, help="number of cars; car 1.. get topics under /car1, /car2, ...")
    a.add_argument("--rivals", help="drive cars 1.. with this driver instead of ROS commands")
    a.add_argument("--safety", action="store_true", help="emergency braking and rate limits between ROS and the car")
    a.add_argument("--seconds", type=float, default=0, help="0: until Ctrl-C")
    a.add_argument("--laps", type=int, default=0, help="stop after this many laps of car 0")
    a.add_argument("--stop-on-exit", action="store_true", help="stop when car 0 leaves the road")
    a.add_argument("--substeps", type=int, default=5)
    a.add_argument("--scan-hz", type=float, default=33.3)
    a.add_argument("--beams", type=int, help="LiDAR beams (default: the car file, 361)")
    a.add_argument("--camera", nargs="*", default=[], choices=("rgb", "depth"))
    a.add_argument("--res", type=int, nargs=2, default=(160, 96))
    a.add_argument("--camera-hz", type=float, default=20)
    a.add_argument("--friction", type=float, default=1.0)
    a.add_argument("--port", type=int, default=wire.PORT)
    a.add_argument("--device", default="cpu", help="Warp device of the LiDAR and IMU model")
    a.add_argument("--view", action="store_true", help="show the cars in the browser (the page can only look: ROS drives)")
    a.add_argument("--no-browser", action="store_true", help="with --view: do not open the page (it opens by itself on Windows)")
    a.add_argument("--trace", help="CSV file: time, true pose, speed, command, odometry of car 0")
    a = a.parse_args()

    if sys.platform == "win32":                  # test_ros.py stops this program with Ctrl+Break: Windows cannot send Ctrl+C to one program
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    wp.set_device(a.device)
    K = a.race
    env = core.Env(a.assets, K, physics="cpu", sensors=SENSORS + tuple(a.camera), renderer="egl", res=tuple(a.res),
                   scene="track_wall", noise=True, substeps=a.substeps, track=a.track, race=K, on_exit="put_back", solid_walls=True,
                   max_steps=10 ** 9, random_start=False, threads=min(K, 4),
                   specs={"lidar2d": {"columns": a.beams}} if a.beams else None)
    env.set_friction(torch.full((K,), a.friction))
    sim = core.Sim(env, K)
    ros = FromRos()
    driver = safety.Safe(ros) if a.safety else ros
    driver.start(sim)
    watchdog = safety.Watchdog()
    rivals = None
    if a.rivals and K > 1:
        rivals = core.load(a.rivals)
        rivals.start(core.Sim(env, K - 1))
    obs = env.reset(np.array([0]))

    env.step(torch.zeros(K, 2, device=sim.device))                  # first call compiles: keep it off the clock
    conf = mounts(env.specs, a.res, a.camera)
    ring = images = None
    if sys.platform == "win32":
        conf.update(cars=K, image_port=a.port)
        images = wire.ImageServer(a.port) if a.camera else None
    else:
        conf.update(cars=K, ring=f"/dev/shm/urrace_frames_{a.port}", image_bytes=a.res[0] * a.res[1] * 4)
        ring = wire.Ring(conf["ring"], conf["image_bytes"], create=True) if a.camera else None
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", a.port))
    rx.setblocking(False)

    def send(kind, car, stamp, data=b""):
        tx.sendto(wire.pack(kind, car, stamp, data), ("127.0.0.1", a.port + 1))

    every_scan = max(1, math.ceil(1 / (a.scan_hz * env.dt) - 0.01))     # never faster than asked
    every_cam = max(1, math.ceil(1 / (a.camera_hz * env.dt) - 0.01))
    print(f"[sim] step {env.dt * 1000:.0f} ms: imu/odom {1 / env.dt:.0f} Hz, scan {1 / env.dt / every_scan:.1f} Hz"
          + (f", camera {1 / env.dt / every_cam:.1f} Hz" if a.camera else "") + f", track {env.line.length:.1f} m", flush=True)

    odom = np.zeros((K, 3))                      # x, y, yaw of the dead reckoning
    cmd = np.zeros((K, 2))                       # what was applied in the last step
    lap_start, laps, exits, late, lost = None, [], 0, 0, 0.0
    trace = open(a.trace, "w") if a.trace else None
    if trace:
        trace.write("t,x,y,yaw,speed,progress,cmd_steer,cmd_speed,odom_x,odom_y,odom_yaw\n")
    watch = None
    if a.view:
        from racing.viewer.session import Watch
        watch = Watch(env, ["ROS"] + [a.rivals or f"ROS /car{i}" for i in range(1, K)], "track_wall", no_browser=a.no_browser)
        if not a.no_browser:
            watch.wait(8)
    k, t0 = 0, now()
    started = t0
    try:
        while not a.seconds or k * env.dt < a.seconds:
            while True:                                               # commands from ROS
                try:
                    data = rx.recv(2048)
                except BlockingIOError:
                    break
                kind, car, _, payload = wire.unpack(data)
                if car >= K:
                    continue
                if kind == wire.DRIVE:
                    speed, steer = np.frombuffer(payload, np.float64)
                    ros.set(car, float(steer), float(speed))
                elif kind == wire.INITPOSE:
                    x, y, yaw = np.frombuffer(payload, np.float64)
                    place(env, car, x, y, yaw)
                    obs = env._obs()
                    print(f"[sim] car {car} placed at x {x:.2f} y {y:.2f} yaw {yaw:.2f}", flush=True)
            action = driver.act(dict(lidar2d=obs["lidar2d"], wheels=obs["wheels"], imu=obs["imu"],
                                     cmd=torch.as_tensor(cmd, dtype=torch.float32, device=sim.device), time=k * env.dt))
            if not a.safety:
                action, _ = watchdog.check(action, ros.age)
            action = action.clone()
            if rivals is not None:
                truth = core.truth(env)
                o = {key: value[1:] for key, value in truth.items() if key != "rivals"}
                o.update({s: obs[s][1:] for s in rivals.sensors}, cmd=action[1:], time=k * env.dt)
                action[1:] = rivals.act(o)
            obs, _, done = env.step(action)
            cmd = action.cpu().numpy().astype(float)
            if watch:
                watch.update(obs, action, done)
            k += 1

            stamp = t0 + k * env.dt                                    # pace to the wall clock
            lag = now() - stamp
            if lag < 0:
                time.sleep(-lag)
            elif lag > 0.2:
                late, lost = late + 1, lost + lag                       # fell behind: move the clock
                t0 += lag
                stamp += lag
            send(wire.CLOCK, 0, stamp)
            wheels = obs["wheels"].cpu().numpy().astype(float)
            imu = obs["imu"].cpu().numpy().astype(float)
            state = env.out["state"].cpu().numpy().astype(float)
            qpos = wp.to_torch(env.qpos).cpu().numpy().astype(float)
            for i in range(K):
                v = wheels[i].mean()
                steer = np.clip(cmd[i, 0], -env.max_delta, env.max_delta)
                w = v * math.tan(steer) / core.WHEELBASE
                yaw = odom[i, 2] + 0.5 * w * env.dt
                odom[i] += (v * math.cos(yaw) * env.dt, v * math.sin(yaw) * env.dt, w * env.dt)
                send(wire.APPLIED, i, stamp, np.array([cmd[i, 1], cmd[i, 0]]).tobytes())
                send(wire.IMU, i, stamp, imu[i].tobytes())
                send(wire.ODOM, i, stamp, np.r_[odom[i], v, w].tobytes())
                q = qpos[i, 3:7]
                send(wire.TRUTH, i, stamp, np.r_[qpos[i, :3], q[1], q[2], q[3], q[0], state[i, :3]].tobytes())
            if k % every_scan == 0:
                scan = obs["lidar2d"].cpu().numpy().astype(np.float32)
                for i in range(K):
                    send(wire.SCAN, i, stamp, scan[i].tobytes())
            if a.camera and k % every_cam == 0:
                for name in a.camera:
                    image = obs[name].cpu().numpy()
                    for i in range(K):
                        if name == "rgb":
                            data, kind = image[i, :, :, :3].tobytes(), wire.RGB
                        else:
                            mm = np.where(image[i] >= env.specs["depth"].get("far", 59.0), 0, image[i] * 1000)
                            data, kind = mm.clip(0, 65535).astype(np.uint16).tobytes(), wire.DEPTH
                        if images is not None:
                            images.put(kind, i, stamp, a.res[1], a.res[0], data)
                            continue
                        slot = ring.put(data)
                        send(kind, i, stamp, np.array([slot, a.res[1], a.res[0]], np.int32).tobytes())
            if k % round(1.0 / env.dt) == 1:
                tx.sendto(wire.pack_json(wire.CONFIG, conf), ("127.0.0.1", a.port + 1))

            progress = float(env.out["progress"][0])
            done0 = int(done[0])
            if done0 == 1:
                exits += 1
                print(f"[sim] t={k * env.dt:.1f} car 0 left the road after {progress:.1f} m (exit {exits})", flush=True)
                lap_start = None
            done_laps = int((progress - core.ROLL) // env.line.length) if progress > core.ROLL else -1
            if done_laps >= 0 and lap_start is None:
                lap_start, lap_count = k * env.dt, done_laps           # the clock runs from a flying start
            elif lap_start is not None and done_laps > lap_count:
                laps.append(k * env.dt - lap_start)
                lap_start, lap_count = k * env.dt, done_laps
                print(f"[sim] lap {len(laps)}: {laps[-1]:.2f} s", flush=True)
            if trace:
                yaw = math.atan2(2 * (qpos[0, 3] * qpos[0, 6] + qpos[0, 4] * qpos[0, 5]), 1 - 2 * (qpos[0, 5] ** 2 + qpos[0, 6] ** 2))
                trace.write(f"{k * env.dt:.3f},{qpos[0, 0]:.3f},{qpos[0, 1]:.3f},{yaw:.3f},{state[0, 0]:.3f},{progress:.2f},"
                            f"{cmd[0, 0]:.3f},{cmd[0, 1]:.3f},{odom[0, 0]:.3f},{odom[0, 1]:.3f},{odom[0, 2]:.3f}\n")
            if (a.laps and len(laps) >= a.laps) or (a.stop_on_exit and done0 == 1):
                break
    except KeyboardInterrupt:
        pass
    finally:
        yaw = odom[0, 2]
        print("[sim] summary " + json.dumps(dict(sim_seconds=round(k * env.dt, 2), wall_seconds=round(now() - started, 2),
              late_steps=late, lost_seconds=round(lost, 2), progress_m=round(float(env.out["progress"][0]), 2), laps=[round(t, 2) for t in laps],
              exits=exits, odom_end=[round(float(v), 2) for v in odom[0]])), flush=True)
        if trace:
            trace.close()
        if watch:
            watch.stop()
        if ring is not None:
            os.unlink(conf["ring"])                                            # our own shared-memory file
        if images is not None:
            images.close()
        env.close()


if __name__ == "__main__":
    main()
