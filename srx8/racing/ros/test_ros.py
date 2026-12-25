"""ROS 2 bridge test (about a minute): starts sim.py on the host, ros_node.py and probe_node.py in docker.

    cd srx8 && python -m racing.ros.test_ros ASSETS [--track FOLDER]      (a track that starts on a straight)

Checks message rates (ros2 topic hz), command delay, watchdog, initial pose, TF. Only its own containers are stopped.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from racing import core

HERE = Path(__file__).resolve().parent


def in_process_delay(assets, track):
    """The same speed step without ROS and in simulated time: what the car itself needs [ms]."""
    wp.set_device("cpu")
    env = core.Env(assets, 1, physics="cpu", sensors=("wheels",), scene="track_wall", substeps=5, track=track, random_start=False,
                   max_steps=10 ** 9, threads=1)
    obs = env.reset(np.array([0]))
    for k in range(1, 200):
        obs, _, _ = env.step(torch.tensor([[0.0, 1.0]]))
        if float(obs["wheels"][0].mean()) > 0.05:
            break
    env.close()
    return 1000 * k * env.dt


def bash(command):
    return subprocess.run(["bash", "-c", f"source {HERE}/docker_env.sh; {command}"], capture_output=True, text=True, check=True).stdout


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("--track")
    a = a.parse_args()
    if sys.platform == "win32":
        probe, log, bridge_log = run_windows(a)
    else:
        probe, log, bridge_log = run_linux(a)
    report(a, probe, log, bridge_log)


def sim_command(a, port):
    return [sys.executable, "-u", "-m", "racing.ros.sim", a.assets, "--port", str(port), "--camera", "rgb", "depth", "--seconds", "90",
            *(["--track", a.track] if a.track else [])]


def run_windows(a):
    """Docker Desktop: all ROS nodes in one container, see windows.py."""
    from racing.ros import windows
    windows.check(windows.IMAGE, "build")
    print(f"ROS_DOMAIN_ID={windows.DOMAIN} image={windows.IMAGE}")
    container = windows.Container(port=47841)
    own_group = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    sim = bridge = None
    try:
        sim = subprocess.Popen(sim_command(a, container.port), cwd=HERE.parents[1], **own_group)
        bridge = subprocess.Popen(container.bridge(), **own_group)
        probe = subprocess.run(container.command("python3", "-u", "/urrace/probe_node.py"), capture_output=True, text=True, timeout=80)
    finally:
        container.close()
        if sim:
            sim.send_signal(signal.CTRL_BREAK_EVENT)         # Windows cannot send Ctrl+C to one program
            log = sim.communicate(timeout=30)[0]
    return probe, log, bridge.communicate(timeout=10)[0]


def run_linux(a):
    domain = bash("echo $DOMAIN").strip()
    image = bash("echo $IMAGE").strip()
    port, tag = 47841, f"urrace-test-{os.getpid()}"
    dock = ["docker", "run", "--rm", "--init", "--network", "host", "--ipc", "host", "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/tmp", "-e", "ROS_LOG_DIR=/tmp/roslog", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", f"ROS_DOMAIN_ID={domain}",
            "-e", "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST", "-e", "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp", "-v", f"{HERE}:/urrace:ro"]
    setup = "source /opt/ros/jazzy/setup.bash; exec python3 -u /urrace/"
    print(f"ROS_DOMAIN_ID={domain} image={image}")
    sim = bridge = None
    try:
        sim = subprocess.Popen(sim_command(a, port), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE.parents[1])
        bridge = subprocess.Popen(dock + ["--name", f"{tag}-bridge", image, "bash", "-c", f"{setup}ros_node.py --port {port}"],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        probe = subprocess.run(dock + ["--name", f"{tag}-probe", image, "bash", "-c", f"{setup}probe_node.py"],
                               capture_output=True, text=True, timeout=80)
    finally:
        for name in ("probe", "bridge"):
            subprocess.run(["docker", "stop", "-t", "3", f"{tag}-{name}"], capture_output=True)
        if sim:
            sim.send_signal(2)
            log = sim.communicate(timeout=30)[0]
    return probe, log, bridge.communicate(timeout=10)[0]


def report(a, probe, log, bridge_log):
    lines = [line for line in probe.stdout.splitlines() if line.startswith("PROBE ")]
    if not lines:
        print(probe.stdout[-2000:], probe.stderr[-2000:], log[-2000:], bridge_log[-2000:])
        raise SystemExit("probe gave no result")
    r = json.loads(lines[0][6:])
    summary = json.loads(log.split("[sim] summary ")[1].splitlines()[0])
    print("\n| topic | ros2 topic hz |\n|---|---|")
    for topic, hz in r["rates"].items():
        print(f"| {topic} | {'-' if hz is None else f'{hz:.1f}'} |")
    own = in_process_delay(a.assets, a.track)
    print(f"\ncommand -> applied -> back in ROS: median {r['round_trip_ms']['median']:.1f} ms, max {r['round_trip_ms']['max']:.1f} ms")
    print(f"speed step -> wheels turn in /vesc/odom: median {r['speed_step_to_odom_ms']['median']:.0f} ms, "
          f"max {r['speed_step_to_odom_ms']['max']:.0f} ms (the car alone, simulated time: {own:.0f} ms)")
    print(f"watchdog: speed 0 {r['watchdog_stop_after_ms']:.0f} ms after the last command (limit 250)")
    print(f"initialpose error {r['initialpose_error_m']:.3f} m, scan beams {r['scan_beams']}, tf {r['tf']}")
    print(f"sim: {summary['sim_seconds']} s in {summary['wall_seconds']} s, late steps {summary['late_steps']}")
    ok = (not r["missing"] and r["rates"]["/imu/data"] and 50 <= r["rates"]["/imu/data"] <= 110 and 20 <= r["rates"]["/scan"] <= 40
          and 200 <= r["watchdog_stop_after_ms"] <= 400 and r["initialpose_error_m"] < 0.05)
    print("test:", "passed" if ok else f"FAILED (missing topics: {r['missing']})")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
