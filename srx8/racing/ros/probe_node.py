"""Runs inside docker next to ros_node.py (started by test_ros.py): measures what a ROS 2 user of the bridge sees.

Message rates with `ros2 topic hz`, the delay from command to effect, the watchdog, /sim/initialpose, TF and images.
The last line it prints is "PROBE " + JSON.
"""
import json
import math
import random
import re
import subprocess
import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu, LaserScan
from tf2_msgs.msg import TFMessage

RATE_TOPICS = ["/scan", "/imu/data", "/vesc/odom", "/clock", "/sim/truth/odom", "/camera/rgb/image_raw", "/camera/depth/image_raw"]


def rates(seconds=6):
    """All topics at once, each with its own `ros2 topic hz`."""
    runs = {t: subprocess.Popen(["timeout", "-s", "INT", str(seconds), "ros2", "topic", "hz", t], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env=dict(__import__("os").environ, PYTHONUNBUFFERED="1"))
            for t in RATE_TOPICS}
    out = {}
    for topic, run in runs.items():
        found = re.findall(r"average rate: ([\d.]+)", run.communicate()[0])
        out[topic] = float(found[-1]) if found else None
    return out


class Probe:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("probe")
        self.got = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for topic, kind, qos in (("/scan", LaserScan, 10), ("/imu/data", Imu, 10), ("/vesc/odom", Odometry, 10), ("/clock", Clock, 10),
                                 ("/sim/truth/odom", Odometry, 10), ("/sim/applied_cmd", AckermannDriveStamped, 10),
                                 ("/camera/rgb/image_raw", Image, 2), ("/tf", TFMessage, 100), ("/tf_static", TFMessage, latched)):
            self.node.create_subscription(kind, topic, lambda m, t=topic: self.got.__setitem__(t, m), qos)
        self.drive = self.node.create_publisher(AckermannDriveStamped, "/vesc/ackermann_cmd", 1)
        self.pose = self.node.create_publisher(PoseWithCovarianceStamped, "/sim/initialpose", 1)

    def spin(self, seconds, until=lambda: False):
        """Handle messages until `until()` is true or `seconds` passed. Returns the time it took."""
        start = time.perf_counter()
        while time.perf_counter() - start < seconds and not until():
            rclpy.spin_once(self.node, timeout_sec=0.001)
        return time.perf_counter() - start

    def command(self, steer, speed):
        m = AckermannDriveStamped()
        m.drive.steering_angle, m.drive.speed = float(steer), float(speed)
        self.drive.publish(m)

    def place(self, x, y, yaw):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = "map"
        p, q = m.pose.pose.position, m.pose.pose.orientation
        p.x, p.y, q.z, q.w = x, y, math.sin(yaw / 2), math.cos(yaw / 2)
        self.pose.publish(m)
        self.spin(0.3)

    def truth(self):
        p, q = self.got["/sim/truth/odom"].pose.pose.position, self.got["/sim/truth/odom"].pose.pose.orientation
        return p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def speed(self):
        return self.got["/vesc/odom"].twist.twist.linear.x

    def applied(self):
        m = self.got.get("/sim/applied_cmd")
        return (None, None) if m is None else (m.drive.steering_angle, m.drive.speed)


def median(v):
    return sorted(v)[len(v) // 2]


def main():
    result = dict(rates=None)
    probe = Probe()
    probe.spin(20, lambda: "/scan" in probe.got and "/camera/rgb/image_raw" in probe.got and "/sim/truth/odom" in probe.got)
    result["missing"] = [t for t in RATE_TOPICS[:6] if t not in probe.got]
    result["rates"] = rates()
    probe.spin(0.5)
    result["tf"] = sorted(f"{t.header.frame_id}->{t.child_frame_id}" for key in ("/tf", "/tf_static") if key in probe.got
                          for t in probe.got[key].transforms)
    result["scan_beams"] = len(probe.got["/scan"].ranges)
    start = probe.truth()

    # 1. command -> the simulator uses it -> it is visible in ROS again (the transport both ways)
    loop = []
    for i in range(40):
        probe.spin(random.uniform(0.02, 0.05))
        mark = 0.001 * (i + 1)
        probe.command(mark, 0.0)
        loop.append(probe.spin(1.0, lambda: abs((probe.applied()[0] or 9) - mark) < 1e-6))
    result["round_trip_ms"] = dict(median=1000 * median(loop), max=1000 * max(loop))

    # 2. speed step from standstill -> the wheels turn (/vesc/odom above 0.05 m/s); includes the motor's own delay
    effect = []
    for _ in range(8):
        probe.command(0.0, 0.0)
        probe.place(*start)
        probe.spin(0.5, lambda: abs(probe.speed()) < 0.02)
        t0 = time.perf_counter()
        last = 0.0
        while time.perf_counter() - t0 < 2.0 and probe.speed() < 0.05:
            if time.perf_counter() - last > 0.02:
                probe.command(0.0, 1.0)
                last = time.perf_counter()
            rclpy.spin_once(probe.node, timeout_sec=0.001)
        effect.append(time.perf_counter() - t0)
    result["speed_step_to_odom_ms"] = dict(median=1000 * median(effect), max=1000 * max(effect))

    # 3. watchdog: one command, then silence -> the applied speed goes to 0
    probe.command(0.0, 0.0)
    probe.place(*start)
    probe.command(0.0, 1.0)
    probe.spin(1.0, lambda: probe.applied()[1] == 1.0)
    result["watchdog_stop_after_ms"] = 1000 * probe.spin(2.0, lambda: probe.applied()[1] == 0.0)

    # 4. initial pose
    probe.spin(1.0)
    goal = start[0] + 0.5 * math.cos(start[2]), start[1] + 0.5 * math.sin(start[2])        # half a metre ahead on the straight
    probe.place(*goal, start[2])
    x, y, _ = probe.truth()
    result["initialpose_error_m"] = math.hypot(x - goal[0], y - goal[1])
    print("PROBE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
