"""Example ROS 2 node: follow the gap. Reads /scan, publishes /vesc/ackermann_cmd.

    python3 example_node.py [--ros-args -p max_speed:=2.0]

Longer beams pull the steering towards them (weight = range^4, ranges cut at 3 m). Uses the LiDAR only.
"""
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

MAX_STEER = 0.29                  # rad, what the car can turn
HALF_CAR = 0.22                   # m, half car width plus a margin


class FollowGap(Node):
    def __init__(self):
        super().__init__("follow_the_gap")
        self.max_speed = self.declare_parameter("max_speed", 2.0).value
        self.pub = self.create_publisher(AckermannDriveStamped, "/vesc/ackermann_cmd", 1)
        self.create_subscription(LaserScan, "/scan", self.on_scan, 1)

    def on_scan(self, scan):
        r = np.minimum(np.array(scan.ranges), 3.0)
        a = scan.angle_min + scan.angle_increment * np.arange(len(r))
        front = np.abs(a) < np.radians(100)
        r, a = r[front], a[front]
        out = r.copy()                                      # widen every near edge by half a car ("disparity extender")
        for i in np.flatnonzero(np.abs(np.diff(r)) > 0.25):
            near = i if r[i] < r[i + 1] else i + 1
            beams = int(np.arctan(HALF_CAR / max(r[near], 0.05)) / scan.angle_increment)
            side = slice(near, near + beams) if near == i else slice(max(0, near - beams), near + 1)
            out[side] = np.minimum(out[side], r[near])
        weight = out ** 4
        steer = float(np.clip(0.8 * (a * weight).sum() / weight.sum(), -MAX_STEER, MAX_STEER))
        ahead = out[np.abs(a - steer) < 0.1].max()
        msg = AckermannDriveStamped()
        msg.header.stamp = scan.header.stamp
        msg.drive.steering_angle = steer
        msg.drive.speed = float(np.clip(0.5 + 0.6 * ahead, 1.0, self.max_speed))
        self.pub.publish(msg)


if __name__ == "__main__":
    rclpy.init()
    try:
        rclpy.spin(FollowGap())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
