"""Runs in docker for run_stack.sh: what the operator does on the car. Gives the start pose to the stack
(/initialpose), waits until its localisation agrees, then presses the autodrive button (/joy button 5).
Afterwards it logs the localisation error (/car_state/odom against /sim/truth/odom) every 2 s."""
import math
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Joy


def main():
    rclpy.init()
    node = rclpy.create_node("engage")
    got, count = {}, {}

    def on(topic, m):
        got[topic], count[topic] = m, count.get(topic, 0) + 1

    for topic in ("/sim/truth/odom", "/car_state/odom"):
        node.create_subscription(Odometry, topic, lambda m, t=topic: on(t, m), 10)
    pose = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
    joy = node.create_publisher(Joy, "/joy", 10)

    def spin(seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    def error():
        if len(got) < 2:
            return None
        a, b = got["/sim/truth/odom"].pose.pose.position, got["/car_state/odom"].pose.pose.position
        return math.hypot(a.x - b.x, a.y - b.y)

    spin(8.0)                                              # let the stack load its map
    for attempt in range(20):
        if "/sim/truth/odom" in got:
            m = PoseWithCovarianceStamped()
            m.header.frame_id = "map"
            m.header.stamp = got["/sim/truth/odom"].header.stamp
            m.pose.pose = got["/sim/truth/odom"].pose.pose
            pose.publish(m)
        spin(2.0)
        print(f"initial pose attempt {attempt + 1}: localisation error {error()}", flush=True)
        if error() is not None and error() < 0.3:
            break
    else:
        print("the stack's localisation never agreed with the start pose; not engaging")
        return
    spin(2.0)
    for _ in range(5):
        joy.publish(Joy(axes=[0.0] * 6, buttons=[0, 0, 0, 0, 0, 1]))
        spin(0.2)
    print("engaged", flush=True)
    while rclpy.ok():
        spin(2.0)
        print(f"localisation error {error()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
