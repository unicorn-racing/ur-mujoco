"""ROS 2 side of the bridge (rclpy, runs in docker, on Windows with native.py): packets from sim.py <-> topics.

    python3 ros_node.py [--port 47831] [--scan-topic /scan] [--no-odom-tf] [--host ADDRESS]

Car 0 (cars 1.. use the prefix /car1, frames car1/...):
  out /scan                 sensor_msgs/LaserScan   frame laser (no return: range_max)
  out /imu/data             sensor_msgs/Imu         frame imu_link (no orientation)
  out /vesc/odom            nav_msgs/Odometry       odom -> base_link, wheel dead reckoning (drifts)
  out /camera/rgb/image_raw, /camera/depth/image_raw (16UC1 mm), .../camera_info      if sim.py --camera
  out /sim/truth/odom       nav_msgs/Odometry       true pose in map: for scoring only
  out /sim/applied_cmd      AckermannDriveStamped   what the car was really told (after watchdog / safety)
  out /clock, /tf (odom -> base_link), /tf_static (base_link -> laser, imu_link, camera)
  in  /vesc/ackermann_cmd   ackermann_msgs/AckermannDriveStamped
  in  /sim/initialpose      geometry_msgs/PoseWithCovarianceStamped (put the car there, standing)
The image needs ackermann_msgs (ros:jazzy-ros-base does not have it; unicorn-rust:jazzy does).
"""
import argparse
import json
import math
import os
import socket
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import wire  # noqa: E402
from builtin_interfaces.msg import Time  # noqa: E402
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

try:
    from ackermann_msgs.msg import AckermannDriveStamped  # noqa: E402
except ImportError:
    sys.exit("ackermann_msgs is not in this image: apt install ros-$ROS_DISTRO-ackermann-msgs, or use unicorn-rust:jazzy")


def ros_time(t):
    s = int(math.floor(t))
    return Time(sec=s, nanosec=int((t - s) * 1e9))


def transform(stamp, parent, child, xyz, q):
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
    v, r = t.transform.translation, t.transform.rotation
    v.x, v.y, v.z = map(float, xyz)
    r.x, r.y, r.z, r.w = map(float, q)
    return t


class Car:
    """Publishers and subscribers of one car."""

    def __init__(self, bridge, i):
        node = bridge.node
        self.ns = "" if i == 0 else f"/car{i}"
        self.frame = "" if i == 0 else f"car{i}/"
        a = bridge.args
        self.scan = node.create_publisher(LaserScan, self.ns + a.scan_topic, 10)
        self.imu = node.create_publisher(Imu, self.ns + "/imu/data", 20)
        self.odom = node.create_publisher(Odometry, self.ns + "/vesc/odom", 20)
        self.truth = node.create_publisher(Odometry, self.ns + "/sim/truth/odom", 10)
        self.applied = node.create_publisher(AckermannDriveStamped, self.ns + "/sim/applied_cmd", 10)
        self.images = {}
        node.create_subscription(AckermannDriveStamped, self.ns + a.drive_topic,
                                 lambda m: bridge.send(wire.DRIVE, i, [m.drive.speed, m.drive.steering_angle]), 10)
        node.create_subscription(PoseWithCovarianceStamped, self.ns + "/sim/initialpose",
                                 lambda m: bridge.on_initialpose(i, m), 10)

    def image(self, node, name):
        if name not in self.images:
            self.images[name] = (node.create_publisher(Image, f"{self.ns}/camera/{name}/image_raw", 2),
                                 node.create_publisher(CameraInfo, f"{self.ns}/camera/{name}/camera_info", 2))
        return self.images[name]


class Bridge:
    def __init__(self, args):
        rclpy.init()
        self.args = args
        self.node = rclpy.create_node("sim_bridge")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.clock = self.node.create_publisher(Clock, "/clock", 10)
        self.tf = self.node.create_publisher(TFMessage, "/tf", 100)
        self.tf_static = self.node.create_publisher(TFMessage, "/tf_static", latched)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.conf, self.ring, self.cars, self.receiving = None, None, [], False

    def send(self, kind, car, values):
        self.tx.sendto(wire.pack(kind, car, 0.0, np.asarray(values, np.float64).tobytes()), (self.args.host, self.args.port))

    def on_initialpose(self, car, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.send(wire.INITPOSE, car, [p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))])

    def configure(self, conf):
        """The simulator sends its layout once a second; the first one creates the topics."""
        if self.conf == conf:
            return
        self.conf = conf
        self.cars = self.cars or [Car(self, i) for i in range(conf["cars"])]
        stamp = self.node.get_clock().now().to_msg()
        self.tf_static.publish(TFMessage(transforms=[
            transform(stamp, c.frame + "base_link", c.frame + child, *mount)
            for c in self.cars for child, mount in conf["frames"].items()]))
        if "camera" in conf and "ring" in conf:
            self.ring = wire.Ring(conf["ring"], conf["image_bytes"])
        elif "camera" in conf and not self.receiving:
            self.receiving = True
            threading.Thread(target=wire.receive_images, args=((self.args.host, conf["image_port"]), self.publish_image), daemon=True).start()
        self.node.get_logger().info(f"simulator connected: {conf['cars']} car(s)")

    def handle(self, data):
        kind, i, t, payload = wire.unpack(data)
        if kind == wire.CONFIG:
            return self.configure(json.loads(bytes(payload)))
        if self.conf is None:
            return
        stamp = ros_time(t)
        if kind == wire.CLOCK:
            return self.clock.publish(Clock(clock=stamp))
        car = self.cars[i]
        if kind == wire.SCAN:
            s, m = self.conf["scan"], LaserScan()
            m.header.stamp, m.header.frame_id = stamp, car.frame + "laser"
            ranges = np.frombuffer(payload, np.float32)
            m.angle_min, m.angle_increment = s["angle_min"], s["angle_increment"]
            m.angle_max = s["angle_min"] + s["angle_increment"] * (len(ranges) - 1)
            m.range_min, m.range_max = s["range_min"], s["range_max"]
            m.ranges = ranges.tolist()
            car.scan.publish(m)
        elif kind == wire.IMU:
            v, m = np.frombuffer(payload, np.float64).tolist(), Imu()
            m.header.stamp, m.header.frame_id = stamp, car.frame + "imu_link"
            m.orientation_covariance[0] = -1.0
            a, g = m.linear_acceleration, m.angular_velocity
            a.x, a.y, a.z, g.x, g.y, g.z = v
            car.imu.publish(m)
        elif kind == wire.ODOM:
            x, y, yaw, v, w = np.frombuffer(payload, np.float64).tolist()
            m = Odometry()
            m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, car.frame + "odom", car.frame + "base_link"
            p, q = m.pose.pose.position, m.pose.pose.orientation
            p.x, p.y, q.z, q.w = x, y, math.sin(yaw / 2), math.cos(yaw / 2)
            m.twist.twist.linear.x, m.twist.twist.angular.z = v, w
            car.odom.publish(m)
            if not self.args.no_odom_tf:
                self.tf.publish(TFMessage(transforms=[transform(stamp, m.header.frame_id, m.child_frame_id, (x, y, 0), (0, 0, q.z, q.w))]))
        elif kind == wire.TRUTH:
            v, m = np.frombuffer(payload, np.float64).tolist(), Odometry()
            m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, "map", car.frame + "base_link"
            p, q = m.pose.pose.position, m.pose.pose.orientation
            p.x, p.y, p.z, q.x, q.y, q.z, q.w = v[:7]
            m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z = v[7:10]
            car.truth.publish(m)
        elif kind == wire.APPLIED:
            m = AckermannDriveStamped()
            m.header.stamp = stamp
            m.drive.speed, m.drive.steering_angle = np.frombuffer(payload, np.float64).tolist()
            car.applied.publish(m)
        elif kind in (wire.RGB, wire.DEPTH) and self.ring is not None:
            slot, h, w = np.frombuffer(payload, np.int32).tolist()
            self.publish_image(kind, i, t, h, w, self.ring.get(slot, w * h * (3 if kind == wire.RGB else 2)))

    def publish_image(self, kind, i, t, h, w, data):
        car, rgb, m = self.cars[i], kind == wire.RGB, Image()
        image, info = car.image(self.node, "rgb" if rgb else "depth")
        m.header.stamp, m.header.frame_id = ros_time(t), car.frame + "camera_optical_frame"
        m.height, m.width, m.encoding, m.step = h, w, "bgr8" if rgb else "16UC1", w * (3 if rgb else 2)
        m.data = data
        image.publish(m)
        f, c = self.conf["camera"]["f"], CameraInfo()
        c.header, c.height, c.width, c.distortion_model, c.d = m.header, h, w, "plumb_bob", [0.0] * 5
        c.k = [f, 0.0, w / 2, 0.0, f, h / 2, 0.0, 0.0, 1.0]
        c.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        c.p = [f, 0.0, w / 2, 0.0, 0.0, f, h / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
        info.publish(c)

    def run(self):
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        rx.bind(("127.0.0.1" if self.args.host == "127.0.0.1" else "0.0.0.0", self.args.port + 1))
        def spin():                                                      # commands go out at once
            try:
                rclpy.spin(self.node)
            except (KeyboardInterrupt, ExternalShutdownException):
                pass
        threading.Thread(target=spin, daemon=True).start()
        rx.settimeout(0.2)
        try:
            while rclpy.ok():
                try:
                    self.handle(rx.recv(65536))
                except socket.timeout:
                    pass
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--port", type=int, default=wire.PORT)
    a.add_argument("--host", default="127.0.0.1", help="where the simulator runs, seen from here (Docker Desktop: host.docker.internal)")
    a.add_argument("--scan-topic", default="/scan")
    a.add_argument("--drive-topic", default="/vesc/ackermann_cmd")
    a.add_argument("--no-odom-tf", action="store_true", help="when your localization publishes base_link's parent itself")
    Bridge(a.parse_known_args()[0]).run()
