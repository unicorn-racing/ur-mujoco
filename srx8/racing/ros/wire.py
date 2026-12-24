"""UDP packets between the simulator on the host (sim.py) and the ROS 2 node in docker (ros_node.py), localhost only.

Packet: MAGIC (4 s) | kind (B) | car (B) | stamp (d, seconds) | payload.
Camera images are too big for one packet: they go into a ring of slots in a shared-memory file (/dev/shm, both
sides see it because docker runs with --ipc host) and only the slot number is sent.
"""
import json
import mmap
import struct

HEAD = struct.Struct("<4sBBd")
MAGIC = b"URR1"
PORT = 47831                     # the simulator listens here, the ROS node on PORT + 1

# simulator -> ROS node
CONFIG, CLOCK, SCAN, ODOM, IMU, TRUTH, RGB, DEPTH, APPLIED = range(9)
# ROS node -> simulator
DRIVE, INITPOSE = 20, 21


def pack(kind, car, stamp, payload=b""):
    return HEAD.pack(MAGIC, kind, car, stamp) + payload


def pack_json(kind, obj):
    return pack(kind, 0, 0.0, json.dumps(obj).encode())


def unpack(data):
    magic, kind, car, stamp = HEAD.unpack_from(data)
    if magic != MAGIC:
        raise ValueError("not a bridge packet")
    return kind, car, stamp, memoryview(data)[HEAD.size:]


class Ring:
    """n image slots of `size` bytes in a shared-memory file. Writer: put(bytes) -> slot. Reader: get(slot, nbytes)."""

    def __init__(self, path, size, n=8, create=False):
        self.size, self.n, self.next = int(size), n, 0
        if create:
            with open(path, "wb") as f:
                f.truncate(self.size * n)
        self.file = open(path, "r+b")
        self.map = mmap.mmap(self.file.fileno(), self.size * n)

    def put(self, data):
        k = self.next % self.n
        self.map[k * self.size:k * self.size + len(data)] = data
        self.next += 1
        return k

    def get(self, k, nbytes):
        return self.map[k * self.size:k * self.size + nbytes]
