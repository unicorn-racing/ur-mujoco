"""UDP packets between the simulator on the host (sim.py) and the ROS 2 node in docker (ros_node.py), localhost only.

Packet: MAGIC (4 s) | kind (B) | car (B) | stamp (d, seconds) | payload.
Camera images are too big for one packet: they go into a ring of slots in a shared-memory file (/dev/shm, both
sides see it because docker runs with --ipc host) and only the slot number is sent. On Windows a container cannot
share memory with the host: there the images go through a TCP connection (ImageServer, receive_images).
"""
import collections
import json
import mmap
import socket
import struct
import threading
import time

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


class ImageServer:
    """Simulator side of the TCP way: put(kind, car, stamp, h, w, data) never waits, a slow reader loses the oldest images."""

    def __init__(self, port):
        self.queue, self.ready = collections.deque(maxlen=8), threading.Event()
        self.listener = socket.create_server(("127.0.0.1", port))
        threading.Thread(target=self.serve, daemon=True).start()

    def put(self, kind, car, stamp, h, w, data):
        self.queue.append(pack(kind, car, stamp, struct.pack("<3i", len(data), h, w)) + data)
        self.ready.set()

    def serve(self):
        while True:
            try:
                peer, _ = self.listener.accept()
            except OSError:                                  # closed
                return
            with peer:
                peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.queue.clear()
                try:
                    while True:
                        self.ready.wait()
                        self.ready.clear()
                        while self.queue:
                            peer.sendall(self.queue.popleft())
                except OSError:                              # the ROS node went away: wait for the next one
                    pass

    def close(self):
        self.listener.close()


def receive_images(address, handle):
    """ROS side: calls handle(kind, car, stamp, h, w, data) for every image, for ever; connects again when the simulator restarts."""
    size = HEAD.size + 12
    while True:
        try:
            with socket.create_connection(address, timeout=5) as s, s.makefile("rb") as stream:
                s.settimeout(None)
                while len(head := stream.read(size)) == size:
                    kind, car, stamp, rest = unpack(head)
                    n, h, w = struct.unpack("<3i", rest)
                    data = stream.read(n)
                    if len(data) == n:
                        handle(kind, car, stamp, h, w, data)
        except OSError:
            pass
        time.sleep(0.5)
