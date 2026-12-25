"""Example client for the "external" driver: follow the gap, standard library only.

    python racing/ros/external_client.py [port]     (start the simulator with:  python -m racing.compare ASSETS external --cars 1)
"""
import math
import socket
import struct
import sys
import time

sim = ("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 47900)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(1.0)
started, silent = False, 0
while silent < (5 if started else 60):                       # stop when the simulator is gone
    try:
        data = sock.recv(65536)
    except (socket.timeout, ConnectionError) as error:
        silent += 1
        if isinstance(error, ConnectionError):               # Windows reports at once that nobody listens yet
            time.sleep(1)
        sock.sendto(struct.pack("<4sIIff", b"URC1", 0xFFFFFFFF, 0, 0, 0), sim)     # hello
        continue
    started, silent = True, 0
    magic, step, car, n = struct.unpack_from("<4sIII", data)
    ranges = struct.unpack_from(f"<{n}f", data, 16 + 13 * 4)
    # follow the gap: average the beam directions within +-100 degrees, far beams count much more
    total = weighted = 0.0
    for i, r in enumerate(ranges):
        a = math.radians(-135 + 270 * i / (n - 1))
        if abs(a) < math.radians(100):
            w = min(r, 3.0) ** 4
            total, weighted = total + w, weighted + w * a
    steer = max(-0.29, min(0.29, 0.8 * weighted / total))
    front = min(r for i, r in enumerate(ranges) if abs(-135 + 270 * i / (n - 1) - math.degrees(steer)) < 6)
    speed = max(1.0, min(2.0, 0.5 + 0.6 * front))
    sock.sendto(struct.pack("<4sIIff", b"URC1", step, car, steer, speed), sim)
