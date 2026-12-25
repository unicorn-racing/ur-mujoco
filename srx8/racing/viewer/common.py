"""Shared by replay, live and drive: the track and car meshes for the page, and a small web server.

Binary format sent to the page (scene and logs): uint32 header length, JSON header padded to 4 bytes,
then the raw arrays. The header lists every array as [name, type, shape, byte offset after the header].
"""
import gzip
import json
import socket
import struct
import sys
import threading
import webbrowser
import xml.etree.ElementTree as ET
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import model  # noqa: E402  (model.py)

WEB = Path(__file__).with_name("web")
PORTS = range(8890, 8900)
ROLL = 5.0                                  # m after the start where the lap clock begins (same as racing.core)
WHEELS = ("fl", "fr", "rl", "rr")


def pack(header, arrays):
    """header: dict, arrays: {name: numpy array} -> bytes."""
    table, blobs, offset = [], [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a, np.uint32 if a.dtype.kind in "iu" else np.float32)
        table.append([name, a.dtype.name, list(a.shape), offset])
        blobs.append(a.tobytes())
        offset += a.nbytes
    head = json.dumps(dict(header, arrays=table)).encode()
    head += b" " * (-len(head) % 4)
    return struct.pack("<I", len(head)) + head + b"".join(blobs)


def unpack(data):
    """The reverse of pack (used by the tests)."""
    n = struct.unpack("<I", data[:4])[0]
    header = json.loads(data[4:4 + n])
    arrays = {}
    for name, dtype, shape, offset in header["arrays"]:
        arrays[name] = np.frombuffer(data, dtype, int(np.prod(shape)), 4 + n + offset).reshape(shape)
    return header, arrays


def read_obj(path):
    """(vertices (V,3), faces (F,3), uv (V,2) or None). A vertex used with two texture points is split."""
    v, vt, f = [], [], []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append(p[1:4])
        elif p[0] == "vt":
            vt.append(p[1:3])
        elif p[0] == "f":
            f.append(p[1:4])
    v = np.array(v, np.float32)
    corners = [c.split("/") for t in f for c in t]
    vi = np.array([int(c[0]) for c in corners]) - 1
    if not vt:
        return v, vi.reshape(-1, 3), None
    ti = np.array([int(c[1]) for c in corners]) - 1
    pairs, faces = np.unique(np.stack([vi, ti], 1), axis=0, return_inverse=True)
    return v[pairs[:, 0]], faces.reshape(-1, 3), np.array(vt, np.float32)[pairs[:, 1]]


def decimate(v, f, cell):
    """Merge all vertices that fall in the same cube of size cell [m]. Coarse but good enough to look at."""
    _, group = np.unique(np.floor(v / cell).astype(np.int64), axis=0, return_inverse=True)
    group = group.ravel()
    count = np.bincount(group)
    merged = np.stack([np.bincount(group, v[:, i]) / count for i in range(3)], 1)
    f = group[f]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    return merged.astype(np.float32), f[keep]


def car_parts(assets):
    """Meshes of one car in the body frame: [(name, wheel number or -1, rgb, vertices, faces)]."""
    assets = Path(assets)
    root = ET.parse(assets / "srx_rl.xml").getroot()
    files = {m.get("name"): m.get("file") for m in root.iter("mesh") if m.get("file")}
    parts = []
    for g in root.iter("geom"):
        if g.get("type") != "mesh":
            continue
        name = g.get("name")
        wheel = WHEELS.index(name[:2]) if name[:2] in WHEELS and name[2] == "_" else -1
        v, f, _ = read_obj(assets / files[g.get("mesh")])
        v, f = decimate(v, f, 0.006 if wheel < 0 else 0.004)
        parts.append((name, wheel, [float(c) for c in g.get("rgba").split()[:3]], v, f))
    return parts


@lru_cache(maxsize=4)
def scene_bytes(assets, track, scene):
    """Everything that does not move: road, deck sides, walls (scene "track_wall"), and the car meshes."""
    assets, track = Path(assets), Path(track)
    arrays, meshes, parts = {}, [], []
    for name in ("road_top", "sides"):
        v, f, uv = read_obj(track / f"{name}.obj")
        arrays[f"{name}.v"], arrays[f"{name}.f"] = v, f
        if uv is not None:
            arrays[f"{name}.uv"] = uv
        meshes.append(name)
    if scene == "track_wall":
        for i, (v, f) in enumerate(model.walls(track)):
            arrays[f"wall{i}.v"], arrays[f"wall{i}.f"] = v, f
            meshes.append(f"wall{i}")
    for name, wheel, rgb, v, f in car_parts(assets):
        arrays[f"{name}.v"], arrays[f"{name}.f"] = v, f
        parts.append(dict(name=name, wheel=wheel, rgb=rgb))
    line = model.Line(track, "track")
    arrays["line"] = line.p[::10]
    params = json.loads((assets / "params.json").read_text())
    header = dict(meshes=meshes, parts=parts, hubs=params["wheel"], length=line.length, width=line.width,
                  lidar=params["sensors"]["lidar2d"], max_delta=params["max_delta"])
    return pack(header, arrays)


def free_ports(host, count, first=None):
    """The first `count` free ports of 8890-8899 (or counting up from `first`)."""
    found = []
    for port in (range(first, first + 20) if first else PORTS):
        with socket.socket() as s:
            if sys.platform == "win32":      # there SO_REUSEADDR would also accept a port that another program is using
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
            except OSError:
                continue
        found.append(port)
        if len(found) == count:
            return found
    raise SystemExit(f"no free port for {host}: close another viewer or give --port")


def serve_http(host, port, pages):
    """Serve the files in web/ and the extra pages {path: bytes or function() -> bytes} in a background thread."""
    types = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".json": "application/json", ".png": "image/png", ".bin": "application/octet-stream"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            path = "/index.html" if path == "/" else path
            if path in pages:
                body = pages[path]() if callable(pages[path]) else pages[path]
            elif (WEB / path[1:]).parent == WEB and (WEB / path[1:]).is_file():
                body = (WEB / path[1:]).read_bytes()
            else:
                self.send_error(404)
                return
            zipped = "gzip" in self.headers.get("Accept-Encoding", "") and len(body) > 2000 and not path.endswith(".png")
            if zipped:
                body = gzip.compress(body, 4)
            self.send_response(200)
            self.send_header("Content-Type", types.get(Path(path).suffix, "application/octet-stream"))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if zipped:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        allow_reuse_address = sys.platform != "win32"        # see free_ports

    server = Server((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def url(host, port):
    return f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}/"


def show(host, port, no_browser=False):
    """Open the page in the default browser. Only on Windows: a Linux computer is often used over SSH."""
    if sys.platform == "win32" and not no_browser:
        webbrowser.open(url(host, port))
