"""Live web viewer: watch a run in any browser (three.js / WebGL, any GPU vendor).

    from ur_mujoco import RaceEnv
    from ur_mujoco.viewer import Viewer
    env = RaceEnv("hall_oval_v1", hall=True)
    viewer = Viewer(env)                      # prints http://127.0.0.1:8765
    obs, *_ = env.reset()
    while True:
        obs, *_ = env.step(action)
        viewer.update(obs)                    # cheap: keeps the newest state, the browser gets it at ``rate_hz``

Or ``ur-mujoco view`` (a demo race at real time). One port serves the page, the scene (track, ducts, hall and car
meshes) and a WebSocket with the cars' poses, wheel angles and the ego scan. If the env has a camera, the image the
agent gets (MuJoCo's render, unchanged) is sent too, as JPEG at most at the camera rate, and shown small in a corner,
so what a person sees (the browser's own drawing) is not mistaken for what the agent sees. The browser does all the drawing, so the
simulation step does not get slower. It listens on 127.0.0.1 only unless ``host="0.0.0.0"`` is given.
Needs ``pip install "ur-mujoco[view]"`` (websockets).
"""
from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import threading
import time

import numpy as np

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _r(a, nd=4):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def scene_of(env) -> dict:
    """Everything static the browser needs, in the track frame (x, y on the floor, z up, metres)."""
    from ..world.car_visual import WHEELS
    from ..world.duct_visual import CLOTH_RGB, HOOP_RGB, hoops, tube
    from ..world.mjcf import (BASE_LINK_HEIGHT, CAR_HEIGHT, CAR_LENGTH, CAR_REAR_OVERHANG, CAR_WIDTH, DETECTION_BOX_CENTRE,
                              DETECTION_BOX_SIZE)

    t = env.track
    sc = {"name": t.name, "num_cars": env.num_agents, "bounds": list(t.bounds(1.0)), "wall_height": t.wall_height,
          "boxes": _r(t.boxes), "centerline": _r(t.centerline) if t.centerline is not None else None, "ducts": [],
          "duct": {"cloth": CLOTH_RGB, "hoop": HOOP_RGB, "texture": "/data/textures/duct_weave.png"},
          "car_box": {"length": CAR_LENGTH, "width": CAR_WIDTH, "height": CAR_HEIGHT, "rear": CAR_REAR_OVERHANG,
                      "detection_box": {"centre": list(DETECTION_BOX_CENTRE), "size": list(DETECTION_BOX_SIZE)}},
          "base_link_height": BASE_LINK_HEIGHT, "hall": None, "car": None, "lidar": None}
    for pts, closed in t.duct_runs or []:
        v, f, uv = tube(pts, closed, t.duct_diameter)
        hv, hf = hoops(pts, closed, t.duct_diameter)
        sc["ducts"].append({"v": _r(v.reshape(-1)), "f": f.reshape(-1).tolist(), "uv": _r(uv.reshape(-1), 3),
                            "hv": _r(hv.reshape(-1)), "hf": hf.reshape(-1).tolist()})
    if env.hall is not None:
        h = env.hall
        sc["hall"] = {"name": h.name, "pose": list(h.body_pose()),
                      "materials": {k: {"rgba": m["rgba"], "texture": f"/assets/{h.name}/{m['texture']}" if m.get("texture") else None}
                                    for k, m in h.meta["materials"].items()},
                      "meshes": [{"url": f"/assets/{h.name}/{m['file']}", "material": m["material"]} for m in h.meta["meshes"]]}
    if env.car_visual is not None:
        c = env.car_visual
        name = os.path.basename(c.path)
        mats = {k: dict(m, texture=f"/assets/{name}/{m['texture']}" if m.get("texture") else None) for k, m in c.meta["materials"].items()}
        sc["car"] = {"materials": mats, "wheels": list(WHEELS),
                     "parts": [{"part": p["part"], "url": f"/assets/{name}/{p['file']}", "material": p["material"], "centre": p["centre"]}
                               for p in c.meta["parts"]]}
    if env.lidar is not None:
        sp = env.lidar.spec
        sc["lidar"] = {"name": sp.name, "mount": list(sp.mount), "range_max": sp.range_max}
    if env.camera is not None:
        cs = env.camera
        sc["camera"] = {"name": cs.name, "width": cs.width, "height": cs.height, "rate_hz": cs.rate_hz}
    else:
        sc["camera"] = None
    return sc


def state_of(env, obs, scan_every: int = 2) -> dict:
    """The moving part, sent ``rate_hz`` times a second."""
    x, y, yaw = env.base_pose()
    s = env.state
    st = {"t": round(float(obs["time"]), 3), "ego": int(obs["ego_idx"]),
          "cars": [{"x": round(float(x[k]), 4), "y": round(float(y[k]), 4), "yaw": round(float(yaw[k]), 4),
                    "steer": round(float(s["delta"][k]), 4), "spin": round(float(env._spin[k]) % (2 * np.pi), 4),
                    "v": round(float(s["vx"][k]), 3), "lap": int(obs["lap_counts"][k]), "hit": bool(obs["collisions"][k])}
                   for k in range(env.num_agents)],
          "scan": None}
    if env.lidar is not None and np.size(obs["scans"]):
        e, sp = st["ego"], env.lidar.spec
        r = obs["scans"][e][::scan_every]
        a = yaw[e] + sp.angles()[::scan_every]
        ok = np.isfinite(r) & (r < sp.range_max)
        lx = x[e] + np.cos(yaw[e]) * sp.mount[0] - np.sin(yaw[e]) * sp.mount[1]
        ly = y[e] + np.sin(yaw[e]) * sp.mount[0] + np.cos(yaw[e]) * sp.mount[1]
        st["scan"] = _r(np.stack([lx + r[ok] * np.cos(a[ok]), ly + r[ok] * np.sin(a[ok])], -1).reshape(-1), 3)
    return st


def _jpeg(rgb, quality: int = 80) -> bytes:
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


class Viewer:
    def __init__(self, env, host: str = "127.0.0.1", port: int = 8765, rate_hz: float = 30.0, quiet: bool = False):
        try:
            import websockets  # noqa: F401
        except ImportError as e:
            raise ImportError('the viewer needs websockets: pip install "ur-mujoco[view]"') from e
        self.env, self.host, self.port, self.rate_hz = env, host, port, rate_hz
        self._scene = json.dumps(scene_of(env)).encode()
        self._state = None
        self._image = None                                  # (time, RGB array) of the newest ego camera image
        self._roots = {}
        from ..world.hall import assets_root
        for obj in (env.hall, env.car_visual):
            if obj is not None:
                self._roots[os.path.basename(obj.path)] = obj.path
        self._ready = threading.Event()
        self._loop = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("the viewer did not start")
        if self._error:
            raise self._error
        if not quiet:
            print(f"ur-mujoco viewer: http://{'127.0.0.1' if host in ('127.0.0.1', 'localhost') else host}:{self.port}", flush=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}" if self.host in ("127.0.0.1", "localhost", "0.0.0.0") else f"http://{self.host}:{self.port}"

    def update(self, obs) -> None:
        self._state = state_of(self.env, obs)
        imgs = obs.get("images")
        if imgs is not None and (self._image is None or self._image[0] != obs["image_time"]):
            self._image = (obs["image_time"], imgs[int(obs["ego_idx"])])     # encoded in the server thread

    def close(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(5)

    # ------------------------------------------------------------------ server
    def _file(self, path: str):
        """(bytes, content type) for a URL path, or None. Only files under the static folder, the package's data
        textures and the loaded hall / car folders are served."""
        path = path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            full = os.path.join(STATIC, "index.html")
        elif path == "/scene.json":
            return self._scene, "application/json"
        else:
            parts = path.lstrip("/").split("/")
            if ".." in parts or any(p.startswith(".") for p in parts) or len(parts) < 2:
                return None
            if parts[0] == "static":
                base, rest = STATIC, parts[1:]
            elif parts[0] == "data" and parts[1] == "textures":
                base, rest = os.path.join(DATA, "textures"), parts[2:]
            elif parts[0] == "assets" and parts[1] in self._roots:
                base, rest = self._roots[parts[1]], parts[2:]
            else:
                return None
            full = os.path.join(base, *rest)
            if not os.path.realpath(full).startswith(os.path.realpath(base) + os.sep):
                return None
        if not os.path.isfile(full):
            return None
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if full.endswith(".js"):
            ctype = "text/javascript"
        with open(full, "rb") as f:
            return f.read(), ctype

    def _run(self):
        self._error = None
        try:
            asyncio.run(self._main())
        except Exception as e:  # noqa: BLE001
            self._error = e
            self._ready.set()

    async def _main(self):
        from websockets.asyncio.server import broadcast, serve
        from websockets.datastructures import Headers
        from websockets.http11 import Response

        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        clients = set()

        def process_request(connection, request):
            if request.path == "/ws":
                return None
            got = self._file(request.path)
            if got is None:
                return connection.respond(404, "not found\n")
            body, ctype = got
            return Response(200, "OK", Headers([("Content-Type", ctype), ("Content-Length", str(len(body))),
                                                ("Cache-Control", "no-cache")]), body)

        async def handler(ws):
            clients.add(ws)
            try:
                await ws.wait_closed()
            finally:
                clients.discard(ws)

        server = None
        for port in range(self.port, self.port + 20):    # the next free port if this one is taken
            try:
                server = await serve(handler, self.host, port, process_request=process_request, max_size=2 ** 16)
                break
            except OSError:
                continue
        if server is None:
            raise OSError(f"no free port in {self.port}..{self.port + 19}")
        async with server:
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            last, last_img = None, None
            due = time.perf_counter()
            while not self._stop.is_set():
                st = self._state
                if st is not None and st is not last and clients:
                    broadcast(clients, json.dumps(st))
                    last = st
                img = self._image
                if img is not None and img is not last_img and clients:
                    broadcast(clients, _jpeg(img[1]))       # binary frame: the agent's camera image
                    last_img = img
                # wait until the next due time, not for a fixed time: asyncio's clock has 16 ms steps on Windows before Python 3.13
                due = max(due + 1.0 / self.rate_hz, time.perf_counter() - 0.1)
                try:
                    await asyncio.wait_for(self._stop.wait(), max(due - time.perf_counter(), 1e-3))
                except asyncio.TimeoutError:
                    pass
