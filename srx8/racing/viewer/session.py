"""The real-time loop of live.py and drive.py: step the simulator at 20 Hz and send every step to the pages.

Messages (JSON over the websocket)
    server -> page   {"type": "frame", "t", "cars": [{"q", "vis", "speed", "steer", "command", "s", "lap", "lap_time", "laps", "clean",
                      "exits", "hits"}], "lidar": [m], "camera": base64 JPEG, "recording": seconds or null, "rtf", "message"}
    page -> server   {"type": "input", "steer": -1..1 (left is +), "throttle": -1..1, "brake": bool}
                     {"type": "ack", "n": number of the frame}   optional: then at most 3 frames are on the way
                     {"type": "limit", "speed": m/s}  {"type": "reset"}  {"type": "restart"}  {"type": "record", "on": bool}
"""
import base64
import io
import json
import signal
import threading
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp
from PIL import Image
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from racing import core
from racing.viewer import common


class Session:
    """race=True: car k belongs to driver k and the cars see and hit each other. race=False: the cars are ghosts.
    ahead: metres between the cars at the start, car 0 last (None = the usual grid of a race)."""

    def __init__(self, assets, drivers, names, *, race=False, track=None, scene=None, noise=True, res=(160, 96), friction=None, ahead=None):
        self.drivers, self.names = drivers, names
        n = len(drivers)
        K = n if race else 1
        self.sensors = tuple(dict.fromkeys(s for d in drivers for s in d.sensors))
        self.scene = scene or ("track_wall" if any(d.scene == "track_wall" for d in drivers) else "track")
        camera = dict(procs=1) if {"rgb", "depth"} & set(self.sensors) else {}
        # physics on the CPU: a few cars only, and single cars can be put back (reset key)
        # the camera worker processes must not get Ctrl+C themselves: they start while it is ignored (on Windows they do it themselves, see sensors.py)
        main = threading.current_thread() is threading.main_thread()
        before = signal.signal(signal.SIGINT, signal.SIG_IGN) if main else None
        self.env = core.Env(assets, n, physics="cpu", sensors=self.sensors, renderer="egl", res=res, scene=self.scene, noise=noise,
                            max_steps=10 ** 9, random_start=False, track=track, race=K, on_exit="put_back", solid_walls=True, threads=4, **camera)
        if main:
            signal.signal(signal.SIGINT, before)
        if friction is not None:
            self.env.set_friction(torch.full((n,), float(friction)))
        self.n, self.K, self.noise, self.dt = n, K, noise, self.env.dt
        for d in drivers:
            d.start(core.Sim(self.env, 1))
        # one start point per car (ghosts) or one for the whole grid (race)
        self.start_index = np.zeros(n // K, int)
        if race and ahead is not None:
            self.start_index = (np.arange(n) * round(ahead / self.env.line.ds)) % self.env.line.n
        self.stopped = False                # set True from another thread to end run()
        self.commands = []                  # messages from the pages, handled between two steps
        self.clients = 0
        self.latest = None                  # (number, JSON text) of the newest frame
        self.new_frame = threading.Condition()
        self.record = None                  # list of steps while recording
        self.out_folder = Path("recordings")
        self.message = ""
        for d in drivers:
            d.restart(torch.ones(1, dtype=torch.bool, device=self.env.torch_dev))
        self.restart()
        self.step()                         # first calls compile kernels: do them before the clock starts
        self.restart()

    # ---- the simulation
    def restart(self):
        """All cars back to the start, lap clocks cleared."""
        self.obs = self.env.reset(self.start_index.copy())
        self.k = 0
        self.cmd = torch.zeros(self.n, 2, device=self.env.torch_dev)
        self.fresh = [True] * self.n
        self.laps = [dict(line=core.ROLL, start=None, times=[], clean=[], dirty=False, exits=0, hits=0, touching=False, before=self.env.out["progress"][i].item()) for i in range(self.n)]

    def put_back(self, i):
        """Put car i on the centre line where it is now, standing still."""
        env = self.env
        pose = env.task.poses[int(env.out["idx"][i])]
        env.sim.reset(i, pose)
        env.sim.qpos[i], env.sim.qvel[i], env.sim.vis[i] = pose, 0, 0
        env._upload()
        done = np.zeros(self.n, np.int32)
        done[i] = 1
        env.done_dev.assign(done)           # tell the IMU that this car jumped
        env._motion()
        env.done_dev.zero_()
        env._sense()
        env._host_scan()
        self.obs = env._obs()
        self.fresh[i] = True

    def step(self, reset_car=None):
        """One control step: drivers -> simulator -> lap clock. Returns the frame for the pages."""
        env = self.env
        if reset_car is not None:
            self.put_back(reset_car)
        truth = core.truth(env) if any(d.truth for d in self.drivers) else {}
        seen = None
        for i, d in enumerate(self.drivers):
            if self.fresh[i]:
                d.restart(torch.ones(1, dtype=torch.bool, device=env.torch_dev))
            o = {s: self.obs[s][i:i + 1] for s in d.sensors}
            if d.truth:
                o.update({a: b[i:i + 1] for a, b in truth.items()})
            o.update(cmd=self.cmd[i:i + 1].clone(), time=self.k * self.dt)
            if i == 0:
                seen = {s: self.obs[s][0:1].cpu().numpy().copy() for s in d.sensors}
            a = d.act(o).to(env.torch_dev).float()
            if not torch.isfinite(a).all():
                raise ValueError(f"driver {self.names[i]} returned NaN or infinity")
            self.cmd[i] = a[0]
        self.obs, _, done = env.step(self.cmd)
        done = done.cpu().numpy().copy()
        if reset_car is not None:
            done[reset_car] = 1             # a reset by hand counts like leaving the road
        self.fresh = [d > 0 for d in done]
        self.k += 1
        self._count_laps(done)
        if self.record is not None:
            self._keep(seen, done)
        return self.frame()

    def _count_laps(self, done):
        progress, hit = self.env.out["progress"].cpu().numpy(), (wp.to_torch(self.env.hit) + wp.to_torch(self.env.wall)).cpu().numpy()
        wall = wp.to_torch(self.env.wall).cpu().numpy()
        for i, c in enumerate(self.laps):
            p = float(progress[i])
            if done[i] == 1:
                c["exits"] += 1
                c["dirty"] = True
            c["hits"] += bool(hit[i] > 0.05) and not c["touching"]
            c["touching"] = bool(hit[i] > 0.05)
            c["dirty"] |= bool(wall[i] > 0.05)                     # a lap with a wall hit does not count
            if p >= c["line"]:              # crossed the lap line for the first time
                t = (self.k - 1 + (c["line"] - c["before"]) / max(p - c["before"], 1e-6)) * self.dt
                if c["start"] is not None:
                    c["times"].append(round(t - c["start"], 3))
                    c["clean"].append(not c["dirty"])
                c["start"], c["dirty"] = t, False
                c["line"] += self.env.line.length
            c["before"] = p

    def frame(self):
        env = self.env
        q, vis = wp.to_torch(env.qpos).cpu().numpy(), wp.to_torch(env.vis).cpu().numpy()
        state, idx = env.out["state"].cpu().numpy(), env.out["idx"].cpu().numpy()
        t = self.k * self.dt
        cars = []
        for i, c in enumerate(self.laps):
            cars.append(dict(q=np.round(q[i].astype(float), 4).tolist(), vis=np.round(vis[i].astype(float), 3).tolist(),
                             speed=round(float(state[i, 0]), 3), steer=round(float(self.cmd[i, 0]), 3), command=round(float(self.cmd[i, 1]), 3),
                             s=round(float(idx[i]) * env.line.ds, 2), lap=len(c["times"]) + 1,
                             lap_time=None if c["start"] is None else round(t - c["start"], 2),
                             laps=c["times"], clean=c["clean"], exits=c["exits"], hits=c["hits"], reset=bool(self.fresh[i])))
        out = dict(type="frame", t=round(t, 3), cars=cars, recording=None if self.record is None else round(len(self.record) * self.dt, 2), message=self.message)
        if "lidar2d" in self.obs:
            out["lidar"] = np.round(self.obs["lidar2d"][0].cpu().numpy().astype(float), 2).tolist()
        if "rgb" in self.obs:
            picture = io.BytesIO()
            Image.fromarray(self.obs["rgb"][0].cpu().numpy()[:, :, 2::-1].copy()).save(picture, "JPEG", quality=80)
            out["camera"] = base64.b64encode(picture.getvalue()).decode()
        return out

    # ---- recording: a normal log, readable by replay.py
    def set_recording(self, on):
        if on and self.record is None:
            self.record = []
            self.record_offset = self.env.out["progress"].cpu().numpy().copy()
            self.message = "recording"
        elif not on and self.record is not None:
            steps, self.record = self.record, None
            if steps:
                self.message = f"saved {self.save(steps)}"
                print(self.message, flush=True)

    def _keep(self, seen, done):
        env = self.env
        row = dict(progress=env.out["progress"].cpu().numpy() - self.record_offset, done=done, hit=wp.to_torch(env.hit).cpu().numpy(), wall=wp.to_torch(env.wall).cpu().numpy(),
                   qpos=wp.to_torch(env.qpos).cpu().numpy(), vis=wp.to_torch(env.vis).cpu().numpy(), cmd=self.cmd.cpu().numpy(), state=env.out["state"].cpu().numpy())
        row.update({f"obs_{s}": v for s, v in seen.items()})
        self.record.append({k: np.array(v) for k, v in row.items()})

    def save(self, steps):
        """log[k]: obs_<sensor>[k] is what car 0 saw when it chose cmd[k]; qpos, state ... are after that step."""
        log = {k: np.stack([s[k] for s in steps]) for k in steps[0]}
        K = self.n                          # one driver per car
        meta = dict(dt=self.dt, length=self.env.line.length, K=K, assets=str(self.env.folder.resolve()), track=str(self.env.track.resolve()), scene=self.scene,
                    noise=bool(self.noise), seconds=round(len(steps) * self.dt, 2), truth=[d.truth for d in self.drivers], sensors=[list(d.sensors) for d in self.drivers], physics="cpu")
        path = self.out_folder / time.strftime("drive_%Y%m%d_%H%M%S.npz")
        number = 2
        while path.exists():
            path = self.out_folder / time.strftime(f"drive_%Y%m%d_%H%M%S_{number}.npz")
            number += 1
        return core.Result(self.names, meta, log, [0.0] * K).save(path).resolve()

    # ---- talking to the pages
    def _client(self, ws):
        """One thread per page: send the newest frame (a slow page skips frames), receive commands."""
        self.clients += 1
        acked = [None]                      # newest frame number the page says it has handled

        def send():
            seen = -1
            try:
                while True:
                    with self.new_frame:
                        ready = self.new_frame.wait_for(lambda: self.latest and self.latest[0] != seen and (acked[0] is None or seen - acked[0] < 3), timeout=1)
                        latest = self.latest
                    if ready:
                        seen = latest[0]
                        ws.send(latest[1])
            except ConnectionClosed:
                pass

        threading.Thread(target=send, daemon=True).start()
        try:
            for text in ws:
                try:
                    message = json.loads(text)
                    if isinstance(message, dict) and message.get("type") == "ack":
                        acked[0] = int(message.get("n", 0))
                        with self.new_frame:
                            self.new_frame.notify_all()
                    elif isinstance(message, dict):
                        self.commands.append(message)
                except (TypeError, ValueError):
                    pass
        except ConnectionClosed:
            pass
        finally:
            self.clients -= 1
            self.commands.append(dict(type="gone"))

    def handle(self, message):
        """One command of a page. Returns the number of a car to put back, or None."""
        kind = message.get("type")
        human = self.drivers[0] if hasattr(self.drivers[0], "control") else None
        if kind == "record" and human:
            self.set_recording(bool(message.get("on")))
        elif kind == "restart":
            self.set_recording(False)
            self.restart()
        elif kind == "reset" and human:
            return 0
        elif human:
            human.control(message)
        return None

    def serve(self, host, port, extra_pages, mode, no_browser, **config):
        """Start the page and its websocket in background threads. Returns the function that stops them."""
        http_port, ws_port = common.free_ports(host, 2, port)
        env = self.env
        config = dict(mode=mode, ws_port=ws_port, dt=self.dt * getattr(self, "every", 1), names=self.names, truth=[d.truth for d in self.drivers], sensors=[list(d.sensors) for d in self.drivers], race=self.K > 1, **config)
        pages = {"/config.json": json.dumps(config).encode(),
                 "/scene.bin": lambda: common.scene_bytes(str(env.folder), str(env.track), self.scene),
                 "/deck.png": lambda: (env.track / "deck_tex.png").read_bytes(), **(extra_pages or {})}
        pages["/scene.bin"]()               # build the meshes now, not while the clock runs
        http = common.serve_http(host, http_port, pages)
        sockets = serve(self._client, host, ws_port, compression=None)
        threading.Thread(target=sockets.serve_forever, daemon=True).start()
        print(f"open {common.url(host, http_port)}   (websocket port {ws_port}, Ctrl+C to stop)", flush=True)
        common.show(host, http_port, no_browser)
        return lambda: (sockets.shutdown(), http.shutdown())

    def publish(self, frame, number):
        frame["n"] = number
        with self.new_frame:
            self.latest = (number, json.dumps(frame))
            self.new_frame.notify_all()

    def run(self, host, port=None, extra_pages=None, mode="live", no_browser=True):
        """Serve the page and step in real time until Ctrl+C."""
        stop = self.serve(host, port, extra_pages, mode, no_browser)
        next_time, number, spent = time.perf_counter(), 0, self.dt
        try:
            while not self.stopped:
                start = time.perf_counter()
                reset_car = None
                commands, self.commands = self.commands, []
                for message in commands:
                    try:
                        car = self.handle(message)
                    except (TypeError, ValueError) as error:
                        print("bad message:", message, error)
                        continue
                    reset_car = car if car is not None else reset_car
                if self.clients:
                    frame = self.step(reset_car)
                else:                       # nobody is watching: wait
                    frame = self.frame()
                frame["rtf"] = round(min(1.0, self.dt / max(spent, 1e-6)), 2)
                number += 1
                self.publish(frame, number)
                next_time += self.dt
                wait = next_time - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                else:
                    next_time = time.perf_counter()        # too slow: run as fast as possible
                spent = 0.9 * spent + 0.1 * (time.perf_counter() - start)
        except KeyboardInterrupt:
            pass
        finally:
            self.set_recording(False)
            stop()
            self.env.close()


class Watch(Session):
    """Shows an Env that another program steps (racing.ros.sim): the page can only look. Call update() after every step."""

    def __init__(self, env, names, scene, host="127.0.0.1", port=None, no_browser=True, hz=33):
        self.env, self.names, self.scene, self.n, self.K, self.dt = env, names, scene, len(names), len(names), env.dt
        self.drivers = [core.Driver() for _ in names]            # only for what the page shows about them
        self.commands, self.clients, self.latest, self.new_frame = [], 0, None, threading.Condition()
        self.record, self.message, self.number = None, "", 0
        self.every = max(1, round(1 / (hz * env.dt)))
        self.obs, self.cmd, self.k, self.fresh = {}, torch.zeros(self.n, 2), 0, [False] * self.n
        self.laps = [dict(line=core.ROLL, start=None, times=[], clean=[], dirty=False, exits=0, hits=0, touching=False, before=env.out["progress"][i].item()) for i in range(self.n)]
        self.stop = self.serve(host, port, None, "live", no_browser, watch=True)

    def wait(self, seconds):
        """Until a page is open, so that the start can be seen."""
        end = time.time() + seconds
        while not self.clients and time.time() < end:
            time.sleep(0.05)

    def update(self, obs, cmd, done):
        self.obs, self.cmd, self.k = obs, cmd, self.k + 1
        done = done.cpu().numpy()
        self.fresh = [bool(a or b > 0) for a, b in zip(self.fresh, done)]
        self._count_laps(done)
        self.commands.clear()
        if self.clients and self.k % self.every == 0:
            self.number += 1
            self.publish(dict(self.frame(), rtf=1.0), self.number)
            self.fresh = [False] * self.n
