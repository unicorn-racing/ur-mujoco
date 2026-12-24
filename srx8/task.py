"""Racing task as one Warp kernel: progress on the centre line, reward, end of episode, reset. Runs on the device of the physics (cuda or cpu)."""
import numpy as np
import warp as wp
import race


@wp.struct
class Track:
    p: wp.array[wp.vec3]; yaw: wp.array[float]; pose: wp.array2d[float]   # start pose (qpos) for every point
    lo: wp.array[int]; ln: wp.array[int]                                  # first point and number of points of the loop each point belongs to
    half: wp.array[float]                                                  # half road width at every point
    n: int; ds: float; max_steps: int; closed: int; seed: int; random_start: int; keep: int


@wp.kernel
def task(T: Track, qpos: wp.array2d[float], qvel: wp.array2d[float], idx: wp.array[int], age: wp.array[int], rng: wp.array[int],
         rew: wp.array[float], done: wp.array[int], state: wp.array2d[float], new_pose: wp.array2d[float], cmd: wp.array2d[float], last: wp.array[int], prog: wp.array[float]):
    """done: 0 running, 1 off the road / flipped, 2 time limit, 3 race ended by another car. prog: metres along the track since the start. state: vx vy yaw_rate lateral heading_error steer_cmd speed_cmd."""
    w = wp.tid(); p = wp.vec3(qpos[w, 0], qpos[w, 1], qpos[w, 2]); q = wp.quat(qpos[w, 4], qpos[w, 5], qpos[w, 6], qpos[w, 3])
    best = float(1.0e9); j = idx[w]
    for k in range(-10, 60):
        i = idx[w] + k
        if T.closed == 1: i = race.wrap(i, T.lo[idx[w]], T.ln[idx[w]])
        else: i = wp.clamp(i, 0, T.n - 1)
        r = T.p[i] - p; c = wp.dot(r, r)
        if c < best: best = c; j = i
    adv = j - idx[w]; m = T.ln[idx[w]]
    if adv > m / 2: adv -= m
    if adv < -m / 2: adv += m
    y = T.yaw[j]; r = p - T.p[j]; lat = -wp.sin(y) * r[0] + wp.cos(y) * r[1]
    fwd = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0)); up = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    head = wp.atan2(fwd[1] * wp.cos(y) - fwd[0] * wp.sin(y), fwd[0] * wp.cos(y) + fwd[1] * wp.sin(y))
    v = wp.quat_rotate_inv(q, wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2])); a = age[w] + 1; e = int(0)
    if a >= T.max_steps: e = 2
    if wp.abs(lat) > T.half[j] or wp.abs(r[2]) > 0.3 or up[2] < 0.5 or not wp.isfinite(p[0]): e = 1
    if T.closed == 0 and j >= T.n - 1: e = 2
    rew[w] = float(adv) * T.ds - 0.02 * wp.abs(lat)
    if e == 1: rew[w] = -1.0
    done[w] = e
    state[w, 0] = v[0]; state[w, 1] = v[1]; state[w, 2] = qvel[w, 5]; state[w, 3] = lat; state[w, 4] = head; state[w, 5] = cmd[w, 0]; state[w, 6] = cmd[w, 1]
    last[w] = j; prog[w] = prog[w] + float(adv) * T.ds
    if e > 0:
        if not (e == 1 and T.keep == 1):
            a = 0; prog[w] = 0.0
        s = wp.rand_init(T.seed + rng[w], w); rng[w] = rng[w] + 1
        if T.random_start == 1: j = wp.min(int(wp.randf(s) * float(T.n)), T.n - 1)
        else: j = 0
        for i in range(7): new_pose[w, i] = T.pose[j, i]
        for i in range(7): state[w, i] = 0.0
    idx[w] = j; age[w] = a


class Task:
    def __init__(self, line, com, n, device, max_steps=400, half=None, seed=0, random_start=True, race_cars=1, on_exit="restart", gap=.8, side=.2):
        """race_cars K: cars w // K drive in one race. on_exit "restart": new start (the whole race), "put_back": the car goes back to the centre line, standing."""
        T = self.T = Track(); f = np.float32; a = lambda x, t=float: wp.array(np.ascontiguousarray(x), dtype=t, device=device)
        T.p = a(line.p.astype(f), wp.vec3); T.yaw = a(line.yaw.astype(f)); self.poses = np.stack([line.pose(i, com) for i in range(line.n)]).astype(f); T.pose = a(self.poses); T.lo, T.ln = a(line.lo, int), a(line.ln, int)
        T.half = a(np.full(line.n, half) if half else line.half)
        T.n, T.ds, T.max_steps, T.closed, T.seed, T.random_start = line.n, line.ds, max_steps, int(line.track), seed, int(random_start)
        T.keep = int(on_exit == "put_back"); self.K, self.gap, self.side = race_cars, gap, side
        self.n, self.device, self.line = n, device, line; z = lambda *s, dtype=float: wp.zeros(s, dtype=dtype, device=device)
        self.idx, self.age, self.rng, self.done = (z(n, dtype=int) for _ in range(4)); self.last = z(n, dtype=int); self.prog = z(n); self.over = z(n // race_cars, dtype=int); self.rng2 = z(n // race_cars, dtype=int); self.rew = z(n); self.state = z(n, 7); self.new_pose = z(n, 7)
    def start(self, idx):
        """idx: start point per car, or per race (n // K values: grid behind that point)."""
        idx = np.asarray(idx); y = np.zeros(self.n); self.prog.zero_()
        if self.K > 1 and len(idx) == self.n // self.K:
            row = np.tile(np.arange(self.K), len(idx)); j = np.repeat(idx, self.K); lo = self.line.lo[j]; idx = lo + (j - lo - np.round(row * self.gap / self.line.ds).astype(int)) % self.line.ln[j]; y = np.where(row % 2, -self.side, self.side); self.prog.assign(-row * np.float32(self.gap))
        self.idx.assign(np.asarray(idx, np.int32)); self.age.assign(np.random.default_rng(0).integers(0, max(1, self.T.max_steps // 2), self.n).astype(np.int32)); self.state.zero_(); self.done.zero_()
        if self.K > 1 or self.T.keep: self.age.zero_()
        P = self.poses[idx].copy(); q = P[:, 3:]; left = np.stack([2 * (q[:, 1] * q[:, 2] - q[:, 0] * q[:, 3]), 1 - 2 * (q[:, 1] ** 2 + q[:, 3] ** 2), 2 * (q[:, 2] * q[:, 3] + q[:, 0] * q[:, 1])], 1); P[:, :3] += y[:, None] * left
        return P
    def launch(self, qpos, qvel, cmd):
        wp.launch(task, self.n, [self.T, qpos, qvel, self.idx, self.age, self.rng, self.rew, self.done, self.state, self.new_pose, cmd, self.last, self.prog], device=self.device)
        T, K = self.T, self.K; on = lambda k, n, a: wp.launch(k, n, a, device=self.device)
        if T.keep: on(race.put_back, self.n, [K, T.lo, T.ln, T.ds, T.max_steps, qpos, T.pose, self.done, self.last, self.idx, self.age, self.prog, self.new_pose])
        if K > 1:
            on(race.race_over, self.n, [K, T.keep, self.done, self.over])
            on(race.race_grid, self.n, [K, T.seed, T.n, T.ds, self.gap, self.side, T.random_start, T.lo, T.ln, T.pose, self.over, self.rng2, self.done, self.idx, self.age, self.prog, self.state, self.new_pose])
            on(race.race_clear, self.n // K, [self.over, self.rng2])
