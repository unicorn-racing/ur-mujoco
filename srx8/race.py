"""Several cars in one race. World w belongs to race w // K, so physics, task and sensors keep one row per car.
    contact     push cars of the same race apart (spring, damper, friction between the body outlines), equal and opposite
    scan_cars   LiDAR rays against the bodies of the other cars
    walls       keep the body between solid walls on both road edges
    race_*      end of a race, starting grid, putting a car back on the road"""
import warp as wp
from car import column, rot

STIFF, DAMP, FRICTION = 20000.0, 120.0, 0.3                        # N/m, N s/m, -

# The 2D LiDAR looks 15 cm above the road and the car body is 11 cm high. As in real races, every rival carries a box that the LiDAR can see.
TARGET = ((.0, .0, .165), (.05, .09, .085))                        # centre, half size [m]: 10 x 18 cm, top at 25 cm


@wp.struct
class Body:
    c: wp.vec3; h: wp.vec3                                         # centre and half size of the body box in the car frame
    tc: wp.vec3; th: wp.vec3                                       # LiDAR target box on every rival


def body_box(m):
    g = m.geom("hull"); B = Body(); B.c = wp.vec3(*map(float, g.pos)); B.h = wp.vec3(*map(float, g.size)); B.tc = wp.vec3(*TARGET[0]); B.th = wp.vec3(*TARGET[1]); return B


@wp.func
def other(w: int, slot: int, K: int): return (w // K) * K + (w % K + slot) % K       # slot 0 = the car itself


@wp.func
def wrap(i: int, lo: int, ln: int): return lo + (i - lo + 4 * ln) % ln                   # stay on the loop that starts at lo and has ln points


@wp.func
def cross2(a: wp.vec2, b: wp.vec2): return a[0] * b[1] - a[1] * b[0]


@wp.func
def reach(x: wp.vec2, y: wp.vec2, h: wp.vec3, n: wp.vec2): return h[0] * wp.abs(wp.dot(x, n)) + h[1] * wp.abs(wp.dot(y, n))


@wp.kernel
def contact(B: Body, K: int, dt: float, b: int, xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat], xipos: wp.array2d[wp.vec3], qvel: wp.array2d[float],
            wrench: wp.array2d[wp.spatial_vector], hit: wp.array[float]):
    """Bodies as boxes seen from above. The pair is always computed in the same order, so both cars get exactly opposite forces."""
    w = wp.tid(); F = wp.vec3(0.0); M = wp.vec3(0.0)
    for s in range(1, K):
        o = other(w, s, K); i = wp.min(w, o); j = wp.max(w, o); sign = 1.0
        if w == j: sign = -1.0
        Ri = rot(xquat[i, b]); Rj = rot(xquat[j, b]); ci = xpos[i, b] + Ri @ B.c; cj = xpos[j, b] + Rj @ B.c
        if wp.abs(ci[2] - cj[2]) > 2.5 * B.h[2]: continue                            # one car on the bridge, one below
        d = wp.vec2(cj[0] - ci[0], cj[1] - ci[1])
        if wp.length(d) > 2.0 * wp.sqrt(B.h[0] * B.h[0] + B.h[1] * B.h[1]): continue
        xi = wp.normalize(wp.vec2(Ri[0, 0], Ri[1, 0])); yi = wp.vec2(-xi[1], xi[0]); xj = wp.normalize(wp.vec2(Rj[0, 0], Rj[1, 0])); yj = wp.vec2(-xj[1], xj[0])
        pen = float(1.0e9); n = wp.vec2(0.0)                                         # separating axis with the smallest overlap, from i to j
        for a in range(4):
            u = xi
            if a == 1: u = yi
            if a == 2: u = xj
            if a == 3: u = yj
            g = wp.dot(d, u); q = reach(xi, yi, B.h, u) + reach(xj, yj, B.h, u) - wp.abs(g)
            if q < pen:
                pen = q; n = u
                if g < 0.0: n = -u
        if pen <= 0.0: continue
        p = wp.vec2(0.0); c = float(0.0); pi = wp.vec2(ci[0], ci[1]); pj = wp.vec2(cj[0], cj[1])       # contact point: corners that lie inside the other box
        for a in range(4):
            sx = 1.0; sy = 1.0
            if a == 1 or a == 2: sx = -1.0
            if a >= 2: sy = -1.0
            v = pi + sx * B.h[0] * xi + sy * B.h[1] * yi; r = v - pj
            if wp.abs(wp.dot(r, xj)) <= B.h[0] and wp.abs(wp.dot(r, yj)) <= B.h[1]:
                p += v; c += 1.0
            v = pj + sx * B.h[0] * xj + sy * B.h[1] * yj; r = v - pi
            if wp.abs(wp.dot(r, xi)) <= B.h[0] and wp.abs(wp.dot(r, yi)) <= B.h[1]:
                p += v; c += 1.0
        if c > 0.0: p = p / c
        else: p = 0.5 * (pi + pj)
        oi = Ri @ wp.vec3(qvel[i, 3], qvel[i, 4], qvel[i, 5]); oj = Rj @ wp.vec3(qvel[j, 3], qvel[j, 4], qvel[j, 5])
        ri = p - wp.vec2(xpos[i, b][0], xpos[i, b][1]); rj = p - wp.vec2(xpos[j, b][0], xpos[j, b][1])
        rel = wp.vec2(qvel[i, 0] - oi[2] * ri[1] - qvel[j, 0] + oj[2] * rj[1], qvel[i, 1] + oi[2] * ri[0] - qvel[j, 1] - oj[2] * rj[0])
        t = wp.vec2(-n[1], n[0]); fn = wp.max(STIFF * pen + DAMP * wp.dot(rel, n), 0.0); ft = FRICTION * fn * wp.tanh(wp.dot(rel, t) / 0.1)
        f = -sign * (fn * n + ft * t); arm = p - wp.vec2(xipos[w, b][0], xipos[w, b][1])
        F += wp.vec3(f[0], f[1], 0.0); M += wp.vec3(0.0, 0.0, cross2(arm, f)); hit[w] = hit[w] + fn * dt
    wrench[w, b] = wrench[w, b] + wp.spatial_vector(F, M)


@wp.kernel
def walls(B: Body, p: wp.array[wp.vec3], yaw: wp.array[float], lo: wp.array[int], ln: wp.array[int], half: wp.array[float], idx: wp.array[int], dt: float, b: int, xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat],
          xipos: wp.array2d[wp.vec3], qvel: wp.array2d[float], wrench: wp.array2d[wp.spatial_vector], hit: wp.array[float]):
    """Solid walls (closed track): every corner of the body box that is beyond the road edge is pushed back, with friction along the wall. idx: last known point of the centre line."""
    w = wp.tid(); R = rot(xquat[w, b]); om = R @ wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5]); F = wp.vec3(0.0); M = wp.vec3(0.0)
    for a in range(4):
        sx = B.h[0]; sy = B.h[1]
        if a == 1 or a == 2: sx = -sx
        if a >= 2: sy = -sy
        r = R @ (B.c + wp.vec3(sx, sy, 0.0)); c = xpos[w, b] + r; best = float(1.0e9); j = int(0)
        for k in range(-25, 60):
            i = wrap(idx[w] + k, lo[idx[w]], ln[idx[w]]); e = p[i] - c; q = wp.dot(e, e)
            if q < best: best = q; j = i
        left = wp.vec3(-wp.sin(yaw[j]), wp.cos(yaw[j]), 0.0); e = c - p[j]; lat = wp.dot(e, left); pen = wp.abs(lat) - half[j]
        if pen <= 0.0 or wp.abs(e[2]) > 0.35 or pen > 0.3: continue
        inward = left
        if lat > 0.0: inward = -left
        v = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2]) + wp.cross(om, r); along = wp.vec3(wp.cos(yaw[j]), wp.sin(yaw[j]), 0.0)
        fn = wp.max(STIFF * pen - DAMP * wp.dot(v, inward), 0.0); f = fn * inward - FRICTION * fn * wp.tanh(wp.dot(v, along) / 0.1) * along
        arm = c - xipos[w, b]; F += f; M += wp.vec3(0.0, 0.0, arm[0] * f[1] - arm[1] * f[0]); hit[w] = hit[w] + fn * dt
    wrench[w, b] = wrench[w, b] + wp.spatial_vector(F, M)


@wp.func
def ray_box(a: wp.vec3, u: wp.vec3, h: wp.vec3, far: float):
    t0 = float(0.0); t1 = float(far)
    for k in range(3):
        if wp.abs(u[k]) < 1.0e-9:
            if wp.abs(a[k]) > h[k]: t1 = -1.0
            continue
        x = (-h[k] - a[k]) / u[k]; y = (h[k] - a[k]) / u[k]; t0 = wp.max(t0, wp.min(x, y)); t1 = wp.min(t1, wp.max(x, y))
    if t0 <= t1: return t0
    return far


@wp.kernel
def scan_cars(B: Body, K: int, qpos: wp.array2d[float], origin: wp.vec3, beam: wp.array[wp.vec3], far: float, d: wp.array2d[float]):
    """Shorten the rays that meet the body of another car of the same race."""
    w, i = wp.tid(); q = wp.quat(qpos[w, 4], qpos[w, 5], qpos[w, 6], qpos[w, 3]); p = wp.vec3(qpos[w, 0], qpos[w, 1], qpos[w, 2]) + wp.quat_rotate(q, origin); v = wp.quat_rotate(q, beam[i])
    for s in range(1, K):
        o = other(w, s, K); Q = wp.quat(qpos[o, 4], qpos[o, 5], qpos[o, 6], qpos[o, 3]); a = wp.quat_rotate_inv(Q, p - wp.vec3(qpos[o, 0], qpos[o, 1], qpos[o, 2])); u = wp.quat_rotate_inv(Q, v)
        t = wp.min(ray_box(a - B.c, u, B.h, far), ray_box(a - B.tc, u, B.th, far))
        if t < far and (d[w, i] < 0.0 or t < d[w, i]): d[w, i] = t


@wp.kernel
def race_over(K: int, keep: int, done: wp.array[int], over: wp.array[int]):
    w = wp.tid()
    if done[w] == 2 or (done[w] == 1 and keep == 0): wp.atomic_max(over, w // K, 1)


@wp.func
def shift(pose: wp.array2d[float], i: int, y: float, out: wp.array2d[float], w: int):
    """Start pose number i, moved y metres to the left."""
    p = wp.vec3(pose[i, 0], pose[i, 1], pose[i, 2]) + column(rot(wp.quat(pose[i, 3], pose[i, 4], pose[i, 5], pose[i, 6])), 1) * y
    for a in range(3): out[w, a] = p[a]
    for a in range(3, 7): out[w, a] = pose[i, a]


@wp.kernel
def race_grid(K: int, seed: int, n: int, ds: float, gap: float, side: float, random_start: int, lo: wp.array[int], ln: wp.array[int], pose: wp.array2d[float], over: wp.array[int], rng: wp.array[int],
              done: wp.array[int], idx: wp.array[int], age: wp.array[int], prog: wp.array[float], state: wp.array2d[float], new_pose: wp.array2d[float]):
    """The race is over for everybody: new grid, two staggered columns, random order. done 3 = ended because of another car."""
    w = wp.tid(); g = w // K
    if over[g] == 0: return
    if done[w] == 0: done[w] = 3
    r = wp.rand_init(seed + 104729 * rng[g], g); j = int(0); turn = int(0)
    if random_start == 1:
        j = wp.min(int(wp.randf(r) * float(n)), n - 1); turn = wp.min(int(wp.randf(r) * float(K)), K - 1)
    row = (w % K + turn) % K; i = wrap(j - int(wp.round(float(row) * gap / ds)), lo[j], ln[j]); y = side
    if row % 2 == 1: y = -side
    shift(pose, i, y, new_pose, w); idx[w] = i; age[w] = 0; prog[w] = -float(row) * gap
    for a in range(7): state[w, a] = 0.0


@wp.kernel
def race_clear(over: wp.array[int], rng: wp.array[int]):
    g = wp.tid()
    if over[g] > 0: rng[g] = rng[g] + 1
    over[g] = 0


@wp.kernel
def put_back(K: int, lo: wp.array[int], ln: wp.array[int], ds: float, max_steps: int, qpos: wp.array2d[float], pose: wp.array2d[float], done: wp.array[int], last: wp.array[int], idx: wp.array[int], age: wp.array[int],
             prog: wp.array[float], new_pose: wp.array2d[float]):
    """A car that left the road goes back to the centre line where it left, further back while another car is within 0.8 m. Age and distance go on."""
    w = wp.tid()
    if done[w] != 1: return
    i = last[w]; back = int(0)
    for a in range(20):
        p = wp.vec3(pose[i, 0], pose[i, 1], pose[i, 2]); free = int(1)
        for s in range(1, K):
            o = other(w, s, K)
            if wp.length(p - wp.vec3(qpos[o, 0], qpos[o, 1], qpos[o, 2])) < 0.8: free = 0
        if free == 1: break
        k = int(wp.round(0.5 / ds)); i = wrap(i - k, lo[i], ln[i]); back += k
    for a in range(7): new_pose[w, a] = pose[i, a]
    idx[w] = i; prog[w] = prog[w] - float(back) * ds
