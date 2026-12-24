"""What the car feels: IMU and wheel speeds, averaged over one control step (exact to integrate at the control rate).
    imu     (N,6)  specific force x y z [m/s2], rotation rate x y z [rad/s], car frame at the car origin
    wheels  (N,4)  wheel speed fl fr rl rr [m/s], radius times spin rate (slip included)"""
import warp as wp


@wp.kernel
def motion(dt: float, seed: int, radius: wp.vec4, sig: wp.array[float], tick: wp.array[int], done: wp.array[int], episode: wp.array[int], qpos: wp.array2d[float], qvel: wp.array2d[float], vis: wp.array2d[float],
           q0: wp.array2d[float], v0: wp.array2d[float], s0: wp.array2d[float], imu: wp.array2d[float], wheels: wp.array2d[float]):
    """sig: accel noise, accel bias, gyro noise, gyro bias, wheel noise, wheel scale error."""
    w = wp.tid(); q = wp.quat(qpos[w, 4], qpos[w, 5], qpos[w, 6], qpos[w, 3]); v = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2]); a = wp.vec3(0.0); g = wp.vec3(0.0); fresh = done[w] > 0
    if fresh: episode[w] = episode[w] + 1
    else:
        p = wp.quat(q0[w, 1], q0[w, 2], q0[w, 3], q0[w, 0]); r = wp.quat_inverse(p) * q
        if r[3] < 0.0: r = -r
        u = wp.vec3(r[0], r[1], r[2]); s = wp.length(u); k = float(2.0)
        if s > 1.0e-6: k = 2.0 * wp.atan2(s, r[3]) / s
        g = u * (k / dt); a = (v - wp.vec3(v0[w, 0], v0[w, 1], v0[w, 2])) / dt
    # mean attitude of the step, so that a car standing on a slope reads gravity exactly and a turning car the mean force
    m = q
    if not fresh: m = wp.normalize(q + wp.quat(q0[w, 1], q0[w, 2], q0[w, 3], q0[w, 0]) * wp.sign(wp.dot(q, wp.quat(q0[w, 1], q0[w, 2], q0[w, 3], q0[w, 0]))))
    f = wp.quat_rotate_inv(m, a + wp.vec3(0.0, 0.0, 9.81)); e = wp.rand_init(seed + 31 * episode[w], w); s1 = wp.rand_init(seed + 7919 * tick[0] + 1, w)
    for i in range(3): imu[w, i] = f[i] + sig[1] * wp.randn(e) + sig[0] * wp.randn(s1)
    for i in range(3): imu[w, 3 + i] = g[i] + sig[3] * wp.randn(e) + sig[2] * wp.randn(s1)
    scale = 1.0 + sig[5] * wp.randn(e)
    for i in range(4):
        x = float(0.0)
        if not fresh: x = (vis[w, 6 + i] - s0[w, i]) / dt * radius[i]
        wheels[w, i] = x * scale
        if x != 0.0: wheels[w, i] = wheels[w, i] + sig[4] * wp.randn(s1)
        s0[w, i] = vis[w, 6 + i]
    for i in range(4): q0[w, i] = qpos[w, 3 + i]
    for i in range(3): v0[w, i] = qvel[w, i]
