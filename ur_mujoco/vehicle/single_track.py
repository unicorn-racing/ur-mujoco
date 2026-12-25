"""Single-track model of the UNICORN 1:10 car (SRX_R_1), identified on the real car. Pure numpy.

Ported unchanged (same equations, same discretisation) from sim-isaac `unicorn_sim/sim/single_track_model.py`
(commit 572782c, unchanged at c2caa53). `tests/test_equivalence.py` checks that both give the same trajectories to 1e-9.

    from ur_mujoco.vehicle import SingleTrackModel
    car = SingleTrackModel(condition="normal")              # bundled params/vehicle_params_v2.yaml
    s = car.init_state()                                    # at rest
    for k in range(1000):
        s = car.step(s, (cmd_erpm, servo), 0.01)            # the two VESC commands the real car receives
        # or: s = car.step(s, car.from_ackermann(speed_mps, steering_rad), 0.01)

`condition` is the tire set of the recording day:
    "normal"      the tires with the best grip                     (peak friction about 1.3)
    "slick"       slippery, but more grip than the taped tires     (about 0.6)
    "taped"       tires covered with paper tape, the most slippery (about 0.4; "unsuffixed" also works)

Inputs (`cmd`)
    cmd_erpm : motor speed command [ERPM], positive forward   (/vesc/commands/motor/speed)
    servo    : steering servo command [0..1]                   (/vesc/commands/servo/position)
    `from_ackermann(speed, steering_angle)` applies the gains of the car's vesc.yaml (3447.54 ERPM per m/s,
    servo = 0.5153 * angle + 0.41). Those gains are what the stack believes; the real car differs a little
    (see `ackermann_command_to_real` in the params file).

State (dict; every entry is a float or an array of shape (N,) for N cars in parallel)
    t                 time [s]
    x, y, yaw         pose of the CENTRE OF GRAVITY in the world frame [m, m, rad]
    vx, vy            velocity of the CG in the vehicle frame (x forward, y left) [m/s]
    r                 yaw rate [rad/s]
    a_lt              low-passed longitudinal acceleration used for the load transfer [m/s^2]
    a_lat             low-passed lateral acceleration used for the open-differential slip correction [m/s^2]
    syf_l, syr_l      lagged lateral slip of the front / rear axle (tire relaxation) [-]
    servo_f           servo command after delay, rate limit and first-order lag [0..1]
    delta             front steering angle [rad] (left positive)
    sp                ramped ERPM setpoint inside the speed controller [ERPM]
    integ             integrator of the speed controller [A]
    vw                wheel circumferential speed [m/s]  (ERPM = vw * erpm_per_mps[condition])
    cur               motor current as forward torque current [A]
    servo_buf, cmd_buf  command histories for the delays (most recent last), sampled every `internal_dt`

Frames. The state is at the CG in the vehicle frame. The real car's ground truth was the pose of its IMU, whose axes
are yawed by `eps` against the driving axis: `imu_velocity(state)` and `imu_pose(state)` give the model output in that
frame.

Call `step` with a constant `dt`. Internally the model advances with sub-steps of at most `internal_dt` (10 ms, RK4 for
the body, linearly-implicit Euler for the wheel speed because the wheel inertia is small against the tire stiffness).
The parameters were identified with a 10 ms step. dt = 10 ms or a multiple of it reproduces the fitted model exactly
(20 ms gives bit-identical results). Smaller steps are allowed but change the stiff controller / wheel loop a little:
in a launch-steer-brake test the wheel and vehicle speed differ by up to 0.08 m/s at dt = 5 ms and 0.13 m/s at 2.5 ms.
"""
import math
import os

import numpy as np

G = 9.80665
K_REF = 3172.0
PARAMS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params")
DEFAULT_PARAMS = os.path.join(PARAMS_DIR, "vehicle_params_v2.yaml")
# The parameter file keys the tire sets by the dataset's run-name suffix; "taped" is what the unsuffixed runs were.
CONDITION_ALIASES = {"taped": "unsuffixed", "tape": "unsuffixed", "paper_tape": "unsuffixed"}


def _mf(s, B, C, D, E):
    bs = B * s
    return D * np.sin(C * np.arctan(bs - E * (bs - np.arctan(bs))))


class SingleTrackModel:
    def __init__(self, params=None, condition="normal", internal_dt=0.01):
        """params: a params file path, a dict with the same content, or None for the bundled v2 file."""
        if params is None:
            params = DEFAULT_PARAMS
        if isinstance(params, (str, os.PathLike)):
            import yaml
            with open(params, encoding="utf-8") as f:
                params = yaml.safe_load(f)
        p = params["model"] if "model" in params else params
        condition = CONDITION_ALIASES.get(condition, condition)
        if condition not in p["tire"]["conditions"]:
            raise ValueError(f"unknown tire set {condition!r}: use one of {sorted(p['tire']['conditions'])} or 'taped'")
        self.p = p; self.condition = condition; self.h_int = float(internal_dt)
        g = p["geometry"]; self.L = g["wheelbase"]; self.lf = g["lf"]; self.lr = g["lr"]; self.h = g["h_cg"]; self.k2 = g["Iz_over_m"]
        self.tau_lt = g.get("tau_load_transfer", 0.05); self.cd = g.get("aero_drag_over_m", 0.0)
        i = p["imu"]; self.x_i = i["x_ahead_of_cg"]; self.y_i = i["y_left_of_cg"]; self.eps = i["axis_yaw"]
        s = p["steering"]
        self.s0 = s["servo_zero"][condition] if isinstance(s["servo_zero"], dict) else s["servo_zero"]
        self.sg = s["gain"]; self.sc3 = s.get("cubic", 0.0); self.tau_d = s["delay"]; self.tau_s = s["lag"]
        self.s_rate = s.get("rate_limit", None)                 # servo units / s (None = no rate limit)
        self.servo_min = s.get("servo_min", 0.0); self.servo_max = s.get("servo_max", 1.0)
        t = p["tire"]; tc = t["conditions"][condition]
        self.v_eps = t["v_eps"]; self.gamma = t["front_drive_coupling"]; self.linear_tire = t.get("type", "pacejka") == "linear"
        self.a0 = t.get("open_diff_a0", None)                   # m/s^2 (None = no correction)
        self.Bf, self.Cf, self.Df, self.Ef = (tc["front"][k] for k in "BCDE"); self.Br, self.Cr, self.Dr, self.Er = (tc["rear"][k] for k in "BCDE")
        self.kx = tc["kx"]; self.yawdrag = tc.get("yaw_drag", 0.0)
        self.sig_rel = tc.get("relaxation_length", None)        # m (None = no relaxation)
        self.kerpm = p["erpm_per_mps"][condition]
        d = p["drivetrain"]; self.d = d
        self.kr = self.kerpm / K_REF
        a = p.get("ackermann", {})
        self.speed_to_erpm_gain = a.get("speed_to_erpm_gain", 3447.54)
        self.steer_to_servo_gain = a.get("steering_angle_to_servo_gain", 0.5153); self.steer_to_servo_offset = a.get("steering_angle_to_servo_offset", 0.41)

    # ------------------------------------------------------------------ helpers
    def from_ackermann(self, speed, steering_angle):
        """What the car's low-level stack does with an Ackermann command (vesc.yaml)."""
        return self.speed_to_erpm_gain * speed, np.clip(self.steer_to_servo_gain * steering_angle + self.steer_to_servo_offset, 0.0, 1.0)

    def steer_map(self, servo_f):
        x = servo_f - self.s0
        return self.sg * x + self.sc3 * x ** 3

    def init_state(self, n=None, x=0.0, y=0.0, yaw=0.0, vx=0.0, vy=0.0, r=0.0, servo=None, erpm=None, t=0.0):
        """State at (x, y, yaw, vx, vy, r) with settled actuators. servo defaults to the straight-ahead value, erpm to vx."""
        f = (lambda v: np.full(n, float(v))) if n is not None else float
        servo = self.s0 if servo is None else servo
        vw = vx if erpm is None else erpm / self.kerpm
        nb = int(math.ceil(0.25 / self.h_int)) + 2
        mk = (lambda v: np.tile(np.full(n, float(v)), (nb, 1))) if n is not None else (lambda v: np.full(nb, float(v)))
        st = dict(t=float(t), x=f(x), y=f(y), yaw=f(yaw), vx=f(vx), vy=f(vy), r=f(r), a_lt=f(0.0), a_lat=f(0.0), servo_f=f(servo), delta=f(self.steer_map(servo)),
                  sp=f(vw * self.kerpm), integ=f(0.0), vw=f(vw), cur=f(0.0), servo_buf=mk(servo), cmd_buf=mk(vw * self.kerpm))
        syf, _, syr, _ = self._slips(st["vx"], st["vy"], st["r"], st["delta"], st["vw"])
        st["syf_l"] = syf; st["syr_l"] = syr            # relaxation states start at the kinematic slip
        return st

    def imu_velocity(self, s):
        """Velocity of the IMU point in the IMU-derived axes (what the dataset calls vx, vy)."""
        vxi = s["vx"] - s["r"] * self.y_i; vyi = s["vy"] + s["r"] * self.x_i
        ce, se = math.cos(self.eps), math.sin(self.eps)
        return vxi * ce + vyi * se, -vxi * se + vyi * ce

    def imu_pose(self, s):
        """World position of the IMU point and the heading of the IMU-derived axes."""
        c, si = np.cos(s["yaw"]), np.sin(s["yaw"])
        return s["x"] + c * self.x_i - si * self.y_i, s["y"] + si * self.x_i + c * self.y_i, s["yaw"] - self.eps

    def state_from_imu(self, s, vxm, vym, r):
        """Set vx, vy, r of the state from a measurement in the IMU frame (inverse of imu_velocity)."""
        ce, se = math.cos(self.eps), math.sin(self.eps)
        vxi = vxm * ce - vym * se; vyi = vxm * se + vym * ce
        s = dict(s); s["vx"] = vxi + r * self.y_i; s["vy"] = vyi - r * self.x_i; s["r"] = r
        s["syf_l"], _, s["syr_l"], _ = self._slips(s["vx"], s["vy"], s["r"], s["delta"], s["vw"])
        return s

    # ------------------------------------------------------------------ physics
    def _axle(self, vw, vwx, vwy, fz, B, C, D, E, kx, sy_l=None):
        vn = np.sqrt(np.maximum(vw * vw, vwx * vwx) + self.v_eps ** 2)
        sx = kx * (vw - vwx) / vn
        sy = -vwy / vn if sy_l is None else sy_l
        s = np.sqrt(sx * sx + sy * sy + 1e-10)
        mu = (B * C * D * s) if self.linear_tire else _mf(s, B, C, D, E)
        return fz * mu * sx / s, fz * mu * sy / s

    def _slips(self, vx, vy, r, delta, vw):
        """Kinematic lateral slips and normalisation speeds of both axles."""
        cd, sd = np.cos(delta), np.sin(delta)
        vfy = vy + self.lf * r
        vwx_f = vx * cd + vfy * sd; vwy_f = -vx * sd + vfy * cd
        vw_f = self.gamma * vw + (1.0 - self.gamma) * vwx_f
        vnf = np.sqrt(np.maximum(vw_f * vw_f, vwx_f * vwx_f) + self.v_eps ** 2)
        vnr = np.sqrt(np.maximum(vw * vw, vx * vx) + self.v_eps ** 2)
        return -vwy_f / vnf, vnf, -(vy - self.lr * r) / vnr, vnr

    def _deriv(self, vx, vy, r, acc, delta, vw, lag=None):
        L, lf, lr = self.L, self.lf, self.lr
        a_lt, a_lat = acc
        kx = self.kx if self.a0 is None else self.kx / (1.0 + (a_lat / self.a0) ** 2)
        fzf = np.maximum((G * lr - a_lt * self.h) / L, 0.05 * G); fzr = np.maximum((G * lf + a_lt * self.h) / L, 0.05 * G)
        cd, sd = np.cos(delta), np.sin(delta)
        vfy = vy + lf * r
        vwx_f = vx * cd + vfy * sd; vwy_f = -vx * sd + vfy * cd
        vw_f = self.gamma * vw + (1.0 - self.gamma) * vwx_f
        fxf, fyf = self._axle(vw_f, vwx_f, vwy_f, fzf, self.Bf, self.Cf, self.Df, self.Ef, kx, None if lag is None else lag[0])
        fxr, fyr = self._axle(vw, vx, vy - lr * r, fzr, self.Br, self.Cr, self.Dr, self.Er, kx, None if lag is None else lag[1])
        fx_b = fxf * cd - fyf * sd + fxr - self.cd * vx * np.abs(vx)
        fy_b = fxf * sd + fyf * cd + fyr
        dr = (lf * (fxf * sd + fyf * cd) - lr * fyr) / self.k2
        if self.yawdrag:
            dr = dr - self.yawdrag * np.tanh(r / 0.3)
        return fx_b + r * vy, fy_b - r * vx, dr, fx_b, fxf, fxr, fy_b

    def _pid(self, cmd, erpm, sp, integ, h):
        d = self.d
        rate = d["ramp_erpm_per_s"] * h
        sp = sp + np.clip(cmd - sp, -rate, rate)
        e = sp - erpm
        sg = np.sign(erpm + 0.1 * sp + 1e-9)
        p_raw = sg * d["kp"] * e
        sat = (p_raw > d["p_limit_drive"]) | (p_raw < -d["p_limit_brake"])
        pm = np.clip(p_raw, -d["p_limit_brake"], d["p_limit_drive"])
        on = np.abs(sp) >= d["min_erpm"]
        i_new = np.clip(integ + d["ki"] * e * h, -d["i_max"], d["i_max"])
        integ = np.where(on, np.where(sat, integ, i_new), 0.0)
        om = pm + sg * integ
        duty = np.maximum(np.abs(d["duty_V_per_erpm"] * erpm + d["duty_V_per_A"] * sg * om) / d["v_nominal"], 0.02)
        om = np.minimum(np.maximum(om, -d["i_regen_battery"] / duty), d["i_max"])
        o_off = np.clip(sg * d["kp_off"] * e, -d["p_limit_off"], d["p_limit_drive"])
        om = np.where(on, om, o_off)
        return sg * om, sp, integ

    def _thrust(self, cur, vw):
        d = self.d
        return cur * d["thrust_per_amp_over_m"] * self.kr * np.where(cur * vw >= 0, 1.0, d["brake_gain_ratio"])

    @staticmethod
    def _delayed(buf, tau, h):
        """Value at (time of the newest sample + h - tau) from a history sampled every h (newest last); held if tau < h."""
        k = (tau - h) / h
        if k <= 0:
            return buf[-1]
        k0 = int(math.floor(k)); w = k - k0; n = len(buf)
        a = buf[max(n - 1 - k0, 0)]; b = buf[max(n - 2 - k0, 0)]
        return a * (1 - w) + b * w

    def _substep(self, s, cmd_erpm, servo, h):
        d = self.d
        servo = np.clip(servo, self.servo_min, self.servo_max)
        sb = np.roll(s["servo_buf"], -1, axis=0); sb[-1] = servo
        cb = np.roll(s["cmd_buf"], -1, axis=0); cb[-1] = cmd_erpm
        # steering: delay, first-order lag with rate limit, map
        u = self._delayed(sb, self.tau_d, h)
        dstep = (1.0 - math.exp(-h / self.tau_s)) * (u - s["servo_f"])
        if self.s_rate is not None:
            dstep = np.clip(dstep, -self.s_rate * h, self.s_rate * h)
        sf = s["servo_f"] + dstep
        d0 = s["delta"]; d1 = self.steer_map(sf); dm = 0.5 * (d0 + d1)
        vx, vy, r, vw = s["vx"], s["vy"], s["r"], s["vw"]
        a_lt = (s["a_lt"], s["a_lat"])                          # (longitudinal, lateral) low-passed accelerations
        lag = None if self.sig_rel is None else (s["syf_l"], s["syr_l"])
        # drivetrain: delayed command -> speed controller -> current -> wheel speed (linearly implicit)
        cmd_d = self._delayed(cb, d["delay"] + h, h)
        cur, sp, integ = self._pid(cmd_d, vw * self.kerpm, s["sp"], s["integ"], h)
        fxf, fxr = self._deriv(vx, vy, r, a_lt, d0, vw, lag)[4:6]
        e = 0.05
        fxf2, fxr2 = self._deriv(vx, vy, r, a_lt, d0, vw + e, lag)[4:6]
        ftire = self.gamma * fxf + fxr; dft = ((self.gamma * fxf2 + fxr2) - ftire) / e
        th = np.tanh(vw / 0.05)
        fric = (d["friction_coulomb_over_m"] * th + d["friction_viscous_over_m"] * vw) * self.kr
        dfric = (d["friction_viscous_over_m"] + d["friction_coulomb_over_m"] / 0.05 * (1 - th ** 2)) * self.kr
        rhs = self._thrust(cur, vw) - ftire - fric
        w1 = vw + h * rhs / (d["wheel_inertia_over_m"] * self.kr ** 2 + h * (np.maximum(dft, 0.0) + dfric)); wm = 0.5 * (vw + w1)
        # body: RK4 (the lagged lateral slips are held over the step)
        k1 = self._deriv(vx, vy, r, a_lt, d0, vw, lag)
        k2 = self._deriv(vx + 0.5 * h * k1[0], vy + 0.5 * h * k1[1], r + 0.5 * h * k1[2], a_lt, dm, wm, lag)
        k3 = self._deriv(vx + 0.5 * h * k2[0], vy + 0.5 * h * k2[1], r + 0.5 * h * k2[2], a_lt, dm, wm, lag)
        k4 = self._deriv(vx + h * k3[0], vy + h * k3[1], r + h * k3[2], a_lt, d1, w1, lag)
        nvx = vx + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        nvy = vy + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        nr = r + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        syf_l, syr_l = s["syf_l"], s["syr_l"]
        if lag is not None:
            syf, vnf, syr, vnr = self._slips(nvx, nvy, nr, d1, w1)
            syf_l = syf_l + (1.0 - np.exp(-vnf * h / self.sig_rel)) * (syf - syf_l)
            syr_l = syr_l + (1.0 - np.exp(-vnr * h / self.sig_rel)) * (syr - syr_l)
        pm = s["yaw"] + 0.25 * h * (r + nr); vxa = 0.5 * (vx + nvx); vya = 0.5 * (vy + nvy)
        out = dict(s)
        out.update(t=s["t"] + h, x=s["x"] + h * (vxa * np.cos(pm) - vya * np.sin(pm)), y=s["y"] + h * (vxa * np.sin(pm) + vya * np.cos(pm)),
                   yaw=s["yaw"] + 0.5 * h * (r + nr), vx=nvx, vy=nvy, r=nr, a_lt=s["a_lt"] + (1.0 - math.exp(-h / self.tau_lt)) * (k1[3] - s["a_lt"]),
                   a_lat=s["a_lat"] + (1.0 - math.exp(-h / self.tau_lt)) * (k1[6] - s["a_lat"]),
                   servo_f=sf, delta=d1, sp=sp, integ=integ, vw=w1, cur=cur, servo_buf=sb, cmd_buf=cb, syf_l=syf_l, syr_l=syr_l)
        return out

    def step(self, state, cmd, dt):
        """Advance by dt with the command (cmd_erpm, servo) held. Returns a new state dict."""
        n = max(1, int(math.ceil(dt / self.h_int - 1e-9))); h = dt / n
        s = state
        for _ in range(n):
            s = self._substep(s, cmd[0], cmd[1], h)
        return s


if __name__ == "__main__":
    for cond in ("taped", "normal", "slick"):
        car = SingleTrackModel(condition=cond); s = car.init_state()
        log = []
        for k in range(400):                      # 4 s: launch at 6 m/s command, steer left after 2 s
            s = car.step(s, car.from_ackermann(6.0, 0.0 if k < 200 else 0.2), 0.01)
            log.append((s["t"], s["vx"], s["vy"], s["r"], s["vw"], s["cur"]))
        log = np.array(log)
        print(f"{cond:7s} after 1 s: vx {log[99, 1]:.2f} m/s (wheel {log[99, 4]:.2f}), after 2 s: vx {log[199, 1]:.2f}, "
              f"end: vx {log[-1, 1]:.2f} vy {log[-1, 2]:+.2f} r {log[-1, 3]:+.2f} rad/s, peak current {log[:, 5].max():.0f} A")
