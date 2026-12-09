"""Noise of the simulated chassis IMU like the real car's MicroStrain CV7 (``/imu/data``), 2026-11-16.

Copied unchanged from sim-isaac ``unicorn_sim/sim/imu_noise.py`` (commit 572782c, unchanged at c2caa53) except this paragraph.
ur-mujoco drives the single-track model, so it adds the full real vibration level (``dynamics != "physx"``).

The model (:class:`ImuNoise`), per car and axis (gyro x y z, accelerometer x y z, in the IMU frame):

- white noise per sample, N(0, ``white``);
- a gyro bias per car, N(0, ``gyro_bias_sd``), drawn at every reset and held for the episode;
- vibration while driving: for each band of ``bands``, white noise through a 2nd-order Butterworth band-pass, scaled to
  an rms that is interpolated in the car's speed over the table ``speeds`` (0 at standstill).

It advances once per physics step (:meth:`ImuNoise.advance`) from its own random stream, so it does not depend on how
often the IMU is read. Values: :data:`REAL_IMU_CV7`, measured on the 2026-11-11 recordings (40 s static record and 18
grip runs) against the physx chassis IMU on a drive along the same paths (results folder
``<lab results>/2026-11-16-sensor-realism/``).
"""
from __future__ import annotations

import math

import numpy as np

AXES = ("gx", "gy", "gz", "ax", "ay", "az")


class ImuNoise:
    """Noise of ``num_envs`` IMUs at a sample period ``dt`` (the physics step)."""

    def __init__(self, model: dict, num_envs: int, dt: float, rng: np.random.Generator, dynamics: str = "physx"):
        from scipy.signal import butter, sosfilt

        self.n = int(num_envs)
        self.rng = rng
        self.white = np.asarray(model["white"], dtype=np.float64)                 # (6,)
        self.bias_sd = np.asarray(model["gyro_bias_sd"], dtype=np.float64)        # (3,)
        self.speeds = np.asarray(model["speeds"], dtype=np.float64)               # (V,)
        real = np.asarray(model["vibration_real"], dtype=np.float64)              # (6, B, V) band rms
        sim = np.asarray(model["vibration_physx"], dtype=np.float64)
        add = real if dynamics != "physx" else np.sqrt(np.clip(real ** 2 - sim ** 2, 0.0, None))
        self.vib = add                                                            # rms to add per axis, band, speed
        fs = 1.0 / dt
        self.sos, self.gain = [], []
        for lo, hi in model["bands"]:
            hi = min(hi, 0.49 * fs)
            sos = butter(2, [lo, hi], btype="band", fs=fs, output="sos")
            imp = np.zeros(int(20 * fs))
            imp[0] = 1.0
            h = sosfilt(sos, imp)
            self.sos.append(sos)
            self.gain.append(math.sqrt(float(np.sum(h * h))))                    # output rms for unit white input
        nb = len(self.sos)
        self.state = np.zeros((nb, 2, 2, self.n, 6))                              # band, section, (z1, z2), car, axis
        self.bias = np.zeros((self.n, 3))
        self.value = np.zeros((self.n, 6))

    def reset(self, env_ids) -> None:
        ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        self.bias[ids] = self.rng.standard_normal((len(ids), 3)) * self.bias_sd

    def advance(self, speed: np.ndarray) -> None:
        """One sample for every car; ``speed`` (num_envs,) [m/s] sets the vibration level."""
        v = np.abs(np.asarray(speed, dtype=np.float64)).reshape(self.n)
        out = self.rng.standard_normal((self.n, 6)) * self.white
        for b, (sos, g) in enumerate(zip(self.sos, self.gain)):
            x = self.rng.standard_normal((self.n, 6))
            for s in range(sos.shape[0]):
                b0, b1, b2, _, a1, a2 = sos[s]
                z1, z2 = self.state[b, s, 0], self.state[b, s, 1]
                y = b0 * x + z1
                self.state[b, s, 0] = b1 * x - a1 * y + z2
                self.state[b, s, 1] = b2 * x - a2 * y
                x = y
            level = np.stack([np.interp(v, self.speeds, self.vib[a, b]) for a in range(6)], axis=-1)   # (n, 6)
            out += x / g * level
        out[:, :3] += self.bias
        self.value = out


REAL_IMU_CV7: dict = {
    # per sample at 200 Hz, gx gy gz [rad/s], ax ay az [m/s^2]: the 40 s static record, sqrt(median one-sided PSD over
    # 1-80 Hz * fs / 2) (the record also has narrow lines at 18.8 and 68.8 Hz, not modelled)
    "white": [0.00111, 0.00119, 0.00098, 0.00976, 0.01979, 0.04027],
    # gyro bias, sd across the standstills before 11 runs start (>= 1 s each) [rad/s]
    "gyro_bias_sd": [0.000155, 0.000133, 0.0001],
    "bands": [[5.0, 20.0], [20.0, 50.0], [50.0, 100.0]],
    # speed [m/s] of the table columns: 0, then the centres of the bins 0.5-2, 2-4, 4-6, 6-9 m/s
    "speeds": [0.0, 1.25, 3.0, 5.0, 7.5],
    # band rms [rad/s, m/s^2] per axis (rows gx gy gz ax ay az), band (5-20, 20-50, 50-100 Hz) and speed: the real CV7 in
    # 18 grip runs (1 s windows, mean PSD per speed bin) ...
    "vibration_real": [
        [[0, 0.0657, 0.129, 0.0913, 0.0917], [0, 0.0492, 0.1275, 0.1702, 0.1466], [0, 0.0206, 0.0287, 0.0531, 0.0592]],   # gx
        [[0, 0.0905, 0.1404, 0.1445, 0.173], [0, 0.0688, 0.1663, 0.2509, 0.1664], [0, 0.0166, 0.0276, 0.0492, 0.0572]],   # gy
        [[0, 0.0242, 0.0395, 0.0407, 0.03], [0, 0.0191, 0.0497, 0.0925, 0.2062], [0, 0.0089, 0.0247, 0.0397, 0.0396]],   # gz
        [[0, 0.2785, 0.4453, 0.4999, 0.4208], [0, 0.5738, 0.8838, 1.312, 1.5129], [0, 1.2153, 1.3204, 1.7277, 2.2147]],   # ax
        [[0, 0.3249, 0.5954, 0.4992, 0.402], [0, 0.3117, 0.9751, 1.6086, 3.6677], [0, 0.2173, 0.6261, 0.9085, 1.2031]],   # ay
        [[0, 0.8586, 1.2464, 1.1365, 1.1928], [0, 0.668, 1.5347, 2.5167, 3.8943], [0, 0.8513, 1.7689, 2.0641, 2.1992]],   # az
    ],
    # ... and the physx chassis IMU (--suspension real) following 12 of those runs' paths in the same room; the model adds
    # sqrt(real^2 - physx^2) where the real level is higher (physx: the 50-100 Hz accelerometer x/y is already above it)
    "vibration_physx": [
        [[0, 0.0317, 0.0342, 0.033, 0.0315], [0, 0.0206, 0.0428, 0.0409, 0.0255], [0, 0.0223, 0.0254, 0.0298, 0.0124]],   # gx
        [[0, 0.0252, 0.0329, 0.0408, 0.0339], [0, 0.0127, 0.0154, 0.0165, 0.0162], [0, 0.0338, 0.0245, 0.0228, 0.0266]],   # gy
        [[0, 0.0116, 0.0113, 0.0114, 0.012], [0, 0.0211, 0.0266, 0.0267, 0.0214], [0, 0.0223, 0.0217, 0.0214, 0.0209]],   # gz
        [[0, 0.3184, 0.4323, 0.5462, 0.4875], [0, 0.7091, 0.8467, 0.9149, 0.8129], [0, 3.3252, 2.2198, 1.9029, 2.4761]],   # ax
        [[0, 0.415, 0.4937, 0.4572, 0.4539], [0, 0.6507, 1.1292, 1.1419, 0.7198], [0, 1.0464, 1.0524, 1.1312, 0.6898]],   # ay
        [[0, 0.1567, 0.2085, 0.2288, 0.2102], [0, 0.2938, 0.3532, 0.3944, 0.3325], [0, 1.3177, 0.9564, 0.8958, 1.0376]],   # az
    ],
}
"""The real car's MicroStrain CV7 (``/imu/data``) on the 2026-11-11 recordings (``RacingSimCfg.imu_noise="cv7"``). Axes
are the sensor's: the recordings' IMU frame is the car frame turned 180 deg about z (data index), which leaves the magnitude
per axis as it is; nothing else about the mount is assumed."""

IMU_NOISE_MODELS: dict = {"cv7": REAL_IMU_CV7}
""":attr:`RacingSimCfg.imu_noise` values."""

__all__ = ["ImuNoise", "REAL_IMU_CV7", "IMU_NOISE_MODELS", "AXES"]
