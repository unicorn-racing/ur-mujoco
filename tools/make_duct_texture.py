"""Make the duct's weave colour texture from sim-isaac's weave normal map (MuJoCo has no normal maps).

    python tools/make_duct_texture.py <sim-isaac>/unicorn_sim/worlds/duct/textures/weave_normal.png

Writes ``ur_mujoco/data/textures/duct_weave.png``: grey shading of the weave (the normal map lit from above-left),
multiplied in MuJoCo by the fabric colour (0.78, 0.60, 0.05).
"""
import sys

import numpy as np
from PIL import Image

n = np.asarray(Image.open(sys.argv[1]).convert("RGB"), np.float64) / 127.5 - 1.0
n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
light = np.array([-0.4, 0.4, 0.82]); light /= np.linalg.norm(light)
shade = np.clip(n @ light, 0.0, 1.0)
shade = 0.55 + 0.45 * (shade - shade.min()) / (np.ptp(shade) + 1e-9)
img = Image.fromarray((255 * shade).astype(np.uint8)).convert("RGB").resize((256, 256), Image.LANCZOS)
img.save("ur_mujoco/data/textures/duct_weave.png", optimize=True)
print("ur_mujoco/data/textures/duct_weave.png", img.size)
