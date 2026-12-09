"""Old name of ur_mujoco (renamed 2026-12-09). ``import sim_lite`` and ``from sim_lite.x import y`` keep working."""
import importlib
import sys
import warnings

import ur_mujoco
from ur_mujoco import *  # noqa: F401,F403

warnings.warn("sim_lite is now ur_mujoco; import ur_mujoco instead", DeprecationWarning, stacklevel=2)
__version__ = ur_mujoco.__version__
for _name in ("assets", "cli", "drivers", "env", "sensors", "vehicle", "viewer", "viz", "world"):
    try:
        sys.modules[f"sim_lite.{_name}"] = importlib.import_module(f"ur_mujoco.{_name}")
    except ImportError:
        pass
