"""ur-mujoco: the UNICORN 1:10 race car on any computer (CPU, no NVIDIA)."""
__version__ = "0.0.5"

from .env import RaceEnv  # noqa: E402

__all__ = ["RaceEnv"]
