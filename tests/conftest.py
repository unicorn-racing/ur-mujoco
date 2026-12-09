import os
import sys

# Rendering needs an OpenGL context; on Linux without a display use EGL (before mujoco is imported).
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

# Tests do not depend on what is installed in ~/.local/share/ur-mujoco: "auto" finds no car meshes and no hall.
import tempfile  # noqa: E402

os.environ["UR_MUJOCO_ASSETS"] = tempfile.mkdtemp(prefix="ur-mujoco-test-assets-")
os.environ.pop("SIM_LITE_ASSETS", None)
