r"""ROS 2 on Windows: the simulator runs in Windows, ROS 2 Jazzy in a container of Docker Desktop. Does what the .sh files do on Linux.

    python -m racing.ros.windows build                                    once: makes the ROS 2 image
    python -m racing.ros.windows demo ASSETS [arguments of racing.ros.sim]      one lap through ROS 2 (follow the gap)
    python -m racing.ros.windows bridge ASSETS [arguments of racing.ros.sim]    simulator and ROS topics, no driver: drive it yourself
    python -m racing.ros.windows ros2 topic list                          any command inside the running container (also: bash)
    python -m racing.ros.windows python3 /work/my_node.py                 your own node; /work is the folder in WORK

    python -m racing.ros.windows stack-build                              once, long: the UNICORN racestack (~/ur-racestack on Linux)
    python -m racing.ros.windows stack ASSETS TRACK [arguments of racing.ros.sim]   the racestack drives the car, like run_stack.sh

demo, bridge and stack show the car in the browser (--no-browser: print the address only).

Env: IMAGE (ur-mujoco-ros:jazzy), PORT (47831), DOMAIN (87), OUT (logs), WORK (folder mounted at /work), SPEED (demo, 2.0 m/s),
VMAX (stack, 3 m/s), SECONDS_RUN (stack, 90).

Differences from Linux: a container of Docker Desktop has its own network and memory. So the simulator's packets go through a
published UDP port, commands come back through host.docker.internal, images use TCP, and all ROS nodes share one container.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRX = HERE.parents[1]
IMAGE = os.environ.get("IMAGE", "ur-mujoco-ros:jazzy")
STACK_IMAGE = os.environ.get("IMAGE", "unicorn-rust:jazzy")
STACK_GIT = "https://github.com/unicorn-racing/ur-racestack.git"
STACK_VOLUME = "ur-racestack"                      # the built racestack: a docker volume, because building on a Windows folder is slow and has no symlinks
STACK = "/work/unicorn-rs"
PORT = int(os.environ.get("PORT", 47831))
DOMAIN = os.environ.get("DOMAIN", "87")


def check(image, how):
    try:
        ready = subprocess.run(["docker", "info"], capture_output=True).returncode == 0
    except FileNotFoundError:
        raise SystemExit("Docker Desktop is missing. Install it:  winget install Docker.DockerDesktop")
    if not ready:
        raise SystemExit("Docker Desktop is not running: start it and wait until it says 'Engine running'")
    if image and subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
        raise SystemExit(f"no docker image {image} yet. Make it once with:  python -m racing.ros.windows {how}")


class Container:
    """One container for all ROS nodes. It ends with this program, however that ends: it lives as long as our end of its stdin."""

    def __init__(self, image=IMAGE, port=PORT, mounts=(), options=()):
        self.name, self.port = f"urrace-{port}", port
        work = ["-v", f"{Path(os.environ['WORK']).resolve()}:/work"] if os.environ.get("WORK") else []
        self.run = subprocess.Popen(["docker", "run", "--rm", "-i", "--init", "--name", self.name, "-p", f"127.0.0.1:{port + 1}:{port + 1}/udp",
                                     "-e", "HOME=/tmp", "-e", "ROS_LOG_DIR=/tmp/roslog", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", f"ROS_DOMAIN_ID={DOMAIN}",
                                     "-e", "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST", "-e", "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp", "-v", f"{HERE}:/urrace:ro",
                                     *work, *mounts, *options, image, "bash", "-c", "echo up; exec cat"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)          # Ctrl+C stops the simulator first
        line = self.run.stdout.readline()
        if line.strip() != "up":
            if "already in use" in line:
                raise SystemExit(f"a demo, bridge or stack is already running (container {self.name}): stop it first with Ctrl+C in its terminal")
            raise SystemExit(f"the container did not start: {line}{self.run.stdout.read()}")

    def command(self, *args, setup=""):
        return ["docker", "exec", self.name, "bash", "-c", f'source /opt/ros/jazzy/setup.bash; {setup} exec "$@"', "--", *map(str, args)]

    def bridge(self, *args):
        return self.command("python3", "-u", "/urrace/ros_node.py", "--port", self.port, "--host", "host.docker.internal", *args)

    def close(self):
        self.run.stdin.close()
        try:
            self.run.wait(10)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "stop", "-t", "3", self.name], capture_output=True)


def session(container, nodes, sim_args, out):
    """Start the ROS nodes ({name: command}), then the simulator in the foreground."""
    out.mkdir(parents=True, exist_ok=True)
    print(f"ROS_DOMAIN_ID={DOMAIN}  container {container.name}  logs in {out}\n"
          "look around from another terminal:  python -m racing.ros.windows ros2 topic list", flush=True)
    logs, running = [], {}
    try:
        for name, command in nodes.items():
            logs.append(open(out / f"{name}.log", "w", encoding="utf-8"))
            running[name] = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=logs[-1], stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        time.sleep(2)
        for name, process in running.items():
            if process.poll() is not None:
                raise SystemExit(f"{name} stopped at once:\n{(out / f'{name}.log').read_text(encoding='utf-8')[-1500:]}")
        sim = subprocess.Popen([sys.executable, "-u", "-m", "racing.ros.sim", "--view", *map(str, sim_args), "--port", str(container.port)], cwd=SRX)
        try:
            return sim.wait()
        except KeyboardInterrupt:                            # the simulator got the Ctrl+C too: let it print its summary
            sim.wait(20)
            return 0
    finally:
        container.close()
        for process in running.values():
            process.wait(10)
        for log in logs:
            log.close()


def folder(name):
    return Path(os.environ.get("OUT") or Path(tempfile.gettempdir()) / name)


def demo(assets, args, drive=True):
    check(IMAGE, "build")
    out = folder("ur_srx8_ros_demo")
    container = Container()
    nodes = {"ros_node": container.bridge()}
    if drive:
        nodes["example_node"] = container.command("python3", "-u", "/urrace/example_node.py", "--ros-args", "-p", f"max_speed:={float(os.environ.get('SPEED', 2.0))}")
        args = ["--laps", 1, "--seconds", 150, *args]
    return session(container, nodes, [Path(assets).resolve(), "--trace", out / "trace.csv", *args], out)


def stack_build():
    check(None, "")
    subprocess.run(["docker", "build", "-t", STACK_IMAGE, f"{STACK_GIT}#main:docker"], check=True)
    steps = f"""set -e; source /opt/ros/jazzy/setup.bash
[ -d {STACK}/.git ] || git clone --depth 1 {STACK_GIT} {STACK}
cd {STACK}; git submodule update --init --depth 1; bash ros/install.sh; bash ros/slam_install.sh"""
    subprocess.run(["docker", "run", "--rm", "--init", "-e", "HOME=/tmp", "-e", f"CARGO_HOME={STACK}/ros/.cargo-home", "-e", f"CARGO_TARGET_DIR={STACK}/ros/target",
                    "-e", "CARGO_BUILD_JOBS", "-v", f"{STACK_VOLUME}:{STACK}", STACK_IMAGE, "bash", "-c", steps], check=True)


def stack(assets, track, args):
    check(STACK_IMAGE, "stack-build")
    if subprocess.run(["docker", "volume", "inspect", STACK_VOLUME], capture_output=True).returncode:
        raise SystemExit("the racestack is not built yet:  python -m racing.ros.windows stack-build")
    out, track = folder("ur_srx8_stack"), Path(track).resolve()
    container = Container(STACK_IMAGE, mounts=["-v", f"{STACK_VOLUME}:{STACK}:ro", "-v", f"{SRX}:/srx8:ro", "-v", f"{track}:/track:ro"], options=["-w", STACK])
    try:
        subprocess.run(container.command("python3", "/srx8/racing/ros/stack_map.py", "/track", "/tmp/overlay", "--racestack", STACK, "--vmax", os.environ.get("VMAX", "3"),
                                         setup="export PYTHONPATH=/srx8:$PYTHONPATH;"), check=True)
    except BaseException:
        container.close()
        raise
    env = f"source ros/.msgs/install/setup.bash; export AMENT_PREFIX_PATH=/tmp/overlay:{STACK}/ros/target/prefix:{STACK}/ros/.install:$AMENT_PREFIX_PATH;"
    nodes = {"ros_node": container.bridge("--scan-topic", "/scan_raw", "--no-odom-tf"),
             "stack": container.command("ros2", "launch", "unicorn_nodes", "race_sim_slam.launch.xml", "map:=sim_track", "sim_backend:=isaac",
                                        "slam_params:=/tmp/overlay/slam.yaml", "use_zoo_driver:=false", "mux:=simple_mux_node", setup=env),
             "engage": container.command("python3", "-u", "/urrace/stack_engage.py")}
    return session(container, nodes, [Path(assets).resolve(), "--track", track, "--beams", 1081, "--substeps", 5, "--seconds", os.environ.get("SECONDS_RUN", 90),
                                      "--stop-on-exit", "--trace", out / "trace.csv", *args], out)


def inside(args):
    """A command in the container of a running demo, bridge or stack."""
    check(None, "")
    if subprocess.run(["docker", "container", "inspect", f"urrace-{PORT}"], capture_output=True).returncode:
        raise SystemExit("no simulator with ROS is running: start  python -m racing.ros.windows bridge ASSETS  in another terminal first")
    terminal = ["-it"] if sys.stdin.isatty() and sys.stdout.isatty() else ["-i"]
    return subprocess.run(["docker", "exec", *terminal, f"urrace-{PORT}", "/ros_entrypoint.sh", *args]).returncode


def main():
    what, args = (sys.argv[1] if len(sys.argv) > 1 else "--help"), sys.argv[2:]
    need = {"demo": 1, "bridge": 1, "stack": 2}
    if what in ("-h", "--help") or len(args) < need.get(what, 0):
        raise SystemExit(__doc__)
    try:
        if what == "build":
            check(None, "")
            code = subprocess.run(["docker", "build", "-t", IMAGE, "-f", str(HERE / "Dockerfile"), str(HERE)]).returncode
        elif what in ("demo", "bridge"):
            code = demo(args[0], args[1:], what == "demo")
        elif what == "stack-build":
            code = stack_build()
        elif what == "stack":
            code = stack(args[0], args[1], args[2:])
        else:
            code = inside([what, *args])
    except KeyboardInterrupt:
        code = 0
    raise SystemExit(code)


if __name__ == "__main__":
    main()
