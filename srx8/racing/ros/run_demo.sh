#!/usr/bin/env bash
# Drive one lap through ROS 2: simulator on the host, ros_node.py and example_node.py (follow the gap) in docker.
#
#   bash racing/ros/run_demo.sh ASSETS [arguments of racing.ros.sim, e.g. --track my_track]
#
# Env: IMAGE, DOMAIN, PORT, PY (see docker_env.sh), OUT (logs, default /tmp/ur_srx8_ros_demo), SPEED (2.0 m/s).
# While it runs, look around from another terminal with the same ROS_DOMAIN_ID (printed below).
set -euo pipefail
source "$(dirname "$0")/docker_env.sh"
ASSETS=$(realpath "${1:?ASSETS folder}"); shift
OUT=${OUT:-/tmp/ur_srx8_ros_demo}; mkdir -p "$OUT"
trap stop_containers EXIT INT TERM
echo "ROS_DOMAIN_ID=$DOMAIN  image=$IMAGE  logs in $OUT"

"${DOCK[@]}" --name "$TAG-bridge" "$IMAGE" bash -c "$ROS_SETUP; exec python3 -u /urrace/ros_node.py --port $PORT" > "$OUT/ros_node.log" 2>&1 &
"${DOCK[@]}" --name "$TAG-driver" "$IMAGE" bash -c "$ROS_SETUP; exec python3 -u /urrace/example_node.py --ros-args -p max_speed:=${SPEED:-2.0}" > "$OUT/example_node.log" 2>&1 &
sleep 2
cd "$SRX_DIR"
"$PY" -u -m racing.ros.sim "$ASSETS" --port "$PORT" --laps 1 --seconds 150 --trace "$OUT/trace.csv" "$@" 2>&1 | grep --line-buffered '^\[sim\]\|Error\|error' | tee "$OUT/sim.log"
