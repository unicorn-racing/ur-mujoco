#!/usr/bin/env bash
# The UNICORN Rust racestack (an existing local build, mounted read only) drives a car of this simulator.
# Stack: slam_node localisation on a 2D map of the walls, the stack's own state machine and controller.
#
#   bash racing/ros/run_stack.sh ASSETS TRACK [more arguments of racing.ros.sim]     TRACK: a flat track
#
# Env: RACESTACK (the built checkout), VMAX (3 m/s), SECONDS_RUN (90), OUT (/tmp/ur_srx8_stack), see docker_env.sh.
set -euo pipefail
source "$(dirname "$0")/docker_env.sh"
ASSETS=$(realpath "${1:?ASSETS folder}"); TRACK=$(realpath "${2:?TRACK folder}"); shift 2
RS=${RACESTACK:?set RACESTACK to a built checkout of ur-racestack}
OUT=$(realpath -m "${OUT:-/tmp/ur_srx8_stack}"); mkdir -p "$OUT"
[ -d "$RS/ros/.install/lib/unicorn_nodes" ] || { echo "no built racestack at $RS (ros/.install is missing)"; exit 1; }
trap stop_containers EXIT INT TERM
cd "$SRX_DIR"
"$PY" -m racing.ros.stack_map "$TRACK" "$OUT/overlay" --racestack "$RS" --vmax "${VMAX:-3}"
echo "ROS_DOMAIN_ID=$DOMAIN  image=$IMAGE  logs in $OUT"
MOUNT=(-v "$RS:/work/unicorn-rs:ro" -v "$OUT/overlay:/overlay:ro" -w /work/unicorn-rs --memory 12g --cpus 8)
STACK_ENV="$ROS_SETUP; source ros/.msgs/install/setup.bash;
export AMENT_PREFIX_PATH=/overlay:/work/unicorn-rs/ros/target/prefix:/work/unicorn-rs/ros/.install:\$AMENT_PREFIX_PATH"

"${DOCK[@]}" --name "$TAG-bridge" "$IMAGE" bash -c "$ROS_SETUP; exec python3 -u /urrace/ros_node.py --port $PORT --scan-topic /scan_raw --no-odom-tf" > "$OUT/ros_node.log" 2>&1 &
"${DOCK[@]}" "${MOUNT[@]}" --name "$TAG-stack" "$IMAGE" bash -c "$STACK_ENV;
  exec ros2 launch unicorn_nodes race_sim_slam.launch.xml map:=sim_track sim_backend:=isaac slam_params:=/overlay/slam.yaml use_zoo_driver:=false mux:=simple_mux_node" > "$OUT/stack.log" 2>&1 &
"${DOCK[@]}" --name "$TAG-engage" "$IMAGE" bash -c "$ROS_SETUP; exec python3 -u /urrace/stack_engage.py" > "$OUT/engage.log" 2>&1 &
"$PY" -u -m racing.ros.sim "$ASSETS" --track "$TRACK" --port "$PORT" --beams 1081 --substeps 5 \
  --seconds "${SECONDS_RUN:-90}" --stop-on-exit --trace "$OUT/trace.csv" "$@" 2>&1 | grep --line-buffered '^\[sim\]\|Error' | tee "$OUT/sim.log"
