# Sourced by run_demo.sh and run_stack.sh: how the ROS 2 containers are started.
# Image: any local image with rclpy and ackermann_msgs (IMAGE=... to change). Nothing is built or pulled.
# ROS stays on this computer (discovery range LOCALHOST) on a ROS_DOMAIN_ID that has no participant yet.
IMAGE=${IMAGE:-unicorn-rust:jazzy}
PY=${PY:-python}
PORT=${PORT:-47831}
TAG=urrace-$$
ROS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRX_DIR=$(cd "$ROS_DIR/../.." && pwd)

free_domain() {                          # DDS domain d uses UDP ports from 7400 + 250 d
  local d base
  for d in 87 88 89 91 92 93 94 95 96 97; do
    base=$((7400 + 250 * d))
    ss -Huln | awk -v a="$base" '{n=split($4,p,":"); if (p[n]>=a && p[n]<a+250) f=1} END {exit f}' && { echo "$d"; return; }
  done
  echo "no free ROS_DOMAIN_ID found" >&2; return 1
}
DOMAIN=${DOMAIN:-$(free_domain)}
DOCK=(docker run --rm --init --network host --ipc host --user "$(id -u):$(id -g)" -e HOME=/tmp -e ROS_LOG_DIR=/tmp/roslog
      -e PYTHONDONTWRITEBYTECODE=1 -e ROS_DOMAIN_ID="$DOMAIN" -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
      -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -v "$ROS_DIR:/urrace:ro")
ROS_SETUP='source /opt/ros/jazzy/setup.bash'

stop_containers() {                      # only the containers this script started
  local c
  for c in $(docker ps -q --filter "name=$TAG-"); do docker stop -t 3 "$c" >/dev/null 2>&1 || true; done
}
