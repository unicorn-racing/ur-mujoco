# ROS 2 Jazzy with what ros_node.py and the examples need. Built by: python -m racing.ros.windows build
FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-ackermann-msgs ros-jazzy-rmw-cyclonedds-cpp python3-numpy \
    && rm -rf /var/lib/apt/lists/*
