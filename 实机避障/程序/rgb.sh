#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
source /opt/ros/foxy/setup.bash
source "$HOME/lite_cog_ros2/driver/realsense_ws/install/setup.bash"
if [[ -r "$HOME/lite_cog_ros2/transfer/install/setup.bash" ]]; then
  source "$HOME/lite_cog_ros2/transfer/install/setup.bash"
fi
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python3 -B -u rgb_hand.py "$@"
