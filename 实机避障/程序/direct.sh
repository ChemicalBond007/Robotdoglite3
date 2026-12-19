#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
if pgrep -af '([r]ealsense2_camera|lite3_rgb_.*[p]review)' ; then
    echo '相机仍在使用中，请先退出本次打开的 ROS 相机或旧预览。'
    exit 1
fi
source /opt/ros/foxy/setup.bash
if [[ -r "$HOME/lite_cog_ros2/transfer/install/setup.bash" ]]; then
    source "$HOME/lite_cog_ros2/transfer/install/setup.bash"
fi
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python3 -B -u rgb_direct.py "$@"
