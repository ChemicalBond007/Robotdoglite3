#!/usr/bin/env bash
# Run on the Lite3 perception computer. Keep one terminal per mode.
set -e
mode=${1:-}
case "$mode" in
  camera|view) ;;
  *) echo "Usage: bash start_lite3_depth.sh camera|view" >&2; exit 2 ;;
esac
source /opt/ros/foxy/setup.bash
source "$HOME/lite_cog_ros2/driver/realsense_ws/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"

if [[ "$mode" == camera ]]; then
  if pgrep -u "$(id -u)" -f '(^|/)realsense2_camera_node( |$)' >/dev/null; then
    echo "RealSense is already running. Open the view terminal."
    exit 0
  fi
  exec ros2 launch realsense2_camera rs_launch.py enable_color:=true enable_depth:=true
fi

if [[ -z "${DISPLAY:-}" ]]; then
  echo "Open this terminal with SSH X11 forwarding (-X) and run view again." >&2
  exit 1
fi
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
filter_script="$script_dir/depth_filter_5m.py"
[[ -r "$filter_script" ]] || { echo "Missing $filter_script" >&2; exit 1; }
filter_pid=
cleanup() {
  if [[ -n "$filter_pid" ]]; then
    kill -TERM "$filter_pid" 2>/dev/null || true
    wait "$filter_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
if ! pgrep -u "$(id -u)" -f '(^|/| )python3([.][0-9]+)? .*[/]depth_filter_5m[.]py( |$)' >/dev/null; then
  python3 -u "$filter_script" &
  filter_pid=$!
  sleep 1
  if ! kill -0 "$filter_pid" 2>/dev/null; then
    echo "Filter exited during startup. See the error above." >&2
    exit 1
  fi
fi
echo "Image View topic: /camera/depth/filter_preview"
ros2 run rqt_image_view rqt_image_view /camera/depth/filter_preview
