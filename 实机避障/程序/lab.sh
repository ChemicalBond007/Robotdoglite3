#!/usr/bin/env bash
# Lite3 perception host, ROS 2 Foxy. Run with bash, no chmod needed.
set -e
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
mode=${1:-help}
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
  setup) exec python3 -u lab_setup.py "$@" ;;
  replay) exec python3 -u lab_capture.py replay "$@" ;;
  test) python3 -u check_corridor.py && python3 -u check_lab.py && python3 -u check_capture.py && python3 -u check_hand.py && python3 -u check_stop20.py && python3 -u check_cruise.py; exit $? ;;
  hand)
    if [[ $# -eq 0 ]]; then exec python3 -u hand_motion.py; fi
    if [[ $# -ne 1 || $1 != --walk ]]; then echo 'bash lab.sh hand [--walk]'; exit 2; fi ;;
  gauge)
    if [[ ${1:-} == --image || ${1:-} == --help ]]; then
        exec python3 -u gauge_reader.py "$@"
    fi ;;
  camera|record|survey|check|stop20|floor|box|step|go|preview|cruise|probe|boxes|boxprobe|triangle|triangleprobe|boxstep|cone|coneprobe) ;;
  *) echo 'bash lab.sh camera | probe | hand [--walk] | gauge [--once] | floor | box HEIGHT_CM PITCH ROLL GAP_CM | setup | check | stop20 | survey | preview | step [--walk] | cruise [--walk] | go [--walk [--start-turn]] | record [FILE.l3cap] [--seconds 12 --fps 5 --color] | replay FILE.l3cap | test'; exit 2 ;;
esac
if [ "$mode" = camera ]; then
    exec bash start_lite3_depth.sh camera
fi
source /opt/ros/foxy/setup.bash
source "$HOME/lite_cog_ros2/driver/realsense_ws/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
if [[ "$mode" == gauge ]]; then
    exec python3 -u gauge_reader.py "$@"
fi
echo "ROS $ROS_DISTRO   domain $ROS_DOMAIN_ID   $RMW_IMPLEMENTATION"
case "$mode" in
  survey)
    if [[ $# -ne 0 ]]; then echo '用法 bash lab.sh survey'; exit 2; fi
    mkdir -p runs
    folder="runs/survey_$(date +%Y%m%d_%H%M%S)"
    mkdir "$folder"
    echo "只读相机采集，保持机器狗静止并禁动。录制期间不要移动目标。结果目录 $folder"
    echo "用正面宽高约 30 cm 的不透明纸箱，正对机器狗中线。用尺从机身最前缘量到箱子正面。"
    if [[ ! -f lab_calibration.json ]]; then
        echo "尚无 lab_calibration.json，可先采集，回放时需提供同一安装姿态的实测标定。"
    fi
    record_camera_sample() {
        printf '%s\n' "$2"
        read -r -p '摆好后按回车录 8 秒，输入 q 退出 > ' answer
        if [[ -n "$answer" ]]; then echo '已停止，保留已录文件'; exit 0; fi
        python3 -u lab_capture.py record "$folder/$1.l3cap" --seconds 8 --fps 5 --max-mib 48
    }
    record_camera_sample empty  '1/4 先清空通道，保持平地。'
    record_camera_sample box90  '2/4 将纸箱正面放在前方 90 cm 线。'
    record_camera_sample box120 '3/4 将纸箱正面放在前方 120 cm 线。'
    record_camera_sample box99  '4/4 最后移到前方 99 cm 线，单独验证一米边界。'
    echo "已完成。取回 runs，把 $folder 整个文件夹拖到 验证深度相机.cmd。试走前移走纸箱。" ;;
  record)
    mkdir -p runs
    if [[ $# -eq 0 || "$1" = --* ]]; then
        set -- "runs/depth_$(date +%Y%m%d_%H%M%S).l3cap" "$@"
    fi
    exec python3 -u lab_capture.py record "$@" ;;
  preview) exec python3 -u horizon_distance.py --config lab_calibration.json ;;
  probe) exec python3 -u cruise_probe.py ;;
  boxprobe) exec python3 -u cruise_probe.py --boxes ;;
  triangleprobe) exec python3 -u cruise_probe.py --triangle ;;
  triangle) exec python3 -u lab_run.py cruise --boxes --triangle "$@" ;;
  coneprobe) exec python3 -u cruise_probe.py --cone ;;
  cone) exec python3 -u lab_run.py cruise --boxes --triangle --cone "$@" ;;
  boxstep) exec python3 -u lab_run.py cruise --boxes --short-test "$@" ;;
  boxes) exec python3 -u lab_run.py cruise --boxes "$@" ;;
  floor) exec python3 -u floor_measure.py "$@" ;;
  box) exec python3 -u box_measure.py "$@" ;;
  hand) exec python3 -u hand_motion.py --walk ;;
  check|stop20|step|go|cruise) exec python3 -u lab_run.py "$mode" "$@" ;;
esac
