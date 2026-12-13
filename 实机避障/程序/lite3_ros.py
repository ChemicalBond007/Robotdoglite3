# -*- coding: utf-8 -*-
"""在 Lite3 感知主机运行。默认读 IMU，显式加 --step 才发布速度。"""
from __future__ import print_function

import argparse
import os
import sys
import time


FORWARD_MPS = 0.10
STEP_SECONDS = 0.5
PERIOD = 0.05
# 兼容使用 Python 2.7 的 Linux ROS1 镜像。os.times()[4] 为经过的实际时间。
clock = getattr(time, "monotonic", lambda: os.times()[4])


def exercise(step, pump, imu, velocity_type, publish, subscribers):
    deadline = clock() + 5
    while clock() < deadline and "time" not in imu:
        pump(PERIOD)
    if "time" not in imu:
        raise RuntimeError("5 秒内未收到 /imu/data。请检查 ROS 版本和厂商转发服务。")
    print("已收到 /imu/data，加速度 z = %.3f m/s²" % imu["z"])
    if not step:
        return
    deadline = clock() + 2
    while subscribers() == 0 and clock() < deadline:
        pump(PERIOD)
    if subscribers() == 0:
        raise RuntimeError("/cmd_vel 没有订阅者。请检查厂商转发服务。")

    forward = velocity_type()
    forward.linear.x = FORWARD_MPS
    stop = velocity_type()  # 三个方向的线速度和角速度均为零
    try:
        end = clock() + STEP_SECONDS
        while clock() < end:
            if clock() - imu["time"] > 0.3 or subscribers() == 0:
                raise RuntimeError("状态更新中断或速度订阅者已断开，结束试走。")
            publish(forward)
            pump(PERIOD)
    finally:
        for _ in range(10):
            publish(stop)
            pump(PERIOD)
    print("已发送零速度。请观察实机是否停稳。")


def run(step):
    version = os.environ.get("ROS_VERSION")
    if version not in ("1", "2"):
        raise RuntimeError("当前终端没有加载 ROS 环境。请按指南确认版本并加载 setup.bash。")
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Imu
    imu = {}

    def receive(msg):
        imu["z"] = msg.linear_acceleration.z
        imu["time"] = clock()

    if version == "1":
        import rospy
        rospy.init_node("lite3_first_steps", anonymous=True, disable_signals=True)
        listener = rospy.Subscriber("/imu/data", Imu, receive, queue_size=1)
        pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1) if step else None
        try:
            exercise(step, time.sleep, imu, Twist,
                     pub.publish if step else None, pub.get_num_connections if step else None)
        finally:
            listener.unregister()
            rospy.signal_shutdown("done")
    else:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        rclpy.init(args=[])
        node = rclpy.create_node("lite3_first_steps")
        node.create_subscription(Imu, "/imu/data", receive, qos_profile_sensor_data)
        pub = node.create_publisher(Twist, "/cmd_vel", 1) if step else None

        def pump(seconds):
            until = clock() + seconds
            while rclpy.ok() and clock() < until:
                rclpy.spin_once(node, timeout_sec=max(0.0, until - clock()))
            if not rclpy.ok():
                raise RuntimeError("ROS 已关闭。请用手柄确认实机停止。")

        try:
            exercise(step, pump, imu, Twist,
                     pub.publish if step else None, pub.get_subscription_count if step else None)
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", action="store_true", help="一次限时前进")
    args = parser.parse_args()
    if args.step:
        print("确认机械臂收拢、狗已站稳，处于非 AI、自主、移动、平地低速模式；")
        print("确认前方空旷，队友可用手柄急停，其他导航/遥控程序均未发送速度。")
        print("输入 WALK 并回车才会发送前进指令：")
        if sys.stdin.readline().strip() != "WALK":
            sys.exit("已取消。")
    try:
        run(args.step)
    except KeyboardInterrupt:
        sys.exit("已中断。请确认实机停稳。")
    except (RuntimeError, ImportError) as exc:
        sys.exit(str(exc))
