#!/usr/bin/env python3
"""Lite3 ROS 2 Foxy：按三维直行通道和实测地面判定停车；--walk 才启用底盘。"""
import argparse
import math
import signal
import sys
import time

from horizon_distance import MAX_DEPTH_AGE, CalibratedDepthStream, describe, load_config, stamp_ns
from lite3_ros import FORWARD_MPS, PERIOD
from local_detour import LocalDetour, Pose


MAX_AGE = {"depth": MAX_DEPTH_AGE, "imu": 0.30}
MIN_CLEAR_FRAMES = 5
ARM_INTERVAL = 0.35
START_TIMEOUT = 10.0


class WalkGuard:
    """State machine. Once stopped, a new invocation is required to arm again."""

    required_age = MAX_AGE

    def __init__(self, now):
        self.started = now
        self.state = "WAITING"
        self.reason = ""
        self.stamps = {}
        self.expires = {}
        self.clear_frames = 0
        self.ready_since = None

    def stop(self, reason):
        if self.state != "STOPPED":
            self.state, self.reason = "STOPPED", reason

    def fresh(self, sensor, stamp_ns, ros_now_ns, now):
        if self.state == "STOPPED":
            return False
        if sensor in self.expires and now >= self.expires[sensor]:
            if self.state == "FORWARD":
                self.stop(sensor + " 数据中断")
                return False
            self.clear_frames = 0
            self.ready_since = None
        age = (ros_now_ns - stamp_ns) * 1e-9
        if stamp_ns <= self.stamps.get(sensor, 0) or not -0.05 <= age < self.required_age[sensor]:
            self.stop("{} 时间戳异常（重复、倒退或与感知主机不同步，帧龄 {:.3f} 秒）".format(sensor, age))
            return False
        self.stamps[sensor] = stamp_ns
        self.expires[sensor] = now + self.required_age[sensor] - max(age, 0.0)
        return True

    def depth(self, result, stamp_ns, ros_now_ns, now):
        if not self.fresh("depth", stamp_ns, ros_now_ns, now):
            return
        if not self.accepts(result):
            self.stop("三维通道 {}：{}".format(result.state, result.coverage_problem or describe(result)))
        else:
            self.clear_frames = min(self.clear_frames + 1, MIN_CLEAR_FRAMES)

    def accepts(self, result):
        return result.state == "CLEAR"

    def tick(self, now, link=True, competing=False):
        if self.state == "STOPPED":
            return
        if competing:
            self.stop("发现另一个 /cmd_vel 发布者")
            return
        missing = [s for s in self.required_age if now >= self.expires.get(s, float("-inf"))]
        if not link or missing or self.clear_frames < MIN_CLEAR_FRAMES:
            self.ready_since = None
            if self.state == "FORWARD" or now - self.started >= START_TIMEOUT:
                reason = "等待有效数据 " + ", ".join(missing) if missing else "清晰帧数不足"
                self.stop(reason if link else "/cmd_vel 控制链路未就绪")
            return
        if self.ready_since is None:
            self.ready_since = now
        if now - self.ready_since >= ARM_INTERVAL:
            self.state = "FORWARD"


class DetourGuard(WalkGuard):
    required_age = dict(MAX_AGE, odom=0.35)

    def accepts(self, result):
        return result.state in ("CLEAR", "DANGER") and result.ground_plane is not None and not result.coverage_problem


def odometry_pose(msg, front_offset):
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    if not msg.header.frame_id or not all(math.isfinite(n) for n in (p.x,p.y,q.x,q.y,q.z,q.w)):
        raise ValueError("里程计无效")
    norm = sum(n*n for n in (q.x,q.y,q.z,q.w))
    if not .98 < norm < 1.02:
        raise ValueError("里程计四元数无效")
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), norm-2*(q.y*q.y+q.z*q.z))
    return Pose(-p.y-front_offset*math.sin(yaw),p.x+front_offset*math.cos(yaw),-math.degrees(yaw))


def run(walk, cal, avoid=False, odom_topic="/leg_odom2", turn_radius=.45, front_offset=0.):
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    rclpy.init(args=[])
    node = rclpy.create_node("lite3_walk_until_1m")
    publisher = None
    stream = None
    sent_motion = False
    guard = (DetourGuard if avoid else WalkGuard)(time.monotonic())
    planner = LocalDetour(cal, turn_radius, front_offset) if avoid else None
    poses = []
    odom_frame = None
    previous_handlers = {}

    def stop_on_signal(signum, frame):
        guard.stop("收到 " + signal.Signals(signum).name)

    def imu_received(msg):
        acceleration = msg.linear_acceleration
        if not all(math.isfinite(v) for v in (acceleration.x, acceleration.y, acceleration.z)):
            guard.stop("IMU 加速度无效")
            return
        guard.fresh("imu", stamp_ns(msg.header), node.get_clock().now().nanoseconds, time.monotonic())

    def odom_received(msg):
        nonlocal odom_frame
        try:
            pose = odometry_pose(msg, front_offset)
            frames = (msg.header.frame_id, msg.child_frame_id)
            if not msg.child_frame_id or (odom_frame is not None and frames != odom_frame):
                raise ValueError("里程计坐标系已改变")
        except ValueError as exc:
            guard.stop(str(exc))
            return
        odom_frame = frames
        stamp = stamp_ns(msg.header)
        if guard.fresh("odom", stamp, node.get_clock().now().nanoseconds, time.monotonic()):
            poses.append((stamp, pose))
            del poses[:-32]

    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous_handlers[sig] = signal.signal(sig, stop_on_signal)
        stream = CalibratedDepthStream(node, cal, lambda reason: guard.stop("深度数据无效：" + reason))
        node.create_subscription(Imu, "/imu/data", imu_received, qos_profile_sensor_data)
        if avoid:
            from nav_msgs.msg import Odometry
            node.create_subscription(Odometry, odom_topic, odom_received, qos_profile_sensor_data)
        if walk:
            publisher = node.create_publisher(Twist, "/cmd_vel", QoSProfile(depth=1))
        zero = Twist()
        print("{} · {}。等待相机、地面判定、IMU{}。".format(
            "底盘控制" if walk else "仅打印控制意图", "局部绕障" if avoid else "遇障停车",
            "和里程计 " + odom_topic if avoid else ""), flush=True)
        due = time.monotonic()
        next_report = 0.0
        while guard.state != "STOPPED" and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=max(0.0, due - time.monotonic()))
            received = stream.poll()
            if received is not None:
                header, expiry, depth, intrinsics, result = received
                stamp = stamp_ns(header)
                guard.depth(result, stamp, node.get_clock().now().nanoseconds, time.monotonic())
                if "depth" in guard.expires:
                    guard.expires["depth"] = min(expiry, guard.expires["depth"])
                if planner and guard.state == "FORWARD":
                    nearest = min(poses, key=lambda item: abs(item[0]-stamp)) if poses else None
                    if nearest is None or abs(nearest[0]-stamp) > 150_000_000:
                        guard.stop("里程计与深度帧未对齐")
                    else:
                        planner.update(depth, intrinsics, result, nearest[1], time.monotonic())
                        if planner.phase == "STOP":
                            guard.stop(planner.reason)
            now = time.monotonic()
            if now < due or guard.state == "STOPPED":
                continue
            due = now + PERIOD
            link, competing = True, False
            if publisher is not None:
                writers = node.count_publishers("/cmd_vel")
                competing = writers > 1
                link = writers == 1 and publisher.get_subscription_count() > 0
            guard.tick(time.monotonic(), link, competing)
            if guard.state == "FORWARD":
                speed, yaw = planner.command if planner else (FORWARD_MPS, 0.)
                if publisher is not None:
                    motion = Twist()
                    motion.linear.x = float(speed)
                    motion.angular.z = -math.radians(yaw)
                    sent_motion |= bool(speed or yaw)
                    publisher.publish(motion)
                if now >= next_report:
                    action = planner.descriptions[planner.phase] if planner else "三维通道 CLEAR"
                    print("{}  {:.2f} m/s，右转为正 {:.1f} °/s".format(action, speed, yaw), flush=True)
                    next_report = now + 1
        if not rclpy.ok():
            guard.stop("ROS 已关闭")
    finally:
        try:
            # Keep the ROS context alive for the zero-velocity burst on SIGINT/TERM/HUP.
            if sent_motion and publisher is not None and rclpy.ok():
                for _ in range(10):
                    publisher.publish(zero)
                    time.sleep(PERIOD)
        finally:
            if stream is not None:
                stream.close()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
    print("停止并退出：{}。".format(guard.reason), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="三维模式使用 --config，代替旧的 --horizon。")
    parser.add_argument("--walk", action="store_true", help="确认后向 /cmd_vel 发布速度")
    parser.add_argument("--avoid", action="store_true", help="绕过局部障碍后回线，默认遇障停车")
    parser.add_argument("--odom-topic", default="/leg_odom2", help="机身转心里程计 nav_msgs/msg/Odometry")
    parser.add_argument("--turn-radius-m", type=float, help="转心至最外侧足端/机身的实测半径（含余量）")
    parser.add_argument("--front-offset-m", type=float, help="里程计转心到前缘沿机身中线的实测距离")
    args, cal = load_config(parser)
    if args.avoid and (args.turn_radius_m is None or args.front_offset_m is None or
            not all(math.isfinite(v) for v in (args.turn_radius_m,args.front_offset_m)) or
            args.front_offset_m < 0 or args.turn_radius_m < max(args.front_offset_m, cal.half_width_m)):
        parser.error("--avoid 需要实测 --front-offset-m（非负）及覆盖机身和腿部的 --turn-radius-m")
    if args.walk:
        print("请将狗站稳，收拢机械臂，设为自主平地低速步态，移开行进路线上的人和低障碍物。")
        print("现场人员持手柄随时急停。输入 WALK 再回车开始：", flush=True)
        if sys.stdin.readline().strip() != "WALK":
            sys.exit("已取消。")
    try:
        run(args.walk, cal, args.avoid, args.odom_topic, args.turn_radius_m, args.front_offset_m)
    except (ImportError, RuntimeError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
