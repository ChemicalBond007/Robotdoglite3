"""Lite3 continuous cruise feedback. This module never creates a velocity publisher.

The Foxy bridge may send an unnamed Odometry. Its PoseWithCovarianceStamped
peer has a real frame ID. Require the two actual poses to agree and preserve
the earlier timestamp. Never write frame names into incoming ROS messages.
"""
from collections import deque
import csv
import math
from pathlib import Path
import re

from horizon_distance import stamp_ns
from local_detour import wrapped


def bridge_frames(source):
    """Check the installed bridge's axis convention, not the name of the host."""
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    code = re.sub(r"\s+", "", code)
    for assignment in (
        'leg_odom_data.header.frame_id="odom";',
        'leg_odom_data2.pose=leg_odom_data.pose;',
        'imu_msg.header.frame_id="base_link";',
        'leg_odom_data.pose.pose.position.x=robot_state->pos_world[0];',
        'leg_odom_data.pose.pose.position.y=robot_state->pos_world[1];',
    ):
        if assignment not in code:
            raise ValueError("本机里程计源码与已核对的 Lite3 版本不同，请检查 "+assignment)
    for name in ("leg_odom_trans", "leg_odom_transform"):
        if all(name+field in code for field in (
                '.header.frame_id="odom";', '.child_frame_id="base_link";',
                '.transform.translation.x=leg_odom_data.pose.pose.position.x;',
                '.transform.translation.y=leg_odom_data.pose.pose.position.y;')):
            return "odom", "base_link"
    raise ValueError("未确认厂商里程计参考系和机体系。不能用空坐标系试走")


def endpoint_ids(node, native=False):
    """Bind each stream to exactly one stable vendor endpoint."""
    result = []
    for name, kind in (("/leg_odom", "geometry_msgs/msg/PoseWithCovarianceStamped"),
                       ("/leg_odom2", "nav_msgs/msg/Odometry"), ("/imu/data", "sensor_msgs/msg/Imu")):
        if native and name=="/leg_odom":
            continue
        sources = node.get_publishers_info_by_topic(name)
        if len(sources) != 1:
            raise ValueError(name+" 需要唯一的厂商发布者")
        src = sources[0]
        if (src.node_namespace.rstrip("/") or src.node_name != "motion_receiver"
                or src.topic_type != kind or not any(src.endpoint_gid)):
            raise ValueError(name+" 来源不是已核对的 /motion_receiver")
        result.append(bytes(src.endpoint_gid))
    return tuple(result)


def check_bridge(node, observed=("", "")):
    if all(observed):
        return observed, endpoint_ids(node, native=True)
    cpp = Path.home()/"lite_cog_ros2/transfer/src/transfer/src/Jetson2Motion.cpp"
    frames = bridge_frames(cpp.read_text(encoding="utf-8", errors="replace"))
    return frames, endpoint_ids(node)


class PoseMatch:
    """The vendor timestamps /leg_odom first, then copies its pose to /leg_odom2."""
    def __init__(self, frames):
        self.parent, self.body = frames
        self.pending = [deque(maxlen=8), deque(maxlen=8)]
        self.last = [0, 0]
        self.names = None
        self.count = 0
        self.last_pair = 0

    def receive(self, index, msg):
        stamp = stamp_ns(msg.header)
        if stamp <= self.last[index]:
            raise ValueError("两路里程计有零、重复或倒退时间戳")
        self.last[index] = stamp
        if index == 0:
            if msg.header.frame_id != self.parent:
                raise ValueError("/leg_odom 的实测参考系缺失或变化")
        else:
            names = (msg.header.frame_id, msg.child_frame_id)
            if (names[0] not in ("", self.parent) or names[1] not in ("", self.body)
                    or (self.names is not None and names != self.names)):
                raise ValueError("/leg_odom2 的坐标系与厂商定义冲突或发生变化")
            self.names = names
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        coord = p.x, p.y, p.z, q.x, q.y, q.z, q.w
        if not all(math.isfinite(n) for n in coord) or not .98 < sum(n*n for n in coord[3:]) < 1.02:
            raise ValueError("厂商里程计位姿无效")
        other = self.pending[1-index]
        for i in range(len(other)-1, -1, -1):
            ts, xyz, old = other[i]
            delta = stamp-ts if index else ts-stamp
            if not 0 <= delta <= 2_000_000:
                continue
            if xyz != coord:
                raise ValueError("两路同期里程计的位姿不一致")
            del other[i]
            self.count += 1
            self.last_pair = min(stamp, ts)
            return old if index else msg
        self.pending[index].append((stamp, coord, msg))
        return None


def stop_evidence(samples, now_ns):
    """Samples are ROS timestamps and measured relative pivot poses after zero."""
    if len(samples) < 10 or not 0 <= now_ns-samples[-1][0] <= 80_000_000:
        return False
    t = samples[-1][0]
    tail = [row for row in samples if row[0] >= t-500_000_000]
    if (len(tail) < 10 or t-tail[0][0] < 350_000_000 or
            any(not 0 < b[0]-a[0] <= 80_000_000 for a,b in zip(tail,tail[1:]))):
        return False
    _, x0, y0, h0 = tail[-1]
    return all(math.hypot(x-x0, y-y0) <= .012 and abs(wrapped(h-h0)) <= 1.
               for _,x,y,h in tail)


class CruiseFeedback:
    """Validate onboard sensor pairs and log each encounter, with no end point."""
    def __init__(self, ctl, frames, endpoints, native=False):
        self.native = native
        self.boxes = False
        self.ctl, self.nav = ctl, ctl.mission
        self.pair = PoseMatch(frames)
        self.endpoints = endpoints
        self.imu_frame = None
        self.phase = None
        self.fault = ""
        self.zero_ns = None
        self.stops = []
        self.stable = False

    def reject(self, why):
        self.fault = self.fault or str(why)
        self.ctl.guard.stop(self.fault)

    def graph(self, node, names):
        try:
            if names != ["/motion_sender"] or node.count_publishers("/cmd_vel_corrected"):
                raise ValueError("速度接收端变化或另有校正速度发布者")
            if endpoint_ids(node,self.native) != self.endpoints:
                raise ValueError("里程计或 IMU 发布端已更换")
        except (RuntimeError, ValueError) as exc:
            self.reject(exc)

    def imu(self, msg, ros_ns, now):
        if (not msg.header.frame_id or (not self.native and msg.header.frame_id != self.pair.body)
                or self.imu_frame not in (None,msg.header.frame_id)):
            self.reject("IMU 与里程计机体系不一致")
            return
        self.imu_frame = msg.header.frame_id
        if self.zero_ns is None:
            self.ctl.imu(msg, ros_ns, now)

    def motion(self, index, msg, ros_ns, now):
        try:
            if self.native:
                if index!=1 or (msg.header.frame_id,msg.child_frame_id)!=(self.pair.parent,self.pair.body):
                    raise ValueError("原生里程计坐标系发生变化")
                actual = msg
                self.pair.count += 1
            else:
                actual = self.pair.receive(index, msg)
            if actual is None or self.imu_frame is None:
                return
            if self.zero_ns is None:
                self.ctl.odom(actual, ros_ns, now, matched_body=None if self.native else self.imu_frame)
            elif self.nav.anchor is not None:
                from walk_until_1m import odometry_pose
                stamp = self.ctl.motion_stamp("odom", actual)
                if self.zero_ns < stamp <= ros_ns and ros_ns-stamp <= 80_000_000:
                    pose = odometry_pose(actual, self.nav.front_offset)
                    self.stops.append((stamp, *self.nav.relative(pose)))
        except ValueError as exc:
            self.reject(exc)

    def observe(self, item, ros_ns, now):
        nav, ctl = self.nav, self.ctl
        # Only *before* first arming. Discard a weak initial coverage frame
        # and start the full consecutive-frame check over. Do not revive a
        # stopped controller, mask bad timestamps, or resume after moving.
        result=item[-1]
        if (self.boxes and ctl.guard.state=="WAITING" and nav.t0 is None
                and result.coverage_problem=="insufficient depth coverage of path"
                and result.ground_plane is not None and result.layer_check
                and result.forward_m is None and item[1]>now
                and ctl.camera in (None,(item[0].frame_id,item[3]))):
            ctl.camera=(item[0].frame_id,item[3])
            g=ctl.guard
            if g.fresh("depth",stamp_ns(item[0]),ros_ns,now):
                g.expires["depth"]=min(g.expires["depth"],item[1])
                g.ready_since=None
                g.clear_frames=ctl.clear_count=0
                ctl.ready=ctl.last_clear=False
                ctl.summary="起步前静止复核通道，等待连续有效帧"
            return
        ctl.depth(item, ros_ns, now)
        if ctl.monitor or ctl.guard.state == "STOPPED" or self.phase == nav.phase:
            return
        previous, self.phase = self.phase, nav.phase
        if nav.phase == "BRAKE":
            print("遇障，停车复核。前缘距离 %.2f m"%item[-1].forward_m, flush=True)
        elif nav.phase == "LOOK_OUT":
            print("选择%s侧通道"%("右" if nav.side > 0 else "左"), flush=True)
        elif nav.phase == "CRUISE" and previous == "RESTORE":
            print("第 %d 次绕障完成，已回线，继续前进"%nav.completed, flush=True)

    def ready(self):
        return not self.fault and self.pair.count >= (1 if self.native else 10) and self.imu_frame is not None

    def tick(self, now, link, competing):
        # Do not start the arming interval before the first consistent batch.
        # Waiting is only possible at initial standstill. The same lack of a
        # link while moving trips the original latched stop immediately.
        if not self.ready() and self.ctl.guard.state=="WAITING":
            self.ctl.summary = "静止等待里程计和 IMU 核对，已收 %d 组"%self.pair.count
        return self.ctl.tick(now,link and self.ready(),competing)

    def report(self, directory):
        if self.stops:
            with (directory/"stop_odom.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("stamp_ns","x_right_m","y_forward_m","heading_right_deg"))
                writer.writerows(self.stops)
        short = self.nav.task=="step"
        result = ["只读预检，未发运动指令" if self.ctl.monitor else
                  ("短程直行结束" if short else "连续巡航结束"),
                  self.ctl.guard.reason or "异常退出，请现场确认停稳",
                  "%s %d 组，%s纵向位置 %.2f m" %
                  ("原生位姿" if self.native else "两路位姿配对", self.pair.count,
                   "" if short else "已回线 %d 次，"%self.nav.completed, self.nav.y)]
        if not self.ctl.monitor:
            result.append("停车后里程计%s，请现场确认"%("已稳定" if self.stable else "尚未确认稳定"))
        if self.fault and self.fault != self.ctl.guard.reason:
            result.append(self.fault)
        text = "\n".join(result)
        (directory/"cruise.txt").write_text(text+"\n", encoding="utf-8")
        print(text, flush=True)
