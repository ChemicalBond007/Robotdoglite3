#!/usr/bin/env python3
"""Lite3 navigation and continuous cruise. No speed publisher without both --walk and a typed confirmation."""
import argparse
from collections import deque
import csv
import math
from pathlib import Path
import signal
import struct
import sys
import time
import zlib

from horizon_distance import CalibratedDepthStream, describe, stamp_ns
from lab_mission import LabMission, TASKS
from lab_setup import load_settings
from lite3_ros import PERIOD, FORWARD_MPS
from walk_until_1m import DetourGuard, odometry_pose

CMD = "/cmd_vel"


def subscribers(node):
    # A CLI echo or a bag recorder must not keep the motion link alive.
    return [info.node_namespace.rstrip("/") + "/" + info.node_name
            for info in node.get_subscriptions_info_by_topic(CMD)
            if info.topic_type == "geometry_msgs/msg/Twist"]


def valid_receiver(name):
    excluded = ("_ros2cli", "rosbag", "lite3_lab_", "rqt_", "rviz", "_NODE_NAME_UNKNOWN_")
    return bool(name and name.rsplit("/", 1)[-1] and not name.rsplit("/", 1)[-1].startswith(excluded))


def save_map(path, rgb):
    """Use only stdlib and NumPy on the Jetson."""
    def chunk(kind, data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data))
    image = rgb.repeat(3,axis=0).repeat(3,axis=1)
    h,w = image.shape[:2]
    rows = b"".join(b"\x00"+row.tobytes() for row in image)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))
                     +chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b""))


class LabControl:
    """Synchronize sensor samples, keep a bounded course and collect a compact trace."""
    def __init__(self, mission, now, monitor=False, start_turn=False, motion_time=None):
        self.mission = mission
        self.motion_time = motion_time
        self.monitor = monitor
        self.start_turn = bool(start_turn and mission.task in ("go","cruise") and not monitor)
        self.guard = DetourGuard(now)
        self.poses = []
        self.frames = None
        self.camera = None
        self.count = 0
        self.start_pose = None
        self.summary = "等待同帧深度与相机内参"
        self.rows = deque(maxlen=12000) if mission.task=="cruise" else []
        self.max_skew = 0.
        self.last_clear = False
        self.turn_only = False
        self.clear_count = 0
        self.ready = False
        self.stationary = True

    def motion_stamp(self, topic, msg):
        stamp = stamp_ns(msg.header)
        return self.motion_time.convert(topic,stamp) if self.motion_time else stamp

    def imu(self, msg, ros_ns, now):
        acc = msg.linear_acceleration
        if not all(math.isfinite(f) for f in (acc.x, acc.y, acc.z)):
            self.guard.stop("IMU 加速度无效")
            return
        try:
            stamp = self.motion_stamp("imu",msg)
        except ValueError as exc:
            self.guard.stop(str(exc))
            return
        self.guard.fresh("imu",stamp,ros_ns,now)

    def odom(self, msg, ros_ns, now, matched_body=None):
        try:
            pose = odometry_pose(msg,self.mission.front_offset)
            stamp = self.motion_stamp("odom",msg)
            if matched_body is not None:
                # Only cruise feedback supplies a verified named pose. Do
                # not substitute a name on an anonymous Odometry message.
                if (hasattr(msg, "child_frame_id") or matched_body != "base_link"
                        or msg.header.frame_id != "odom"):
                    raise ValueError("两路里程计的参考系不符")
                frames = (msg.header.frame_id, matched_body)
            else:
                frames = (msg.header.frame_id,msg.child_frame_id)
            if not frames[1] or (self.frames is not None and frames!=self.frames):
                raise ValueError("里程计坐标系缺失或改变")
        except ValueError as exc:
            self.guard.stop(str(exc))
            return
        self.frames = frames
        if self.guard.fresh("odom",stamp,ros_ns,now):
            self.poses.append((stamp,pose))
            del self.poses[:-128]

    def rejected_depth(self, stamp, result, now):
        """Record the first rejected exposure, without reusing an older clear pose."""
        g=self.guard
        self.last_clear=self.ready=False
        self.clear_count=0
        self.summary="{} {} | 已拒绝当前帧，锁停".format(result.state,describe(result))
        self.rows.append((stamp,"",round(now-g.started,4),result.state,result.forward_m,
                          "","","","STOPPED","STOP",0,result.coverage_problem or result.reason,
                          g.reason,0.,0.))

    def depth(self, received, ros_ns, now):
        header,expiry,raw,k,result = received
        g, nav = self.guard,self.mission
        if g.state=="STOPPED":
            return
        stamp = stamp_ns(header)
        camera = (header.frame_id,k)
        if self.camera is not None and self.camera != camera:
            g.stop("深度相机坐标系或内参改变")
            self.rejected_depth(stamp,result,now)
            return
        self.camera = camera
        g.depth(result,stamp,ros_ns,now)
        if g.state=="STOPPED":
            self.rejected_depth(stamp,result,now)
            return
        g.expires["depth"] = min(expiry,g.expires["depth"])
        if now>=g.expires["depth"]:
            g.stop("深度结果超时")
            self.rejected_depth(stamp,result,now)
            return
        nearest = min(self.poses,key=lambda v:abs(v[0]-stamp)) if self.poses else None
        if nearest is None or abs(nearest[0]-stamp)>150_000_000:
            if g.state=="FORWARD":
                g.stop("里程计与深度不同步")
                self.rejected_depth(stamp,result,now)
            else:
                g.ready_since = None
                g.clear_frames = self.clear_count = 0
                self.summary = "等待深度与里程计对齐（≤150 ms）"
            return
        odom_stamp,pose = nearest
        self.max_skew = max(self.max_skew,abs(odom_stamp-stamp)*1e-6)
        self.count += 1
        self.last_clear = (turn_clear(nav,raw,k,result) if self.turn_only else result.state=="CLEAR")
        self.clear_count = self.clear_count+1 if self.last_clear else 0
        if self.start_pose is None:
            self.start_pose = nav.anchor = pose
        x,y,heading = nav.relative(pose)
        if math.hypot(x,y)>.04 or abs(heading)>3:
            self.stationary=False
        if nav.task=="stop20":
            nav.observe_target(raw,k,result,pose,now,(ros_ns-stamp)*1.e-9,
                               g.state=="FORWARD",self.monitor)
            if nav.phase=="STOP":
                g.stop(nav.reason)
        elif self.monitor:
            nav.record_view(raw,k,result,pose,now)
        elif nav.t0 is None and (not self.stationary or (not self.last_clear and not self.start_turn)):
            nav.record_view(raw,k,result,pose,now)
            g.stop("起步时通道受阻或机身未静止")
        elif nav.t0 is None and g.state=="FORWARD" and self.last_clear and self.clear_count<5:
            # A single clear frame right after a blocked view must not start a drive.
            nav.record_view(raw,k,result,pose,now)
            g.stop("起步通道状态变化，需复核")
        elif g.state=="FORWARD":
            nav.update(raw,k,result,pose,now)
            if nav.phase=="STOP":
                g.stop(nav.reason)
        action = ("只读检查" if self.monitor else g.reason if g.state=="STOPPED" else
                  "等待起步检查" if nav.t0 is None else "静止复核障碍" if nav.start_hit is not None else
                  "等待机身停稳" if nav.settle_pose is not None else nav.descriptions[nav.phase])
        self.summary = ("{} {} | X {:+.2f} Y {:+.2f} m 右转 {:+.1f}° | {}"
                        .format(result.state,describe(result),x,y,heading,action))
        if nav.task=="stop20":
            self.summary = "20 cm | {} | {}".format(nav.note,action)
        self.rows.append((stamp,odom_stamp,round(now-g.started,4),result.state,
                          nav.gap if nav.task=="stop20" else result.forward_m,
                          x,y,heading,g.state,nav.phase,nav.side,result.coverage_problem or result.reason,
                          g.reason,*(nav.command if g.state=="FORWARD" and not self.monitor else (0.,0.))))

    def tick(self, now, link, competing):
        g,nav = self.guard,self.mission
        g.tick(now,link,competing)
        if g.state=="FORWARD" and self.monitor:
            frames = nav.samples if nav.task=="stop20" else self.clear_count
            self.ready = frames>=5 and self.stationary
        if g.state!="FORWARD" or self.monitor:
            return 0.,0.
        if nav.t0 is not None and now-nav.t0>=nav.timeout:
            g.stop("超过任务时长")
            return 0.,0.
        if nav.task=="stop20":
            from stop20 import SPEED
            nav.brake_if_due(now)
            if nav.phase=="STOP":
                g.stop(nav.reason)
                return 0.,0.
            if nav.command not in ((0.,0.),(SPEED,0.)) or (nav.command[0] and nav.t0 is None):
                g.stop("前向停车指令异常")
                return 0.,0.
            return nav.command
        speed,yaw = nav.command
        if nav.task=="step" and (yaw or speed not in (0.,FORWARD_MPS)):
            g.stop("短程直行禁止转向或变速")
            return 0.,0.
        if not (0<=speed<=FORWARD_MPS and abs(yaw)<=24.) or (speed and not self.last_clear):
            g.stop("速度超限或前方受阻")
            return 0.,0.
        return float(speed),-math.radians(float(yaw))

    def save(self, folder):
        # Explicit final stop intent, even if no new camera frame arrived.
        with (folder/"trace.csv").open("w",encoding="utf-8-sig",newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("depth_ns","odom_ns","elapsed_s","depth_state","hit_m","x_right_m","y_forward_m",
                             "heading_right_deg","guard","phase","side","depth_reason","stop_reason",
                             "planned_mps","planned_right_deg_s"))
            writer.writerows(self.rows)
            writer.writerow(("","",round(time.monotonic()-self.guard.started,4),"","",self.mission.x,
                             self.mission.y,self.mission.heading,"STOPPED","STOP",0,"",self.guard.reason,0.,0.))
        (folder/"result.txt").write_text(self.guard.reason+"\n"+self.summary+"\n",encoding="utf-8")
        if self.mission.trail:
            save_map(folder/"map.png",self.mission.map_rgb())


def turn_clear(nav,raw,k,result):
    """Veto any measured obstruction within the full rotation footprint, including side hits."""
    if result.state not in ('CLEAR','DANGER') or result.ground_plane is None or result.coverage_problem:
        return False
    from corridor_geometry import _rays, MIN_HEIGHT_MM, EPS_M
    import numpy as np
    cal=nav.cal
    rr,rf,ru=_rays(k,cal)
    z=raw.astype(np.float32)*.001
    right=cal.camera_right_m+rr*z
    forward=cal.camera_forward_m+rf*z
    near=(raw>0)&(raw<65535)&(right**2+(forward+nav.front_offset)**2<=nav.turn_margin**2)
    if not near.any():
        return True
    h=result.ground_plane.height_above(right[near],forward[near],cal.camera_height_m+ru[near]*z[near])
    return bool(np.isfinite(h).all() and not (h>=MIN_HEIGHT_MM*.001-EPS_M).any())

def confirm(node, rclpy, read_answer=None):
    end = time.monotonic()+2.
    while rclpy.ok() and time.monotonic()<end:
        rclpy.spin_once(node,timeout_sec=.1)
    names = subscribers(node)
    print("/cmd_vel 订阅者", names or "无")
    if node.count_publishers(CMD) or len(names)!=1 or not valid_receiver(names[0]):
        raise RuntimeError("需确认唯一的厂商速度接收节点，并停止其它速度发布、监听或录包。")
    print("核对以上节点确实是厂商底盘接收端。只在平整封闭空场测试，清空侧后方，手柄急停有人值守。")
    print("确认已核对坐标方向、制动、手动接管和失联停车。继续请输入 WALK "+names[0],flush=True)
    answer=read_answer(names[0]) if read_answer else sys.stdin.readline()
    if answer.strip() != "WALK "+names[0]:
        raise RuntimeError("取消。本次未创建速度发布器。")
    return names[0]


def run(args, settings, hands=None):
    import rclpy
    from motion_time import MotionTime
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    cal,front,radius = settings
    if hands is not None and (not args.walk or not hands.walk or args.mode!="hand"):
        raise ValueError("手势输入与运动模式不匹配")
    cruise = args.mode == "cruise"
    short_test = getattr(args,"short_test",False)
    triangle = getattr(args,"triangle",False)
    cone = getattr(args,"cone",False)
    if cone and not triangle:
        raise ValueError("路锥模式需要三角绕行")
    if triangle and (short_test or not cruise or not getattr(args,"boxes",False) or args.start_turn):
        raise ValueError("三角绕行仅用于落地纸箱，须从空通道起步")
    if short_test and (not cruise or not getattr(args,"boxes",False) or args.start_turn):
        raise ValueError("短程核对仅用于 boxes 空场直行，禁止起步转向")
    rgb = args.mode=="hand" and getattr(args,"onboard_rgb",False)
    turn_only = rgb and getattr(args,"turn_only",False)
    if rgb and args.walk and hands is None:
        raise ValueError("缺少机载手势输入")
    if cruise or rgb:
        from cruise_feedback import CruiseFeedback, check_bridge, stop_evidence
        from geometry_msgs.msg import PoseWithCovarianceStamped
        if args.odom_topic != "/leg_odom2":
            raise ValueError("连续巡航使用厂商里程计话题")
    if cruise:
        if cone:
            from cone_detour import ConeMission
            mission = ConeMission(cal,radius,front,args.base_cm)
        elif triangle:
            from triangle_detour import TriangleMission
            mission = TriangleMission(cal,radius,front)
        else:
            mission = LabMission(cal, radius, front, "step" if short_test else "cruise")
        from depth_fast import prepare
        assessment = prepare()
        if getattr(args,"boxes",False):
            from functools import partial
            assessment=partial(assessment,boxes=True)
            if cone:
                print("仅限封闭无人平地，前方单个直立居中路锥，确认底座长宽均不超过 %.1f cm。"%args.base_cm)
                print("按底座外接圆留余量，横移达到 85 cm 时请求停车。")
            else:
                print("落地纸箱场地模式。只适用于平整封闭、无人场地，障碍从地面连续向上。")
            print("有悬空物、桌沿、低横杆、反光玻璃、台阶或动态目标时请退出。")
        if short_test:
            print("空场短程核对，目标直行 0.50 m，遇障即停，不转向。实际停距需现场核对。")
        elif triangle:
            print("三角绕行，遇障选边，斜出、斜回、回正后继续直行。Ctrl+C 停止。")
        else:
            print("直行，遇障选边绕行，回线后继续。Ctrl+C 停止。")
    elif args.mode=="stop20":
        from stop20 import Stop20Mission
        mission=Stop20Mission(cal,radius,front,args.coast_cm)
        if args.walk and mission.coast is None:
            raise ValueError("缺少相同地面、步态和 5 cm/s 下从发零速至停稳的实测前移量")
        print("仅限静态单障。目标为停稳后前缘 20 cm，视野异常时提前停止。")
        if args.walk:
            print("请求 5 cm/s，实测制动余程 %.2f cm。核实足端前伸、近距视野和手柄急停。"%args.coast_cm)
    else:
        mission = LabMission(cal,radius,front,"step" if args.mode in ("check","hand") else args.mode)
    monitor = not args.walk
    print("只读预检，无速度发布" if monitor else "准备执行 "+("手势点动" if hands else mission.title),flush=True)
    if args.start_turn:
        print("已允许起点遇障时原地选路。须人工确认整个转身范围及侧后方净空。",flush=True)
    log_mode="boxstep" if short_test else "cone" if cone else "triangle" if triangle else args.mode
    directory=Path("runs")/("{}-{}-{}".format(time.strftime("%Y%m%d-%H%M%S"),log_mode,time.time_ns()%1000000))
    directory.mkdir(parents=True)
    rclpy.init(args=[])
    node = rclpy.create_node("lite3_lab_mission")
    publisher = stream = ctl = feedback = None
    handlers = {}
    sent = False
    zero = Twist()
    ros_clock = node.get_clock()
    def interrupt(signum,frame):
        why = "收到 "+signal.Signals(signum).name
        ctl.guard.stop(why)
    try:
        if cruise or rgb:
            observed=set()
            probe=node.create_subscription(Odometry,"/leg_odom2",
                lambda m:observed.add((m.header.frame_id,m.child_frame_id)),qos_profile_sensor_data)
            discovery_end = time.monotonic()+2.
            while rclpy.ok() and time.monotonic()<discovery_end:
                rclpy.spin_once(node,timeout_sec=.1)
            node.destroy_subscription(probe)
            if len(observed)!=1:
                raise ValueError("未收到 /leg_odom2 或坐标系变化")
            frames=observed.pop()
            bridge = check_bridge(node,frames)
            print("使用原生里程计" if all(frames) else "交叉核对 /leg_odom 和 /leg_odom2",bridge[0])
            if (subscribers(node) != ["/motion_sender"] or node.count_publishers(CMD)
                    or node.count_publishers("/cmd_vel_corrected")):
                raise RuntimeError("请检查厂商接收端及两个速度话题，发现冲突或缺少订阅")
        receiver = confirm(node,rclpy,hands.confirm if hands else None) if args.walk else None
        if rgb and monitor:
            args.rgb_feed.fresh()
        if hands:
            hands.open()
        # Hand control uses the same paired sensors and guard, never the automatic planner.
        ctl = LabControl(mission,time.monotonic(),monitor or hands is not None,args.start_turn,
                         MotionTime(ros_clock))
        ctl.turn_only = turn_only
        g = ctl.guard
        if cruise or rgb:
            feedback = CruiseFeedback(ctl, *bridge, native=all(frames))
            feedback.boxes=cruise and getattr(args,"boxes",False)
        for sig in (signal.SIGINT,signal.SIGTERM,getattr(signal,"SIGHUP",None)):
            if sig is None:
                continue
            handlers[sig]=signal.signal(sig,interrupt)
        on_depth_error = lambda why:g.stop("深度失效 "+why)
        if rgb and hasattr(args.rgb_feed,'depth_stream'):
            stream = args.rgb_feed.depth_stream(node,cal,on_depth_error)
        else:
            stream = CalibratedDepthStream(node,cal,on_depth_error,
                                           **({"assess":assessment} if cruise else {}))
        motion = feedback if feedback is not None else ctl
        node.create_subscription(Imu,"/imu/data",
            lambda m:motion.imu(m,ros_clock.now().nanoseconds,time.monotonic()),qos_profile_sensor_data)
        if feedback is not None:
            if not feedback.native:
                node.create_subscription(PoseWithCovarianceStamped,"/leg_odom",
                    lambda m:feedback.motion(0,m,ros_clock.now().nanoseconds,time.monotonic()),qos_profile_sensor_data)
            node.create_subscription(Odometry,"/leg_odom2",
                lambda m:feedback.motion(1,m,ros_clock.now().nanoseconds,time.monotonic()),qos_profile_sensor_data)
        else:
            node.create_subscription(Odometry,args.odom_topic,
                lambda m:ctl.odom(m,ros_clock.now().nanoseconds,time.monotonic()),qos_profile_sensor_data)
        if args.walk:
            publisher=node.create_publisher(Twist,CMD,QoSProfile(depth=1))
        due = report = check_link = 0.
        link = competing = False
        names = []
        while rclpy.ok() and g.state!="STOPPED":
            rclpy.spin_once(node,timeout_sec=min(PERIOD,max(0.,due-time.monotonic())))
            pair=stream.poll()
            if pair is not None:
                if feedback is not None:
                    feedback.observe(pair,ros_clock.now().nanoseconds,time.monotonic())
                    if short_test and (pair[-1].state!="CLEAR" or pair[-1].coverage_problem):
                        feedback.reject("短程空场核对发现障碍或视野不足")
                    if triangle and monitor and pair[-1].forward_m is not None:
                        feedback.reject("三角绕行起步预检出现近点，须现场核对")
                else:
                    ctl.depth(pair,ros_clock.now().nanoseconds,time.monotonic())
                if hands and turn_only and ctl.count and not ctl.last_clear:
                    g.stop("转身范围受阻或视野不足")
                elif hands and not turn_only and pair[-1].state!="CLEAR":
                    g.stop("手势点动要求前方通道畅通")
            now=time.monotonic()
            if g.state=="STOPPED":
                break
            if now<due:
                continue
            if now>=check_link:
                names=subscribers(node)
                if feedback is not None:
                    feedback.graph(node,names)
                check_link=now+.15
            writers=node.count_publishers(CMD)
            if rgb and (node.count_publishers("/simple_cmd") or node.count_publishers("/complex_cmd")):
                feedback.reject("另有底盘指令发布者")
            if feedback is not None and node.count_publishers("/cmd_vel_corrected"):
                feedback.reject("检测到校正速度发布端")
            if feedback is not None and monitor and writers:
                feedback.reject("预检中出现其它速度发布端")
            if monitor:
                link=True
                competing=False
            else:
                competing=writers>1
                link=writers==1 and names==[receiver] and publisher.get_subscription_count()==1
            now=time.monotonic()
            if sent and now-due>.15:
                g.stop("速度控制循环超时")
            due=now+PERIOD
            if rgb and monitor:
                args.rgb_feed.drain()
            vx,wz=motion.tick(now,link,competing)
            if hands and g.state!="STOPPED":
                try:
                    vx,wz=hands.poll(now,ctl)
                    if turn_only and vx:
                        g.stop("仅转向模式禁止直行")
                    if not (0<=vx<=FORWARD_MPS and abs(wz)<=math.radians(15)
                            and not (vx and wz) and (not (vx or wz) or (link and ctl.last_clear))):
                        g.stop("手势指令越界或感知失效")
                except (ValueError,RuntimeError,OSError) as exc:
                    g.stop(str(exc))
            if publisher is not None and g.state=="FORWARD":
                cmd=Twist()
                cmd.linear.x=vx
                cmd.angular.z=wz
                sent=True
                if g.state=="FORWARD":
                    publisher.publish(cmd)
            if now>=report and not hands:
                print("{} | {} 帧 配对最大误差 {:.0f} ms | {}".format(
                    ctl.summary,ctl.count,ctl.max_skew,g.state),flush=True)
                report=now+(.3 if args.mode=="stop20" else 1.)
            if monitor and now-g.started>=args.seconds:
                print("坐标系",ctl.frames,"机身静止",ctl.stationary,"速度订阅",names,"速度发布数",writers)
                if args.mode=="stop20":
                    ctl.ready = ctl.ready and not writers and now<g.expires.get("depth",0.)
                    g.stop("静态目标测距完成，请用尺核对。未试走" if ctl.ready else "未确认稳定静态目标")
                    break
                ctl.ready = (ctl.ready and g.state=="FORWARD" and (feedback is None or feedback.ready())
                             and not writers and len(names)==1 and valid_receiver(names[0])
                             and now<g.expires.get("depth",0.) and ctl.last_clear)
                g.stop("预检通过，仍需人工核对接收节点和方向" if ctl.ready else
                       "预检未通过，请检查通道、话题、时间戳和速度接收节点")
        if not rclpy.ok():
            g.stop("ROS 已关闭")
    finally:
        try:
            if sent and publisher is not None and rclpy.ok():
                for _ in range(10):
                    publisher.publish(zero)
                    if feedback is not None and feedback.zero_ns is None:
                        feedback.zero_ns = ros_clock.now().nanoseconds
                    time.sleep(PERIOD)
                if feedback is not None and rclpy.ok():
                    # All ten zero requests have already been sent. Require new
                    # measured poses, not the final zero row of the command log.
                    until=time.monotonic()+1.25
                    while rclpy.ok() and not feedback.fault and time.monotonic()<until:
                        rclpy.spin_once(node,timeout_sec=.02)
                    feedback.graph(node,subscribers(node))
                    if not rclpy.ok() or node.count_publishers(CMD)!=1:
                        feedback.reject("停车时控制链路改变")
                    feedback.stable=stop_evidence(feedback.stops,ros_clock.now().nanoseconds)
        finally:
            if stream is not None:
                stream.close()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            for sig,handler in handlers.items():
                signal.signal(sig,handler)
            if ctl is not None:
                ctl.save(directory)
                if feedback is not None and not rgb:
                    feedback.report(directory)
                    if triangle:
                        mission.save_turns(directory)
                if feedback is not None and rgb and sent:
                    print("手势退出后里程计", "已稳定" if feedback.stable else "未确认停稳，请现场检查")
                if hands:
                    with (directory/"hand.csv").open("w",encoding="utf-8-sig",newline="") as f:
                        writer=csv.writer(f)
                        writer.writerow(("elapsed_s","sign","phase","requested_x_mps","requested_yaw_rad_s"))
                        writer.writerows(hands.log)
                print(ctl.guard.reason or "异常退出，现场请立即确认停稳", "记录",directory,flush=True)
    if args.mode=="stop20":
        return (ctl.ready and g.reason.startswith("静态目标测距完成")) if monitor else mission.braked
    if feedback is not None and not monitor:
        if short_test:
            return mission.arrived and feedback.stable and not feedback.fault
        return g.reason == "收到 SIGINT" and feedback.stable and not feedback.fault
    return (ctl.ready and g.reason.startswith("预检通过")) if monitor else mission.arrived


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("mode",choices=("check","step","go","stop20","cruise"),nargs="?",default="check")
    parser.add_argument("--coast-cm",type=float,help="stop20 同速实测零速指令至停稳的前移量，厘米")
    parser.add_argument("--walk",action="store_true",help="向已核对的底盘请求运动，需现场输入确认")
    parser.add_argument("--boxes",action="store_true",help="仅限空旷平地上的静态落地箱体")
    parser.add_argument("--short-test",action="store_true",help="仅用于 boxes，按同一传感器链路核对空场直行 0.50 m")
    parser.add_argument("--triangle",action="store_true",help="仅用于 boxes，依据实测通道和航向走两条斜边回线")
    parser.add_argument("--cone",action="store_true",help="单路锥，保留底座外接圆")
    parser.add_argument("--base-cm",type=float,help="实地确认的路锥底座较长边上限，厘米，默认 40")
    parser.add_argument("--start-turn",action="store_true",help="仅 go 或 cruise 的 --walk，已确认侧后方净空时允许起步原地选路")
    parser.add_argument("--odom-topic",default="/leg_odom2")
    parser.add_argument("--seconds",type=int,default=8,choices=range(3,61),metavar="3..60")
    args=parser.parse_args()
    if args.boxes and args.mode!="cruise":
        parser.error("--boxes 仅用于连续巡航")
    if args.short_test and (not args.boxes or args.start_turn):
        parser.error("--short-test 只能用于 boxes，禁止同时指定 --start-turn")
    if args.triangle and (not args.boxes or args.start_turn or args.short_test):
        parser.error("--triangle 只能用于 boxes，禁止同时指定 --start-turn 或 --short-test")
    if args.cone:
        if not args.triangle:
            parser.error("--cone 仅支持三角绕行")
        if args.base_cm is None:
            args.base_cm=40.
        if not 25.<=args.base_cm<=55.:
            parser.error("请核实路锥底座较长边的上限，单位厘米")
    elif args.base_cm is not None:
        parser.error("--base-cm 仅限路锥模式")
    if args.coast_cm is not None and (args.mode!="stop20" or not args.walk):
        parser.error("--coast-cm 只适用于 stop20 运动测试")
    if args.mode=="stop20" and args.walk and args.coast_cm is None:
        parser.error("缺少 5 cm/s 实测刹车余程。无实测值请仅运行 bash lab.sh stop20")
    if args.start_turn and (args.mode not in ("go","cruise") or not args.walk):
        parser.error("--start-turn 只用于 go 或 cruise 的 --walk")
    if args.walk and args.mode=="check":
        parser.error("check 永远只读")
    try:
        settings=load_settings(Path.cwd())
        if (args.short_test or args.triangle) and args.walk:
            # A failed static check must not even reach the operator prompt.
            # A fresh process keeps the Foxy context and outstanding depth
            # callbacks completely separate from the later operator session.
            import subprocess
            check=[sys.executable,"-B","-u",str(Path(__file__).resolve()),"cruise","--boxes",
                   "--triangle" if args.triangle else "--short-test",
                   "--seconds",str(max(8,args.seconds))]
            if args.cone:
                check.extend(["--cone","--base-cm",str(args.base_cm)])
            if subprocess.run(check,stdin=subprocess.DEVNULL).returncode!=0:
                print("静止预检未通过，取消。未创建速度发布器。")
                return 1
            if load_settings(Path.cwd())!=settings:
                raise ValueError("预检后标定已变，取消测试")
        return 0 if run(args,settings) else 1
    except (ImportError,OSError,ValueError,RuntimeError) as exc:
        print("没有完成任务。",exc,"\n如无标定，请先运行 bash lab.sh setup",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
