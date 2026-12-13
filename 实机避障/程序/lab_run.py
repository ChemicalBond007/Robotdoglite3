#!/usr/bin/env python3
"""Short-range Lite3 experiment. No speed publisher without both --walk and a typed confirmation."""
import argparse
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
    def __init__(self, mission, now, monitor=False, start_turn=False):
        self.mission = mission
        self.monitor = monitor
        self.start_turn = bool(start_turn and mission.task=="go" and not monitor)
        self.guard = DetourGuard(now)
        self.poses = []
        self.frames = None
        self.camera = None
        self.count = 0
        self.start_pose = None
        self.summary = "等待同帧深度与相机内参"
        self.rows = []
        self.max_skew = 0.
        self.last_clear = False
        self.clear_count = 0
        self.ready = False
        self.stationary = True

    def imu(self, msg, ros_ns, now):
        acc = msg.linear_acceleration
        if not all(math.isfinite(f) for f in (acc.x, acc.y, acc.z)):
            self.guard.stop("IMU 加速度无效")
            return
        self.guard.fresh("imu",stamp_ns(msg.header),ros_ns,now)

    def odom(self, msg, ros_ns, now):
        try:
            pose = odometry_pose(msg,self.mission.front_offset)
            frames = (msg.header.frame_id,msg.child_frame_id)
            if not frames[1] or (self.frames is not None and frames!=self.frames):
                raise ValueError("里程计坐标系缺失或改变")
        except ValueError as exc:
            self.guard.stop(str(exc))
            return
        self.frames = frames
        stamp = stamp_ns(msg.header)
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
        self.last_clear = result.state=="CLEAR"
        self.clear_count = self.clear_count+1 if self.last_clear else 0
        if self.start_pose is None:
            self.start_pose = nav.anchor = pose
        x,y,heading = nav.relative(pose)
        if math.hypot(x,y)>.04 or abs(heading)>3:
            self.stationary=False
        if self.monitor:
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
        self.rows.append((stamp,odom_stamp,round(now-g.started,4),result.state,result.forward_m,
                          x,y,heading,g.state,nav.phase,nav.side,result.coverage_problem or result.reason,
                          g.reason,*(nav.command if g.state=="FORWARD" and not self.monitor else (0.,0.))))

    def tick(self, now, link, competing):
        g,nav = self.guard,self.mission
        g.tick(now,link,competing)
        if g.state=="FORWARD" and self.monitor:
            self.ready = self.clear_count>=5 and self.stationary
        if g.state!="FORWARD" or self.monitor:
            return 0.,0.
        if nav.t0 is not None and now-nav.t0>=nav.timeout:
            g.stop("超过任务时长")
            return 0.,0.
        speed,yaw = nav.command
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


def confirm(node, rclpy):
    end = time.monotonic()+2.
    while rclpy.ok() and time.monotonic()<end:
        rclpy.spin_once(node,timeout_sec=.1)
    names = subscribers(node)
    print("/cmd_vel 订阅者", names or "无")
    if node.count_publishers(CMD) or len(names)!=1 or not valid_receiver(names[0]):
        raise RuntimeError("需确认唯一的厂商速度接收节点，并停止其它速度发布、监听或录包。")
    print("核对以上节点确实是厂商底盘接收端。只在平整封闭空场测试，清空侧后方，手柄急停有人值守。")
    print("确认已核对坐标方向、制动、手动接管和失联停车。继续请输入 WALK "+names[0],flush=True)
    if sys.stdin.readline().strip() != "WALK "+names[0]:
        raise RuntimeError("取消。本次未创建速度发布器。")
    return names[0]


def run(args, settings):
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    cal,front,radius = settings
    mission = LabMission(cal,radius,front,"step" if args.mode=="check" else args.mode)
    monitor = not args.walk
    print("只读预检，无速度发布" if monitor else "准备执行 "+mission.title,flush=True)
    if args.start_turn:
        print("已允许起点遇障时原地选路。须人工确认整个转身范围及侧后方净空。",flush=True)
    directory=Path("runs")/("{}-{}-{}".format(time.strftime("%Y%m%d-%H%M%S"),args.mode,time.time_ns()%1000000))
    directory.mkdir(parents=True)
    rclpy.init(args=[])
    node = rclpy.create_node("lite3_lab_mission")
    publisher = stream = ctl = None
    handlers = {}
    sent = False
    zero = Twist()
    ros_clock = node.get_clock()
    def interrupt(signum,frame):
        ctl.guard.stop("收到 "+signal.Signals(signum).name)
    try:
        receiver = confirm(node,rclpy) if args.walk else None
        ctl = LabControl(mission,time.monotonic(),monitor,args.start_turn)
        g = ctl.guard
        for sig in (signal.SIGINT,signal.SIGTERM,getattr(signal,"SIGHUP",None)):
            if sig is None:
                continue
            handlers[sig]=signal.signal(sig,interrupt)
        stream = CalibratedDepthStream(node,cal,lambda why:g.stop("深度失效 "+why))
        node.create_subscription(Imu,"/imu/data",
            lambda m:ctl.imu(m,ros_clock.now().nanoseconds,time.monotonic()),qos_profile_sensor_data)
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
                ctl.depth(pair,ros_clock.now().nanoseconds,time.monotonic())
            now=time.monotonic()
            if g.state=="STOPPED":
                break
            if now<due:
                continue
            if now>=check_link:
                names=subscribers(node)
                check_link=now+.15
            writers=node.count_publishers(CMD)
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
            vx,wz=ctl.tick(now,link,competing)
            if publisher is not None and g.state=="FORWARD":
                cmd=Twist()
                cmd.linear.x=vx
                cmd.angular.z=wz
                sent=True
                if g.state=="FORWARD":
                    publisher.publish(cmd)
            if now>=report:
                print("{} | {} 帧 配对最大误差 {:.0f} ms | {}".format(
                    ctl.summary,ctl.count,ctl.max_skew,g.state),flush=True)
                report=now+1.
            if monitor and now-g.started>=args.seconds:
                print("坐标系",ctl.frames,"机身静止",ctl.stationary,"速度订阅",names,"速度发布数",writers)
                ctl.ready = (ctl.ready and not writers and len(names)==1 and valid_receiver(names[0])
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
                    time.sleep(PERIOD)
        finally:
            if stream is not None:
                stream.close()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            for sig,handler in handlers.items():
                signal.signal(sig,handler)
            if ctl is not None:
                print(ctl.guard.reason or "异常退出，现场请立即确认停稳", "记录",directory,flush=True)
                ctl.save(directory)
    return (ctl.ready and g.reason.startswith("预检通过")) if monitor else mission.arrived


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","step","go"),nargs="?",default="check")
    parser.add_argument("--walk",action="store_true",help="向已核对的底盘请求运动，需现场输入确认")
    parser.add_argument("--start-turn",action="store_true",help="仅 go --walk，已确认侧后方净空时允许起步原地选路")
    parser.add_argument("--odom-topic",default="/leg_odom2")
    parser.add_argument("--seconds",type=int,default=8,choices=range(3,61),metavar="3..60")
    args=parser.parse_args()
    if args.start_turn and (args.mode!="go" or not args.walk):
        parser.error("--start-turn 只用于 go --walk")
    if args.walk and args.mode=="check":
        parser.error("check 永远只读")
    try:
        settings=load_settings(Path.cwd())
        return 0 if run(args,settings) else 1
    except (ImportError,OSError,ValueError,RuntimeError) as exc:
        print("没有完成任务。",exc,"\n如无标定，请先运行 bash lab.sh setup",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
