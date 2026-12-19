"""One supervised stand/sit transition. The Lite3 interface is a toggle."""
import math
import sys
import time
from horizon_distance import stamp_ns
from motion_time import MotionTime

class Toggle:
    def __init__(self,mode):
        self.expected={'stand':'start','sit':'down'}[mode]
        self.neutral=self.hold=None
        self.ready=self.sent=False

    def tick(self,sign,t):
        if self.sent:
            return False
        if sign in ('stop','cancel','multi'):
            raise RuntimeError('姿态动作已取消')
        if not self.ready:
            if sign!='none':
                self.neutral=None
            elif self.neutral is None:
                self.neutral=t
            elif t-self.neutral>=.6:
                self.ready=True
            return False
        if sign!=self.expected:
            if self.hold is not None:
                raise RuntimeError('未持续确认姿态手势，取消')
            return False
        if self.hold is None:
            self.hold=t
        if t-self.hold>=1.2:
            self.sent=True
            return True
        return False

def graph(node,own):
    def endpoint(topic,pub,name,kind):
        items=(node.get_publishers_info_by_topic if pub else node.get_subscriptions_info_by_topic)(topic)
        if (len(items)!=1 or items[0].node_name!=name or items[0].node_namespace.rstrip('/')
                or items[0].topic_type!=kind or not any(items[0].endpoint_gid)):
            raise RuntimeError(topic+' 厂商端点不符合要求')
        return bytes(items[0].endpoint_gid)
    if any(node.count_publishers(t) for t in ('/cmd_vel','/cmd_vel_corrected','/complex_cmd')):
        raise RuntimeError('先退出行走、巡航及其它底盘控制程序')
    if node.count_publishers('/simple_cmd')!=int(own):
        raise RuntimeError('姿态命令发布端冲突')
    return (endpoint('/simple_cmd',False,'motion_sender','transfer_interfaces/msg/MotionSimpleCMD'),
            endpoint('/leg_odom2',True,'motion_receiver','nav_msgs/msg/Odometry'))

def posture(mode,feed,confirmed=None):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from transfer_interfaces.msg import MotionSimpleCMD
    if not sys.stdin.isatty():
        raise RuntimeError('需要现场操作员确认')
    rclpy.init(args=[])
    node=rclpy.create_node('lite3_single_posture')
    last=stable=None
    def odom(msg):
        nonlocal last,stable
        ts=clock.convert('odom',stamp_ns(msg.header))
        v=msg.twist.twist
        if not (math.hypot(v.linear.x,v.linear.y)<.02 and abs(v.angular.z)<.05):
            raise RuntimeError('底盘未静止，姿态操作取消')
        if last is None or ts-last>150000000:
            stable=ts
        last=ts
    try:
        gate=Toggle(mode)
        label,token,gesture={'sit':('站稳 → 坐下','SIT FROM STAND','拇指向下'),
                             'stand':('坐稳 → 站起','STAND FROM SIT','竖拇指')}[mode]
        end=time.monotonic()+2
        while time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.05)
        ids=graph(node,False)
        print(label,'。厂商只提供切换指令，程序不能自动核实当前坐姿或站姿。')
        print('须目视确认起始姿态、已停稳、场地净空、手柄急停有人值守，期间禁止其它控制。')
        if confirmed!=mode.upper() and input('确认以上条件请输入 '+token+'，否则回车取消 > ').strip()!=token:
            raise RuntimeError('取消，未发指令')
        feed.fresh()
        if ids!=graph(node,False):
            raise RuntimeError('端点改变')
        clock=MotionTime(node.get_clock())
        sub=node.create_subscription(Odometry,'/leg_odom2',odom,qos_profile_sensor_data)
        pub=node.create_publisher(MotionSimpleCMD,'/simple_cmd',1)
        end=time.monotonic()+15.
        print('先收手，等待提示。张掌、握拳或 Ctrl+C 取消尚未发出的请求。')
        while rclpy.ok() and time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.015)
            if not feed.drain():
                continue
            if feed.sign in ('stop','cancel','multi'):
                raise RuntimeError('姿态动作取消')
            if last is None or last-stable<800000000 or pub.get_subscription_count()!=1:
                if gate.ready:
                    raise RuntimeError('静止反馈或接收端中断')
                continue
            if (ids!=graph(node,True) or node.get_clock().now().nanoseconds-last>150000000):
                raise RuntimeError('底盘反馈异常')
            was=gate.ready
            if gate.tick(feed.sign,feed.t):
                if (time.monotonic()-feed.t>=.30 or pub.get_subscription_count()!=1
                        or not rclpy.ok() or node.get_clock().now().nanoseconds-last>150000000):
                    raise RuntimeError('姿态触发条件失效')
                msg=MotionSimpleCMD()
                msg.cmd_code,msg.size,msg.type=0x21010202,0,0
                pub.publish(msg)
                print('已请求切换一次，请目视确认结果。切勿盲目重试，手势不能中断已发出的姿态动作。')
                time.sleep(.5)
                return True
            if not was and gate.ready:
                print('现在做',gesture,'保持 1.2 秒')
        raise RuntimeError('姿态确认超时，未发送')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
