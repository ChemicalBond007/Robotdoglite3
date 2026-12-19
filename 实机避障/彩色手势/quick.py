"""Lite3 RGB-only gesture demo. No path planner, depth stream, IMU, or mount calibration."""
import math
import os
import signal
import select
import sys
import time

from hand_motion import ZERO
from one_move import OneMove, LINEAR, ANGULAR
from rgb_hand import interpret_pose, load_detector
from color_only import CameraFeed, StaleInput
from live_view import Preview
from motion_time import MotionTime

PROMPTS={'REST':'先把手移出画面。','WAIT':'先竖拇指 0.8 秒，再指方向。',
         'ARMED':'食指向上、左或右 0.8 秒。','POINT':'直接用食指指上、左或右，读秒 2 秒。',
         'DONE':'达到目标，已请求停车。收手后再来。','STOPPED':'已取消。请把手移出画面再来。',
         'HOLD':'画面或识别中断，已取消。恢复后先收手。',
         'EXPIRED':'准备超时，收手后等 WAIT。','LIMIT':'到达时间上限，已请求停车，未达到目标。'}
TARGETS={'start':'准备','forward':'前进 20 厘米','left':'左转 30°','right':'右转 30°'}

def report(feed,gate,pose,last,trial=False):
    state=gate.reason or gate.phase
    prefix='TEST ' if trial else ''
    feed.status(prefix+gate.display(pose))
    # Whole-second reminders in the terminal, tenths in the view. Print only
    # transitions so the SSH connection does not get flooded at 20 Hz.
    vote=gate.candidate
    seconds=math.ceil(gate.remaining) if vote else 0
    key=state,vote,seconds
    if key==last:
        return key
    if vote:
        print(prefix+state,TARGETS[vote],'还需保持 %.1f 秒'%gate.remaining,flush=True)
    else:
        text=PROMPTS.get(state)
        if gate.action:
            text=TARGETS[gate.action]+'，可收手。张掌或握拳停。'
        if trial and state=='DONE':
            text='模拟到达目标。收手后再来。'
        print(prefix+state,text,flush=True)
    return key

def trial(feed,direct=False):
    """Exercise the live gesture gate on synthetic odometry without importing ROS."""
    print('TEST 仅模拟，不控制机器狗。终端按回车返回菜单。')
    feed.status('TEST REST')
    feed.fresh()
    gate=OneMove(direct=direct)
    x=y=h=v=w=0.
    previous=time.monotonic()
    last=None
    while True:
        if select.select([sys.stdin],[],[],.05)[0]:
            if not sys.stdin.readline():
                raise EOFError('终端已关闭')
            feed.status('VIEW')
            return
        now=time.monotonic()
        dt=now-previous
        previous=now
        x+=v*dt*math.sin(math.radians(h))
        y+=v*dt*math.cos(math.radians(h))
        h-=math.degrees(w)*dt
        pose=x,y,h
        try:
            fresh=feed.drain()
            v,w=gate.tick(feed.sign if fresh else None,now,pose,feed.t)
        except StaleInput:
            v,w=gate.reset('HOLD')
        last=report(feed,gate,pose,last,trial=True)

def pose_of(msg):
    if msg.header.frame_id!='odom':
        raise ValueError('里程计参考系改变')
    p=msg.pose.pose.position
    q=msg.pose.pose.orientation
    norm=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w
    if not (.98<norm<1.02 and math.isfinite(p.x) and math.isfinite(p.y)):
        raise ValueError('里程计位姿无效')
    yaw=math.atan2(2*(q.w*q.z+q.x*q.y),norm-2*(q.y*q.y+q.z*q.z))
    return -p.y,p.x,-math.degrees(yaw)

def verify(node,ours):
    if any(node.count_publishers(t) for t in ('/cmd_vel_corrected','/simple_cmd','/complex_cmd')):
        raise RuntimeError('有其他底盘控制程序，请先退出。')
    if node.count_publishers('/cmd_vel')!=int(ours):
        raise RuntimeError('速度发布端冲突')
    def endpoint(infos,name,kind):
        if (len(infos)!=1 or infos[0].node_name!=name or infos[0].node_namespace.rstrip('/')
                or infos[0].topic_type!=kind or not any(infos[0].endpoint_gid)):
            raise RuntimeError('请核对厂商节点 /'+name)
        return bytes(infos[0].endpoint_gid)
    return (endpoint(node.get_subscriptions_info_by_topic('/cmd_vel'),'motion_sender','geometry_msgs/msg/Twist'),
            endpoint(node.get_publishers_info_by_topic('/leg_odom'),'motion_receiver','geometry_msgs/msg/PoseWithCovarianceStamped'))

def walk(feed,direct=False):
    import rclpy
    from geometry_msgs.msg import Twist,PoseWithCovarianceStamped
    from rclpy.qos import QoSProfile,qos_profile_sensor_data
    rclpy.init(args=[])
    node=rclpy.create_node('lite3_color_point')
    handlers={}
    stopped=False
    pub=None
    pose=stamp=None
    blocking=os.get_blocking(1)
    def stop(*_):
        nonlocal stopped
        stopped=True
    def observe(m):
        nonlocal pose,stamp
        s=m.header.stamp
        stamp=clock.convert('odom',s.sec*10**9+s.nanosec)
        pose=pose_of(m)
    def valid():
        return stamp is not None and -.05<=(node.get_clock().now().nanoseconds-stamp)*1e-9<.25
    try:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            handlers[sig]=signal.signal(sig,stop)
        clock=MotionTime(node.get_clock())
        node.create_subscription(PoseWithCovarianceStamped,'/leg_odom',observe,qos_profile_sensor_data)
        end=time.monotonic()+2.
        while rclpy.ok() and not stopped and time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.05)
        if stopped:
            return
        ids=verify(node,False)
        if not valid():
            raise RuntimeError('未收到有效 /leg_odom，不能计量 30°')
        feed.fresh()
        # Catch up after the first inference before allowing the first action.
        limit=time.monotonic()+.4
        while not stopped and rclpy.ok() and time.monotonic()<limit:
            rclpy.spin_once(node,timeout_sec=.015)
            if valid() and node.get_clock().now().nanoseconds-stamp<100000000:
                break
        if not valid():
            raise RuntimeError('里程计中断')
        if stopped or not rclpy.ok():
            return
        pub=node.create_publisher(Twist,'/cmd_vel',QoSProfile(depth=1))
        gate=OneMove(direct=direct)
        begin=due=time.monotonic()
        connected=False
        last=None
        settle=None
        requests=0
        os.set_blocking(1,False)
        print('读秒时收手取消。MOVE 后收手仍会执行完本次动作。张掌或握拳停。Ctrl+C 退出。',flush=True)
        while rclpy.ok() and not stopped:
            rclpy.spin_once(node,timeout_sec=min(.03,max(0.,due-time.monotonic())))
            now=time.monotonic()
            if now<due:
                continue
            if now-due>.14 or now-begin>=180.:
                raise RuntimeError('控制周期或会话超时')
            due=now+.05
            before=gate.action
            origin=gate.origin
            try:
                fresh=feed.drain()
            except StaleInput:
                gate.reset('HOLD')
                settle=None
                fresh=False
            if not valid():
                raise RuntimeError('里程计中断')
            if pub.get_subscription_count()!=1:
                if not connected and now-begin<2.:
                    continue
                raise RuntimeError('底盘连接中断')
            connected=True
            if verify(node,True)!=ids:
                raise RuntimeError('底盘连接已改变')
            if not gate.action:
                if settle is None:
                    settle=now,pose
                start,(x,y,h)=settle
                if math.hypot(pose[0]-x,pose[1]-y)>.025 or abs((pose[2]-h+180)%360-180)>2.5:
                    if gate.phase!='REST':
                        raise RuntimeError('准备期间底盘移动')
                    settle=now,pose
                if now-settle[0]<.35:
                    fresh=False
            try:
                velocity=gate.tick(feed.sign if fresh else None,now,pose,feed.t)
            except OneMove.NoProgress as exc:
                # Leave through the zero-command shutdown path before showing
                # diagnostics. A motion request is not an acknowledgement.
                cm,angle=gate.measured(pose)
                raise OneMove.NoProgress(
                    '%s，%.2f 秒内发出 %d 次非零速度请求。里程计纵向 %.1f 厘米，转角 %.1f°。'%(
                        TARGETS[before],now-gate.began,requests,cm,angle)) from exc
            if before and not gate.action:
                settle=None
            vx,wz=velocity
            if not (0<=vx<=LINEAR and abs(wz)<=math.radians(ANGULAR) and not (vx and wz)):
                raise RuntimeError('速度异常')
            msg=Twist()
            msg.linear.x=vx
            msg.angular.z=wz
            if stopped or not rclpy.ok():
                break
            if velocity!=ZERO and (not feed.healthy(trigger=before is None) or not valid() or time.monotonic()-now>.1):
                msg=Twist()
                gate.reset('HOLD')
                settle=None
            pub.publish(msg)
            if gate.action:
                requests=requests+1 if before else 1
            last=report(feed,gate,pose,last)
            if before and not gate.action:
                print('请求停下，本次位移 %.1f cm，转角 %.1f°'%(
                    100*math.hypot(pose[0]-origin[0],pose[1]-origin[1]),abs((pose[2]-origin[2]+180)%360-180)),flush=True)
    finally:
        try:
            if pub is not None and rclpy.ok():
                for _ in range(10):
                    pub.publish(Twist())
                    time.sleep(.05)
        finally:
            os.set_blocking(1,blocking)
            for sig,fn in handlers.items():
                signal.signal(sig,fn)
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

def choose(feed,view):
    end=time.monotonic()+15.
    while not view.heartbeat.value or feed.picture is None:
        feed.check()
        if time.monotonic()>end:
            raise RuntimeError('未能打开实时预览，请核对 X11 转发和摄像头占用')
        time.sleep(.04)
    print('预览已开启，当前不会动作。在这个终端输入选项。')
    print('TEST POINT  模拟直接指方向    TEST  模拟先竖拇指。模拟时机器狗不动，回车返回菜单。')
    print('纯彩色手势，无自动避障。请在封闭平整空场使用，清空前方和转身范围，手柄急停有人值守。')
    print('实机行走前，确认站稳、移动低速、可手柄接管。先在原厂 App 切换自主导航，程序不会切换控制权。')
    print('先收手，方向确认后走 20 厘米或转 30°。完成后收手，可继续下一次。')
    print('POINT  直接指方向 2 秒就动，不用竖拇指。    GO  先竖拇指 0.8 秒再指方向 0.8 秒。')
    print('动作途中张掌或握拳停。人须在路线外，转向后可能看不到手。')
    print('SIT  已站稳，要坐下    STAND  已坐稳，要站起    Q 退出')
    print('起坐为同一切换指令，请目视确认初始姿态。启动后先收手。')
    print('选择并确认 > ',end='',flush=True)
    while True:
        feed.check()
        if not select.select([sys.stdin],[],[],.1)[0]:
            continue
        line=sys.stdin.readline()
        if not line or line.strip().upper()=='Q':
            return None
        mode=' '.join(line.upper().split())
        if mode in ('TEST','TEST POINT'):
            trial(feed,direct=mode=='TEST POINT')
            print('选择并确认 > ',end='',flush=True)
            continue
        if mode in ('POINT','GO','SIT','STAND'):
            return mode
        print('保持预览。请输入 TEST POINT / TEST / POINT / GO / SIT / STAND / Q > ',end='',flush=True)

def session(feed,view):
    while True:
        mode=choose(feed,view)
        if not mode:
            return
        if mode in ('POINT','GO'):
            feed.status('CONNECT')
            try:
                walk(feed,direct=mode=='POINT')
            except OneMove.NoProgress as exc:
                # walk has sent zeros, destroyed its publisher and shut down
                # ROS. Keep only the preview. Never retry the old gesture.
                feed.status('CHECK MODE')
                print('CHECK MODE  未测到足够运动。'+str(exc))
                print('已请求停车，先确认实际停稳。当前仅预览，不会自动重试。')
                print('核对 App 自主导航和移动低速，确认净空后再选模式。若仍无响应，请停止复试。')
                if sys.platform.startswith('linux') and sys.stdin.isatty():
                    import termios
                    termios.tcflush(sys.stdin.fileno(),termios.TCIFLUSH)
                continue
            return
        feed.status(mode)
        from rgb_posture import posture
        posture(mode.lower(),feed,confirmed=mode)
        return

def main():
    if not sys.stdin.isatty():
        raise RuntimeError('请在现场交互终端启动')
    print('正在打开狗头彩色预览。请保持相机独占，Esc 关闭。')
    with Preview() as view:
        model=load_detector()
        model.cv.setNumThreads(1)
        with CameraFeed(model,interpret_pose) as feed:
            view.attach(feed)
            session(feed,view)

if __name__=='__main__':
    try:
        main()
    except (ImportError,ValueError,RuntimeError,OSError,KeyboardInterrupt,EOFError) as exc:
        sys.exit('结束，请确认停稳。'+str(exc))
