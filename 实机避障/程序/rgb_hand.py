"""Onboard colour gesture input. Commands require a separate explicit live mode."""
import argparse
import hashlib
import math
import multiprocessing as mp
import os
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace
import numpy as np
from hand_motion import GestureGate, HandLink, ZERO, TIMEOUT
from horizon_distance import stamp_ns

DIGEST = '873927c7380a012c3e02804fffc4b3365ef0294e67c4a559a35efc0c74a7d71d'
TOPIC = '/camera/color/image_raw'
NAMES = dict(none='收手',unknown='未确认',multi='多手停',stop='张掌停',cancel='握拳取消',
             start='竖拇指',down='拇指向下',forward='前进',left='左转',right='右转')

def image(msg):
    if (msg.encoding not in ('rgb8','bgr8') or msg.step<msg.width*3 or
            not msg.header.frame_id or not msg.width or not msg.height):
        raise ValueError('彩色帧格式不支持 '+msg.encoding)
    raw=np.ndarray((msg.height,msg.width,3),dtype=np.uint8,buffer=msg.data,strides=(msg.step,3,1))
    return np.ascontiguousarray(raw[:,::-1,::-1] if msg.encoding=='bgr8' else raw[:,::-1])

def classify(model,rgb):
    return interpret_pose(*model.read(rgb))

def interpret_pose(sign,hands):
    if len(hands)==1 and sign in ('unknown','cancel'):
        p=hands[0]
        size=max(1.,math.dist(p[0],p[9]))
        dx,dy=p[4]-p[2]
        if (dy>max(.50*size,1.2*abs(dx)) and p[4,1]>max(p[5:,1])+.10*size and
                all(math.dist(p[0],p[t])<=math.dist(p[0],p[t-2])+.12*size for t in (8,12,16,20))):
            return 'down'
    return sign

def load_detector():
    package=Path.home()/('lite3_rgb_'+DIGEST[:8]+'.pyz')
    if hashlib.sha256(package.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('请核对原彩色模型包')
    sys.path.insert(0,str(package))
    model=runpy.run_path(str(package))['Detector']()
    model.read(np.zeros((480,640,3),np.uint8))
    model.pose.run(None,{'input_1':np.zeros((1,224,224,3),np.float32)})
    return model

def detect(pipe):
    import rclpy
    from sensor_msgs.msg import Image
    from rclpy.qos import QoSProfile,qos_profile_sensor_data
    model=load_detector()
    rclpy.init(args=[])
    node=rclpy.create_node('lite3_rgb_hand_input')
    last=0
    frame=None
    def receive(msg):
        nonlocal last,frame
        stamp=stamp_ns(msg.header)
        age=(node.get_clock().now().nanoseconds-stamp)*1e-9
        taken=time.monotonic()-max(0.,age)
        if (stamp<=last or not -.05<=age<TIMEOUT or frame not in (None,msg.header.frame_id)
                or node.count_publishers(TOPIC)!=1):
            raise ValueError('彩色帧时间或来源异常')
        last,frame=stamp,msg.header.frame_id
        pipe.send((taken,classify(model,image(msg))))
    node.create_subscription(Image,TOPIC,receive,QoSProfile(depth=1,reliability=qos_profile_sensor_data.reliability))
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

class Feed:
    def __enter__(self):
        ctx=mp.get_context('spawn')
        self.pipe,writer=ctx.Pipe(False)
        self.worker=ctx.Process(target=detect,args=(writer,),daemon=True)
        self.worker.start()
        writer.close()
        self.t=0.
        self.sign='unknown'
        return self

    def __exit__(self,*exc):
        self.worker.terminate()
        self.worker.join(1)
        self.pipe.close()

    def drain(self):
        # Never replay a backlog of commands. A transition within one poll vetoes motion.
        if not self.worker.is_alive():
            raise RuntimeError('彩色进程已退出')
        batch=[]
        while self.pipe.poll():
            t,sign=self.pipe.recv()
            if self.t and not 0<t-self.t<TIMEOUT:
                raise RuntimeError('彩色帧中断或倒退')
            self.t=t
            batch.append(sign)
            if len(batch)>12:
                raise RuntimeError('彩色积压')
        if not 0<=time.monotonic()-self.t<TIMEOUT:
            raise RuntimeError('彩色画面超时')
        if batch:
            self.sign=batch[-1] if len(set(batch))==1 else 'stop'
        return bool(batch)

    def fresh(self):
        # Drop every sample recorded before an operator confirmation.
        after=time.monotonic()
        self.t=0.
        stale=[]
        while time.monotonic()-after<15:
            if self.pipe.poll(.1):
                t,sign=self.pipe.recv()
                if after<t<=time.monotonic() and time.monotonic()-t<TIMEOUT:
                    self.t,self.sign=t,sign
                    return
                if t>after:
                    stale.append(time.monotonic()-t)
            if not self.worker.is_alive():
                break
        if stale:
            raise RuntimeError('收到 %d 次识别，最快也已过期 %.0f ms'%(len(stale),min(stale)*1000))
        raise RuntimeError('未收到新彩色识别结果，请检查 '+TOPIC+' 或改用机载直读')

class PointGate(GestureGate):
    turn_timeout=3.5
    def velocity(self,pose,now):
        speed,yaw=super().velocity(pose,now)
        if yaw and pose is not None:
            angle=abs((pose[2]-self.origin[2]+180)%360-180)
            if angle>24:
                yaw=math.copysign(math.radians(8.),yaw)
        return speed,yaw

class LocalHand(HandLink):
    def __init__(self,feed,walk):
        super().__init__(walk)
        self.feed=feed
        self.gate=PointGate()
        self.previous=None

    def confirm(self,receiver):
        if not self.walk or receiver!='/motion_sender' or not sys.stdin.isatty():
            raise RuntimeError('现场终端或厂商接收端不符')
        return input('确认本机标定、导航模式、现场净空和手柄接管，按上面提示输入 > ')

    def open(self):
        self.feed.fresh()
        self.started=time.monotonic()
        self.gate.reset()
        if self.walk:
            os.set_blocking(1,False)
        print('先收手，等 WAIT 后竖拇指保持半秒。ARMED 后单指指向。张掌、撤手或握拳停。')

    def poll(self,now,ctl=None):
        if now-self.started>=180:
            raise RuntimeError('本次会话结束')
        new=self.feed.drain()
        self.sign=self.feed.sign
        if self.sign in ('multi','down'):
            self.sign='stop'
        old=self.gate.action
        origin=self.gate.origin
        if not new and not old:
            return ZERO
        velocity,phase=self.advance(now,ctl)
        key=(self.feed.sign,phase)
        if key!=self.previous:
            self.previous=key
            print(NAMES[self.feed.sign],phase,'运动请求' if self.walk else '模拟',self.gate.action or '停',flush=True)
        if old and not self.gate.action and ctl is not None:
            pose=ctl.mission.relative(ctl.poses[-1][1])
            print('请求停车，触发时转角 %.1f°，尚未确认停稳'%abs((pose[2]-origin[2]+180)%360-180))
        return velocity if self.walk else ZERO

def inspect(feed):
    link=LocalHand(feed,False)
    link.open()
    print('只读联调，12 秒。无速度和姿态发布。')
    while time.monotonic()-link.started<12:
        link.poll(time.monotonic())
        time.sleep(.04)
    print('RGB_HAND_OK')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','echo','walk','sit','stand'],default='check',nargs='?')
    mode=parser.parse_args().mode
    with Feed() as feed:
        if mode in ('sit','stand'):
            from rgb_posture import posture
            return posture(mode,feed)
        if mode in ('check','echo'):
            inspect(feed)
            if mode=='echo':
                return True
        from lab_setup import load_settings
        from lab_run import run
        folder=Path.home()/'lite3_stop20'
        try:
            settings=load_settings(folder)
        except (OSError,ValueError):
            print('请在 ~/lite3_stop20 核对本机标定和机身尺寸，缺失时使用 bash lab.sh setup。')
            raise
        args=SimpleNamespace(mode='hand',onboard_rgb=True,walk=False,seconds=8,rgb_feed=feed,
                             start_turn=False,odom_topic='/leg_odom2')
        feed.fresh()
        if not run(args,settings):
            return False
        if mode=='check':
            print('HAND_CHECK_OK  本次没有发布速度')
            return True
        args.walk=True
        blocking=os.get_blocking(1)
        try:
            link=LocalHand(feed,True)
            return run(args,settings,hands=link)
        finally:
            os.set_blocking(1,blocking)

if __name__=='__main__':
    try:
        sys.exit(0 if main() else 1)
    except (ImportError,KeyboardInterrupt,RuntimeError,ValueError,OSError,EOFError) as exc:
        sys.exit('手势结束，请确认停稳。'+str(exc))
