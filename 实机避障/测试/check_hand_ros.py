"""Closed-loop check for the local RGB hand controller, entirely in memory."""
from contextlib import redirect_stdout
import io
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace as M
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'程序'))
from check_cruise import CAL, PIVOT, header, odom, scene, intrinsics
import lab_run
from cruise_feedback import endpoint_ids
from rgb_direct import LocalHand, TurnHand

K=intrinsics(4)
EMPTY=scene(K,0,0,0,[])
BOX=scene(K,0,0,0,[(0,.75,.25,.12,.30)])

class Twist:
    def __init__(self):
        self.linear=M(x=0.)
        self.angular=M(z=0.)

def scenario(case):
    clock=M(t=50.,idx=0,armed=None,heading=0.,y=0.,interrupt=False,done=False)
    def ns():
        return round(clock.t*1e9)
    callbacks={}
    output=[]
    publishers=[]
    signals={}
    live=case!='check'
    turn_only=case in ('turn','turn_deny')
    def register(_,topic,cb,qos):
        callbacks[topic]=cb
        return topic
    def create(msg,topic,qos):
        assert msg is Twist and topic=='/cmd_vel' and live and not publishers
        publishers.append(topic)
        return M(get_subscription_count=lambda:1,publish=lambda msg:output.append((clock.t,msg.linear.x,msg.angular.z)))
    def info(topic):
        kind={'/leg_odom':'geometry_msgs/msg/PoseWithCovarianceStamped','/leg_odom2':'nav_msgs/msg/Odometry',
              '/imu/data':'sensor_msgs/msg/Imu'}[topic]
        return [M(node_name='motion_receiver',node_namespace='/',topic_type=kind,endpoint_gid=[1]*24)]
    def count(topic):
        if topic=='/cmd_vel':
            return len(publishers)
        return int(case=='conflict' and topic=='/cmd_vel_corrected' and clock.y>.045)
    node=M(create_subscription=register,destroy_subscription=lambda key:callbacks.pop(key),
           create_publisher=create,get_clock=lambda:M(now=lambda:M(nanoseconds=ns())),
           count_publishers=count,get_publishers_info_by_topic=info,destroy_node=lambda:None,
           get_subscriptions_info_by_topic=lambda topic:[M(node_namespace='/',node_name='motion_sender',
               topic_type='geometry_msgs/msg/Twist')])
    def spin(node,timeout_sec):
        dt=max(.005,min(.02,timeout_sec))
        clock.idx+=1
        clock.t+=dt
        assert clock.t<80, 'controller hung'
        if output:
            clock.y+=output[-1][1]*dt
            clock.heading-=math.degrees(output[-1][2])*dt
        if '/leg_odom2' not in callbacks:
            return
        a,b=odom(ns()-50000,0.,clock.y,clock.heading)
        if '/imu/data' in callbacks:
            callbacks['/imu/data'](M(header=header(ns(),'base_link'),linear_acceleration=M(x=0.,y=0.,z=9.81)))
        if '/leg_odom' in callbacks:
            callbacks['/leg_odom'](a)
        callbacks['/leg_odom2'](b)
        if clock.armed and clock.t-clock.armed>7 and not clock.interrupt:
            clock.interrupt=True
            signals[signal.SIGINT](signal.SIGINT,None)
    def poll():
        if clock.idx%4 or (case=='depth_gap' and clock.y>.045):
            return None
        obs=BOX if (case=='hit' and clock.y>.045) or case=='turn' else EMPTY
        return header(ns()-50000,'depth'),clock.t+.35,*obs
    class Feed:
        def depth_stream(self,*args):
            return M(poll=poll,close=lambda:None)
        def fresh(self):
            clock.armed=clock.t
        def drain(self):
            elapsed=clock.t-clock.armed
            if case=='rgb_gap' and clock.y>.045:
                raise RuntimeError('RGB timeout')
            self.sign='none' if elapsed<1.9 else 'start' if elapsed<2.65 else (
                'right' if case in ('right','turn') else 'left' if case=='left' else
                'stop' if case=='palm' and clock.y>.045 else 'forward')
            return True
    feed=Feed()
    ros=M(init=lambda args:None,create_node=lambda name:node,spin_once=spin,ok=lambda:not clock.done,
          shutdown=lambda:setattr(clock,'done',True))
    modules={'rclpy':ros,'rclpy.qos':M(qos_profile_sensor_data=1,QoSProfile=M),'sensor_msgs.msg':M(Imu=object),
             'geometry_msgs.msg':M(Twist=Twist,PoseWithCovarianceStamped=object),'nav_msgs.msg':M(Odometry=object)}
    timer=M(monotonic=lambda:clock.t,time_ns=ns,strftime=time.strftime,sleep=lambda dt:setattr(clock,'t',clock.t+dt))
    args=M(mode='hand',onboard_rgb=True,turn_only=turn_only,walk=live,rgb_feed=feed,
           seconds=4,start_turn=False,odom_topic='/leg_odom2')
    hands=(TurnHand if turn_only else LocalHand)(feed,True) if live else None
    if hands:
        hands.confirm=lambda receiver:'WALK /motion_sender'
    def bridge(n,f):
        return ('odom','base_link'),endpoint_ids(n,False)
    buf=io.StringIO()
    cwd=Path.cwd()
    with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules,modules),patch('lab_run.time',timer),\
            patch('rgb_hand.time',timer),patch('rgb_hand.os.set_blocking'),patch('cruise_feedback.check_bridge',side_effect=bridge),\
            patch('motion_time.MotionTime',return_value=M(convert=lambda kind,stamp:stamp)),\
            patch('lab_run.signal.signal',side_effect=lambda key,fn:signals.setdefault(key,fn)),redirect_stdout(buf):
        os.chdir(folder)
        try:
            result=lab_run.run(args,(CAL,PIVOT,.45),hands=hands)
            reason=next(Path('runs').glob('*/result.txt')).read_text(encoding='utf8').splitlines()[0]
        finally:
            os.chdir(cwd)
    if not live:
        assert result and not publishers and not output
    else:
        assert len(output)>=10 and all(row[1:]==(0.,0.) for row in output[-10:])
        if case in ('left','right','turn'):
            assert 30<=clock.heading*(-1 if case=='left' else 1)<31 and clock.y==0,(clock,reason,buf.getvalue())
        elif case=='forward':
            assert .19<clock.y<.21 and clock.heading==0,(clock,reason,buf.getvalue())
        elif case=='turn_deny':
            assert clock.heading==clock.y==0
        else:
            assert .04<=clock.y<=.09,(clock,reason)
        if case in ('hit','depth_gap','rgb_gap','conflict'):
            assert not result and not clock.interrupt
    print(case, 'forward=%.3f m, right=%.2f deg'%(clock.y,clock.heading),reason)

if __name__=='__main__':
    for name in ('check','forward','left','right','turn','turn_deny','palm','hit','depth_gap','rgb_gap','conflict'):
        scenario(name)
