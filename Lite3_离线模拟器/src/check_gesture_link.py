"""In-memory PC, SSH stream and ROS test. No socket, process, device or real publisher."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
from unittest.mock import patch
import os

from gesture_link import handshake, frame_sign, reply, ssh_args
from gesture_input import Sample

HERE=Path(__file__).resolve().parent
if not (HERE/"hand_motion.py").exists():
    sys.path.append(str(HERE.parents[1]/"实机避障"/"程序"))
from check_hand import Wire, rejects
from check_lab import example_calibration, synthetic_scene, assess_3d
import lab_run


def protocol():
    args=ssh_args("user@lab","jumphost","/home/user/lite3_lab_01234abcde",False)
    assert args[-1]=="bash ~/lite3_lab_01234abcde/lab.sh hand" and "-J" in args
    assert "-J" not in ssh_args("lab","","lite3_lab",True)
    rejects(lambda:ssh_args("-x","","lite3_lab",False))
    rejects(lambda:ssh_args("lab","","lite3_lab; echo",True))
    proc=Obj(stdin=io.BytesIO(),stdout=[b"L3BEGIN ECHO\n"])
    handshake(proc,False)
    assert not proc.stdin.getvalue()
    proc.stdout=[b"L3CONFIRM /test_base\n",b"L3BEGIN WALK\n"]
    rejects(lambda:handshake(proc,False))
    rejects(lambda:handshake(proc,True,lambda _:""))
    handshake(proc,True,lambda _:"WALK /test_base")
    assert proc.stdin.getvalue()==b"WALK /test_base\n"
    assert frame_sign(Sample(1,None,"forward",2),1.01)=="stop"
    assert frame_sign(Sample(1,None,"forward",1),1.26)=="stop"
    echo=Wire(False)
    echo.poll(0)
    for i,sign in enumerate(("start","left","right","forward","stop","cancel","scan"),1):
        response,_,_=reply(echo.packet,Sample(i/10,None,sign,1),i/10)
        echo.incoming=(response+"\n").encode("ascii")
        assert echo.poll(i/10)==(0.,0.) and echo.sign==sign
    print("PASS: SSH arguments, explicit mode and confirmation, all seven signs echoed, no velocity")


def test_loop(direction,timeout=False):
    # Run the actual publisher loop with a virtual clock and private in-memory doubles.
    k,cal=example_calibration()
    raw=synthetic_scene(k,cal)
    clear=assess_3d(raw,k,cal)
    sent=[]
    now=[0.]
    # The motion bridge uses both steady time and an epoch clock.
    def steady_ns():
        return round((now[0]+30)*1e9)
    def wall_ns():
        return 1_700_000_000_000_000_000 + steady_ns()
    def header():
        sec,ns=divmod(wall_ns(),10**9)
        return Obj(frame_id="test",stamp=Obj(sec=sec,nanosec=ns))
    def subscribe(_,topic,cb,qos):
        callbacks[topic]=cb
    callbacks={}
    def spin(node,timeout_sec):
        now[0]+=max(timeout_sec,.001)
        if not callbacks:
            return
        stamp=header()
        imu=Obj(header=stamp,linear_acceleration=Obj(x=0.,y=0.,z=9.8))
        odom=Obj(header=stamp,child_frame_id="body",
                 pose=Obj(pose=Obj(position=Obj(x=0.,y=0.),orientation=Obj(x=0.,y=0.,z=0.,w=1.))))
        callbacks["/imu/data"](imu)
        callbacks["/leg_odom2"](odom)
    class Link(Wire):
        def open(self):
            self.started=now[0]
        def confirm(self,name):
            assert name=="/test_base"
            return "WALK /test_base"
        def write_pipe(self,data):
            super().write_pipe(data)
            elapsed=now[0]-self.started
            if elapsed>3.6:
                raise RuntimeError("end of offline case")
            if timeout and elapsed>2.9:
                return
            sign=None if elapsed<1.8 else "start" if elapsed<2.4 else direction if elapsed<2.99 else "stop"
            answer,_,_=reply(self.packet,Sample(now[0],None,sign,int(bool(sign))),now[0])
            self.incoming=(answer+"\n").encode("ascii")
    link=Link(True)
    pub=Obj(publish=lambda msg:sent.append((msg.linear.x,msg.angular.z)),get_subscription_count=lambda:1)
    created=[]
    def publisher(typ,topic,qos):
        assert topic=="/cmd_vel" and link.started
        created.append(1)
        return pub
    receiver=Obj(topic_type="geometry_msgs/msg/Twist",node_name="test_base",node_namespace="/")
    node=Obj(get_subscriptions_info_by_topic=lambda _:[receiver],count_publishers=lambda _:len(created),
             create_publisher=publisher,create_subscription=subscribe,destroy_node=lambda:None,
             get_clock=lambda:Obj(now=lambda:Obj(nanoseconds=wall_ns())))
    ros=Obj(init=lambda **kw:None,ok=lambda:True,shutdown=lambda:None,create_node=lambda name:node,spin_once=spin)
    mods={"rclpy":ros,"rclpy.qos":Obj(QoSProfile=lambda **kw:None,qos_profile_sensor_data=None),
          "geometry_msgs.msg":Obj(Twist=lambda:Obj(linear=Obj(x=0.),angular=Obj(z=0.))),
          "nav_msgs.msg":Obj(Odometry=object),"sensor_msgs.msg":Obj(Imu=object)}
    stream=Obj(poll=lambda:(header(),now[0]+.35,raw,k,clear),close=lambda:None)
    args=Obj(mode="hand",walk=True,start_turn=False,odom_topic="/leg_odom2")
    work=os.getcwd()
    with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,mods), \
         patch.object(lab_run,"CalibratedDepthStream",return_value=stream), \
         patch.object(lab_run.time,"monotonic",side_effect=lambda:now[0]), \
         patch.object(lab_run.time,"monotonic_ns",side_effect=steady_ns), \
         patch.object(lab_run.time,"time_ns",side_effect=wall_ns), \
         patch.object(lab_run.time,"sleep"), contextlib.redirect_stdout(io.StringIO()):
        try:
            os.chdir(tmp)
            lab_run.run(args,(cal,.27,.45),hands=link)
            result=next(Path("runs").glob("*/result.txt")).read_text(encoding="utf8")
            assert ("手势链路超时" if timeout else "end of offline case") in result,result
            assert next(Path("runs").glob("*/hand.csv")).stat().st_size>200
        finally:
            os.chdir(work)
    assert len(created)==1 and sent[-10:]==[(0.,0.)]*10
    moves=[(v,w) for v,w in sent if v or w]
    assert moves and len(moves)<15
    for v,w in moves:
        if direction=="forward": assert v==.10 and not w
        else: assert v==0 and (w>0 if direction=="left" else w<0)


if __name__=="__main__":
    protocol()
    for task in ("forward","left","right"):
        test_loop(task)
    test_loop("forward",timeout=True)
    print("PASS: PC messages to isolated ROS double, left/right sign, release, watchdog, final zeros")
