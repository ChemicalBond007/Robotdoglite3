"""Offline gesture receiver tests. No live ROS client, SSH or camera."""
from types import SimpleNamespace as Msg
import math
from unittest.mock import patch

from check_lab import sample, example_calibration, synthetic_scene, assess_3d
from hand_motion import GestureGate, HandLink, ZERO
from lab_mission import LabMission
from lab_run import LabControl, confirm


class Wire(HandLink):
    """Exchange complete lines through memory, in exactly the SSH wire format."""
    def __init__(self,walk):
        super().__init__(walk)
        self.incoming=None
        self.started=0.

    def read_pipe(self):
        packet,self.incoming=self.incoming,None
        return packet

    def write_pipe(self,packet):
        self.packet=packet.decode("ascii").strip()

    def answer(self,sign):
        self.incoming=(self.packet.split()[1]+" "+sign+"\n").encode("ascii")


def rejects(fn):
    try:
        fn()
    except (ValueError,RuntimeError):
        return
    raise AssertionError("invalid request accepted")


def run():
    ros=Msg(ok=lambda:False)
    sub=Msg(node_name="test_base",node_namespace="/",topic_type="geometry_msgs/msg/Twist")
    node=Msg(count_publishers=lambda _:0,get_subscriptions_info_by_topic=lambda _:[sub])
    with patch("builtins.print"):
        rejects(lambda:confirm(node,ros,lambda _:""))
        rejects(lambda:confirm(node,ros,lambda _:"WALK /other"))
        assert confirm(node,ros,lambda _:"WALK /test_base")=="/test_base"
        node.count_publishers=lambda _:1
        rejects(lambda:confirm(node,ros,lambda _:"WALK /test_base"))
    echo=Wire(False)
    for i in range(50):
        assert echo.poll(i*.05)==ZERO
        echo.answer("none" if i<8 else "start" if i<20 else "forward")
    assert echo.gate.action=="forward"
    old=echo.incoming
    echo.poll(2.50)
    echo.incoming=old
    rejects(lambda:echo.poll(2.55))
    for packet in (b"",b"bad token\n",b"xxx forward\nxxx forward\n"):
        echo=Wire(False)
        echo.poll(0.)
        echo.incoming=packet
        rejects(lambda:echo.poll(.05))
    echo=Wire(False)
    echo.poll(0.)
    echo.answer("start")
    rejects(lambda:echo.poll(.31))
    rejects(lambda:Wire(True).poll(0.))
    print("PASS: typed receiver, echo without velocity, replay, disconnect, delayed and malformed lines")

    k,cal=example_calibration()
    raw=synthetic_scene(k,cal)
    clear=(raw,k,assess_3d(raw,k,cal))
    hit=synthetic_scene(k,cal,[((-.09,.90,0.),(.09,1.,.34))])
    obstacle=hit,k,assess_3d(hit,k,cal)

    def active(sign):
        ctl=LabControl(LabMission(cal,.45,.27,"step"),0.,monitor=True)
        wire=Wire(True)
        for i in range(32):
            t=.1*i
            assert sample(ctl,clear,t)==ZERO
            command=wire.poll(t,ctl)
            if command!=ZERO:
                return wire,ctl,t,command
            wire.answer("none" if t<1.7 else "start" if t<2.4 else sign)
        raise AssertionError("gesture did not reach control")

    for sign in ("forward","left","right"):
        wire,ctl,t,cmd=active(sign)
        if sign=="forward":
            assert cmd==(.10,0.)
        else:
            assert cmd==(0.,math.radians(15 if sign=="left" else -15))
        wire.answer(sign)
        sample(ctl,clear,t+.1,forward=.21 if sign=="forward" else 0.,
               yaw={"forward":0.,"left":-31.,"right":31.}[sign])
        assert wire.poll(t+.1,ctl)==ZERO and wire.gate.phase=="REST"
    for sign in ("none","stop","unknown","cancel","scan","right"):
        wire,ctl,t,_=active("forward")
        wire.answer(sign)
        sample(ctl,clear,t+.1)
        assert wire.poll(t+.1,ctl)==ZERO
        wire.answer("forward")
        assert wire.poll(t+.15,ctl)==ZERO and wire.gate.phase=="REST"
    wire,ctl,t,_=active("forward")
    wire.answer("forward")
    sample(ctl,obstacle,t+.1)
    rejects(lambda:wire.poll(t+.1,ctl))
    wire,ctl,t,_=active("right")
    wire.answer("right")
    sample(ctl,clear,t+.1,yaw=-5.)
    rejects(lambda:wire.poll(t+.1,ctl))
    wire,ctl,t,_=active("left")
    wire.answer("left")
    sample(ctl,clear,t+.1,yaw=-1.)
    ctl.mission.observed[176,132]=2
    rejects(lambda:wire.poll(t+.1,ctl))
    wire,ctl,t,_=active("forward")
    rejects(lambda:wire.poll(t+.31,ctl))
    gate=GestureGate()
    assert gate.tick("forward",0,None,True)==ZERO
    assert gate.tick("forward",2,None,True)==ZERO
    for t,sign in [(3,"none"),(3.4,"none"),(4,"start"),(4.6,"start"),(5,"left")]:
        assert gate.tick(sign,t,None,True)==ZERO
    assert gate.tick("left",5.55,None,True)!=ZERO
    assert gate.tick("left",7.56,None,True)==ZERO
    assert gate.tick("left",8.2,None,True)==ZERO
    print("PASS: neutral, arm, held directions, odometry limits, release, cancel, stop, obstacle, timeout")


if __name__=="__main__":
    run()
