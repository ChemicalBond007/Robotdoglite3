"""Hardware-free checks. No ROS imports, publisher, or network."""
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Msg

import numpy as np

from check_corridor import example_calibration, synthetic_scene
from corridor_geometry import assess_3d
from depth_evidence import GAP, DROP, FLOOR_GAP, SPECK, LOW_EDGE, _patch
from lab_mission import LabMission
from lab_run import LabControl, valid_receiver
from local_detour import Pose


def sample(ctl, observation, t, forward=0., right=0., yaw=0., skew=0., competing=False, link=True):
    stamp=round((10+t)*1e9)
    def header(ns, frame):
        sec,nanosec=divmod(ns,10**9)
        return Msg(stamp=Msg(sec=sec,nanosec=nanosec),frame_id=frame)
    half=-math.radians(yaw)/2
    orientation=Msg(x=0.,y=0.,z=math.sin(half),w=math.cos(half))
    pose=Msg(position=Msg(x=forward,y=-right),orientation=orientation)
    ctl.odom(Msg(header=header(stamp-round(skew*1e9),"odom"),child_frame_id="body",
                 pose=Msg(pose=pose)),stamp,t)
    ctl.imu(Msg(header=header(stamp,"imu"),linear_acceleration=Msg(x=0.,y=0.,z=9.8)),stamp,t)
    ctl.depth((header(stamp,"depth"),t+.35,*observation),stamp,t)
    return ctl.tick(t,link,competing)


def run():
    k,cal=example_calibration()
    empty=synthetic_scene(k,cal)
    clear=empty,k,assess_3d(empty,k,cal)
    near=synthetic_scene(k,cal,[((-.09,.90,0.),(.09,1.,.34))])
    hit=near,k,assess_3d(near,k,cal)
    assert clear[2].state=="CLEAR" and hit[2].state=="DANGER"

    def armed(monitor=False,task="step"):
        ctl=LabControl(LabMission(cal,.45,.27,task),0.,monitor)
        for i in range(10):
            command=sample(ctl,clear,.1*i)
            if i<8 or monitor:
                assert command==(0.,0.)
        assert ctl.guard.state=="FORWARD"
        return ctl

    assert not valid_receiver("/_ros2cli_660")
    assert not valid_receiver("/lite3_lab_capture")
    assert armed(True).ready
    # Exactly 24/30 samples are low, with two completely blank outer rows.
    # The cropped support must not silently change the test window.
    border=np.zeros((20,20),bool)
    border[1:9,:3]=True
    assert _patch(border,k,((3/k.fx,10/k.fy),),.80)
    border[1,0]=False
    assert not _patch(border,k,((3/k.fx,10/k.fy),),.80)
    # Keep genuine narrow surfaces. A tiny unsupported return may veto
    # driving but must not be used to start a turn, even with --start-turn.
    thin = empty.copy()
    thin[125:165,159] = 900
    pole = assess_3d(thin,k,cal)
    assert pole.state=="DANGER" and not pole.coverage_problem, pole.reason
    faults = {}
    for name in (SPECK, GAP, DROP, FLOOR_GAP, "saturated", "low_edge"):
        faults[name] = empty.copy()
    faults[SPECK][133,159] = 900
    faults[GAP][123:169,158:161] = 0
    faults["saturated"][123:169,158:161] = 65535
    faults[DROP][224:236,139:175] += 240
    faults[FLOOR_GAP][224:236,139:175] = 0
    faults["low_edge"] = synthetic_scene(k,cal,[((-.09,.80,0.),(.09,.99,.098))])
    for case,raw in faults.items():
        a = assess_3d(raw,k,cal)
        reason = {"saturated":GAP, "low_edge":LOW_EDGE}.get(case,case)
        assert a.coverage_problem==reason, (case,a.state,a.coverage_problem)
        assert a.review_mask.any() and a.state!="CLEAR"
        for task in ("step","go"):
            stopping = armed(task=task)
            assert sample(stopping,(raw,k,a),1.) == (0.,0.)
            assert stopping.guard.state=="STOPPED" and not stopping.mission.side
            assert sample(stopping,clear,1.1)==(0.,0.)
            assert reason in stopping.summary and not stopping.last_clear
            with TemporaryDirectory() as tmp:
                stopping.save(Path(tmp))
                with (Path(tmp)/"trace.csv").open(encoding="utf-8-sig") as f:
                    final=list(csv.DictReader(f))[-2]
                assert final["depth_reason"]==reason and reason in final["stop_reason"]
                assert final["planned_mps"]=="0.0" and final["depth_ns"]=="11000000000"
                assert final["odom_ns"]=="" and final["depth_state"]==a.state
        stopped=LabControl(LabMission(cal,.45,.27,"go"),0.,start_turn=True)
        assert sample(stopped,(raw,k,a),0.)==(0.,0.) and stopped.guard.state=="STOPPED"
    print("PASS: narrow pole, isolated hit, thin gap, saturation, low top, missing/low floor, stop latch")
    ctl=armed()
    for i in range(1,51):
        cmd=sample(ctl,clear,.9+.1*i,.01*i)
        assert cmd==((.10,0.) if i<50 else (0.,0.))
    assert ctl.mission.arrived and ctl.guard.state=="STOPPED"
    assert sample(ctl,clear,6.,.50)==(0.,0.)
    for changes in ({"link":False},{"competing":True},{"skew":.20},{"forward":.20},{"forward":-.04}):
        ctl=armed()
        assert sample(ctl,clear,1.,**changes)==(0.,0.) and ctl.guard.state=="STOPPED",changes
    ctl=armed()
    assert sample(ctl,hit,1.)==(0.,0.) and ctl.guard.state=="STOPPED"
    ctl=armed()
    assert ctl.tick(1.26,True,False)==(0.,0.) and ctl.guard.state=="STOPPED"
    # The default back wall at 2.5 m blocks the forward gate of the
    # planned pass. An apparently open side alone cannot approve a route.
    ctl=armed(task="go")
    for t in (1.,1.1,1.2):
        assert sample(ctl,hit,t)==(0.,0.)
    assert ctl.guard.state=="STOPPED" and ctl.mission.reason=="两侧均无可用通道"
    ctl=armed(task="go")
    pole=synthetic_scene(k,cal,[((-.09,.99,0.),(.09,1.10,.34))],wall=4.8)
    hit=pole,k,assess_3d(pole,k,cal)
    assert sample(ctl,hit,1.)==(0.,0.) and ctl.mission.phase=="BRAKE"
    for t in (1.1,1.2,1.3):
        assert sample(ctl,hit,t,forward=.02)==(0.,0.)
    vx,wz=sample(ctl,hit,1.4,forward=.02)
    assert vx==0. and .39<abs(wz)<.43 and wz*ctl.mission.side<0
    assert sample(ctl,hit,1.5,forward=.02,yaw=-4*ctl.mission.side)==(0.,0.)
    assert ctl.guard.state=="STOPPED"
    # A chassis that keeps rolling must never receive a turn request.
    ctl=armed(task="go")
    for i in range(23):
        assert sample(ctl,hit,1.+i*.1,forward=.016*i)==(0.,0.)
    assert ctl.guard.state=="STOPPED" and "未稳定" in ctl.guard.reason
    # A pole inside the calibrated pivot sweep forbids even stationary yaw.
    close=synthetic_scene(k,cal,[((-.05,.20,0.),(.05,.30,.34))],wall=4.8)
    close_hit=close,k,assess_3d(close,k,cal)
    ctl=armed(task="go")
    for t in (1.,1.1,1.2):
        assert sample(ctl,close_hit,t)==(0.,0.)
    assert ctl.guard.state=="STOPPED" and "转身" in ctl.guard.reason
    # Do not begin a manoeuvre that cannot finish before the target.
    ctl=armed(task="go")
    for i in range(1,151):
        assert sample(ctl,clear,.9+i*.1,forward=.01*i)==(.1,0.)
    for t in (16.,16.1,16.2):
        assert sample(ctl,hit,t,forward=1.5)==(0.,0.)
    assert ctl.guard.state=="STOPPED" and "纵深不足" in ctl.guard.reason
    ctl=LabControl(LabMission(cal,.45,.27,"go"),0.,start_turn=True)
    for i in range(9):
        assert sample(ctl,hit,i*.1)==(0.,0.)
    assert sample(ctl,clear,.9)==(0.,0.) and ctl.guard.state=="STOPPED"
    # Initial obstruction remains forbidden for a normal hardware start
    # and all straight tests. Even opt-in requires a stable, stationary view.
    for task,allow in (("step",True),("go",False)):
        ctl=LabControl(LabMission(cal,.45,.27,task),0.,start_turn=allow)
        assert sample(ctl,hit,0.)==(0.,0.) and ctl.guard.state=="STOPPED"
        assert np.any(ctl.mission.observed==2)
    for fault in ("clear","moving","none"):
        ctl=LabControl(LabMission(cal,.45,.27,"go"),0.,start_turn=True)
        for i in range(13):
            assert sample(ctl,hit,i*.1)==(0.,0.)
        cmd=sample(ctl,clear if fault=="clear" else hit,1.3,forward=.05 if fault=="moving" else 0.)
        assert cmd==(0.,0.)
        if fault=="none":
            assert ctl.mission.phase=="LOOK_OUT"
            vx,yaw=sample(ctl,hit,1.4)
            assert vx==0. and abs(yaw)>.39
        else:
            assert ctl.guard.state=="STOPPED"
    ctl=LabControl(LabMission(cal,.45,.27,"step"),0.)
    for i in range(9):
        sample(ctl,clear,.1*i)
    assert sample(ctl,clear,.9,forward=1.)==(0.,0.) and ctl.guard.state=="STOPPED"
    with TemporaryDirectory() as tmp:
        ctl.save(Path(tmp))
        with (Path(tmp)/"trace.csv").open(encoding="utf-8-sig") as f:
            assert list(csv.reader(f))[-1][-2:]==["0.0","0.0"]
    # At 30 Hz, mm-level jitter must not be counted as metres of extra travel.
    rng=np.random.RandomState(18)
    mission=LabMission(cal,.45,.27,"go")
    origin=Pose(0.,.27,0.)
    mission.update(*clear,origin,0.)
    for i in range(1,981):
        p=Pose(rng.normal(0,.003),.27+i/300.+rng.normal(0,.003),0.)
        mission.update(*clear,p,i/30.)
        if mission.phase=="STOP":
            break
    assert mission.arrived, mission.reason
    print("PASS: monitor, odometry, bounded step, stop latch, timestamps, loss, competing control, yaw sign, standstill, turn sweep, near-start interlock, jitter")


if __name__=="__main__":
    run()
