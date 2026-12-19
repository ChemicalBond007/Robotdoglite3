"""ROS-free continuous patrol tests using depth ray casting and independent odometry."""
from types import SimpleNamespace as M
import math
import sys

import numpy as np

from corridor_geometry import Intrinsics, Calibration, _rays, assess_3d
from lab_run import LabControl
from lab_mission import LabMission
from cruise_feedback import CruiseFeedback, PoseMatch, stop_evidence, bridge_frames

# Camera intrinsics from the lab. These hypothetical mounting offsets, body and
# scene are test fixtures only. This script does not read or write robot settings.
CAL = Calibration(.4168, -.04, 0., 19.49, 0., .69, .44, .06)
PIVOT = .274


def intrinsics(scale):
    return Intrinsics(848//scale, 480//scale, 428.8/scale, 428.8/scale, 423.21/scale, 246.66/scale)


def scene(k, x, y, heading, objects, cal=CAL, pivot=PIVOT):
    rr,rf,ru = _rays(k,cal)
    s,c = math.sin(math.radians(heading)),math.cos(math.radians(heading))
    cx = x+(pivot+cal.camera_forward_m)*s+cal.camera_right_m*c
    cy = y+(pivot+cal.camera_forward_m)*c-cal.camera_right_m*s
    rx,ry = rr*c+rf*s,rf*c-rr*s
    distance = np.minimum(cal.camera_height_m/np.maximum(1.e-5,-ru), (25.-cy)/np.maximum(ry,1.e-5))
    distance = np.minimum(distance, np.where(rx>=0.,4.5-cx,4.5+cx)/np.maximum(abs(rx),1.e-5))
    for offset,gap,width,length,height in objects:
        if cy > gap+pivot+length+.50 or cy < gap-7.:
            continue
        lo,hi = -np.inf,np.inf
        for start,delta,low,high in ((cx,rx,offset-width/2,offset+width/2),
                                     (cy,ry,gap+pivot,gap+pivot+length),
                                     (cal.camera_height_m,ru,0.,height)):
            den = np.where(delta==0,1.e-9,delta)
            t1,t2 = (low-start)/den,(high-start)/den
            lo = np.maximum(lo,np.minimum(t1,t2))
            hi = np.minimum(hi,np.maximum(t1,t2))
        distance = np.where((lo>0)&(lo<hi),np.minimum(distance,lo),distance)
    raw = np.round(distance*1000).astype("uint16")
    return raw,k,assess_3d(raw,k,cal)


def header(t, frame):
    s,ns = divmod(t,10**9)
    return M(stamp=M(sec=s,nanosec=ns),frame_id=frame)


def odom(t,x,y,heading,anonymous=True):
    h = -math.radians(heading)/2
    q = M(x=0.,y=0.,z=math.sin(h),w=math.cos(h))
    pose = M(pose=M(position=M(x=y,y=-x,z=.3),orientation=q))
    return (M(header=header(t,"odom"),pose=pose),
            M(header=header(t+50_000,"" if anonymous else "odom"),
              child_frame_id="" if anonymous else "base_link",pose=pose))


def feed(fb, obs, now, x, y, heading, competing=False):
    t = round((10+now)*1e9)
    imu = M(header=header(t,"base_link"),linear_acceleration=M(x=0,y=0,z=9.81))
    fb.imu(imu,t+100000,now)
    pair = odom(t,x,y,heading)
    for index in ((0,1) if round(now*10)%2 else (1,0)):
        fb.motion(index,pair[index],t+100000,now)
    fb.observe((header(t,"depth"),now+.35,*obs),t+100000,now)
    return fb.tick(now,True,competing)


def feedback(monitor=False):
    ctl = LabControl(LabMission(CAL,.45,PIVOT,"cruise"),0.,monitor)
    return CruiseFeedback(ctl,("odom","base_link"),())


def run_scene(objects, distance=8., scale=4, duration=170., dt=.1):
    k = intrinsics(scale)
    fb = feedback()
    nav = fb.nav
    x = y = heading = 0.
    phases = []
    sides = []
    min_clearance = 99.
    pivot_min = 99.
    for i in range(int(duration/dt)):
        now = i*dt
        obs = scene(k,x,y,heading,objects)
        speed,omega = feed(fb,obs,now,x,y,heading)
        if not phases or nav.phase != phases[-1]:
            phases.append(nav.phase)
            if nav.phase=="OUT":
                sides.append(nav.side)
        if fb.ctl.guard.state=="STOPPED":
            assert (speed,omega)==(0.,0.)
            break
        if speed or omega:
            assert fb.ready()
        assert not speed or obs[-1].state=="CLEAR"
        for ox,oy,w,l,h in objects:
            dx=max(abs(x-ox)-w/2,0.)
            dy=max(oy+PIVOT-y,y-oy-PIVOT-l,0.)
            # Ground-truth tests only. Check the full turning disk on pivots,
            # and use separating axes for the oriented walking footprint.
            # The assumed test body is symmetric about its pivot.
            if speed==0. and omega:
                pivot_min = min(pivot_min, math.hypot(dx,dy))
            sn,cs = math.sin(math.radians(heading)),math.cos(math.radians(heading))
            rx,ry = x-ox,y-(oy+PIVOT+l/2)
            half = CAL.half_width_m
            overlap_gap = max(abs(rx)-w/2-half*abs(cs)-PIVOT*abs(sn),
                              abs(ry)-l/2-half*abs(sn)-PIVOT*abs(cs),
                              abs(rx*cs-ry*sn)-half-abs(cs)*w/2-abs(sn)*l/2,
                              abs(rx*sn+ry*cs)-PIVOT-abs(sn)*w/2-abs(cs)*l/2)
            min_clearance = min(min_clearance,overlap_gap)
        if y>=distance:
            break
        x+=speed*dt*math.sin(math.radians(heading))
        y+=speed*dt*math.cos(math.radians(heading))
        heading-=math.degrees(omega)*dt
    print("SIM",k.width,k.height,"t %.1f y %.3f x %.3f yaw %.2f"%(now,y,x,heading),
          fb.ctl.guard.state, fb.ctl.guard.reason, nav.completed, sides, phases,flush=True)
    assert nav.map_rgb().shape==(201,241,3)
    print("min footprint gap %.4f, pivot clearance %.4f"%(min_clearance,pivot_min), flush=True)
    assert min_clearance > 0. and pivot_min >= nav.turn_radius
    return fb, sides, min_clearance, speed, omega

TWO=((.1,1.60,.30,.24,.33),(-.1,5.20,.30,.24,.33))

def check_feedback():
    from copy import deepcopy
    from cruise_feedback import endpoint_ids
    from unittest.mock import MagicMock

    # Both arrival orders. Do not alter the unnamed Odometry to pass a check.
    for x in (True,False):
        pair = PoseMatch(("odom","base_link"))
        a,b = odom(1_000_000_000,0.,0.,0.)
        order = (0,1) if x else (1,0)
        assert pair.receive(order[0],(a,b)[order[0]]) is None
        assert pair.receive(order[1],(a,b)[order[1]]) is a
        assert pair.last_pair==1_000_000_000 and (b.header.frame_id,b.child_frame_id)==("","")
    for error in ("frame","name","changed","position","time","repeat","badquat","nan"):
        pair = PoseMatch(("odom","base_link"))
        a,b = deepcopy(odom(1_000_000_000,0.,0.,0.))
        b=deepcopy(b)
        if error=="frame": a.header.frame_id=""
        if error=="name": b.child_frame_id="other_body"
        if error=="position": b.pose.pose.position.y=.03
        if error=="badquat": b.pose.pose.orientation.w=0.
        if error=="nan": b.pose.pose.position.y=math.nan
        if error=="time": b.header.stamp.nanosec=10_000_000
        try:
            pair.receive(0,a)
            if error=="repeat": pair.receive(0,a)
            received=pair.receive(1,b)
            if error=="changed":
                pair.receive(1,odom(1_020_000_000,0.,0.,0.,False)[1])
            assert error=="time" and received is None, error
        except ValueError:
            assert error!="time"
    samples=[(i*20_000_000,.50,8.0,34.) for i in range(30)]
    assert stop_evidence(samples,600_000_000)
    assert not stop_evidence(samples,990_000_000)
    assert not stop_evidence(samples[::6],600_000_000)
    samples[-1]=(580_000_000,.54,8.0,34.)
    assert not stop_evidence(samples,600_000_000)
    def named(t):
        return [M(node_namespace="/",node_name="motion_receiver",endpoint_gid=[1]*24,
                  topic_type={"/leg_odom":"geometry_msgs/msg/PoseWithCovarianceStamped",
                              "/leg_odom2":"nav_msgs/msg/Odometry","/imu/data":"sensor_msgs/msg/Imu"}[t])]
    node=MagicMock()
    node.get_publishers_info_by_topic.side_effect=named
    node.count_publishers.return_value=0
    fb=feedback()
    fb.endpoints=endpoint_ids(node)
    fb.graph(node,["/motion_sender"])
    assert not fb.fault and not node.create_publisher.called
    node.count_publishers.return_value=1
    fb.graph(node,["/motion_sender"])
    assert fb.fault and fb.ctl.guard.state=="STOPPED"
    native=CruiseFeedback(feedback().ctl,("odom","base_link"),(),native=True)
    native.imu(M(header=header(10**9,"imu"),linear_acceleration=M(x=0,y=0,z=9.81)),10**9,0.)
    native.motion(1,odom(10**9,0.,0.,0.,False)[1],10**9+100000,0.)
    assert native.ctl.frames==("odom","base_link") and native.ready()
    native.motion(1,odom(2*10**9,0.,0.,0.)[1],2*10**9,1.)
    assert native.fault
    try:
        bridge_frames("// leg_odom_data.header.frame_id = \"odom\";")
        raise AssertionError("comments do not establish a frame")
    except ValueError:
        pass


def check_stops():
    k=intrinsics(4)
    clear=scene(k,0.,0.,0.,[])
    for cause in ("depth","link","competing","imu","odom","unknown","manual","monitor"):
        fb=feedback(monitor=cause=="monitor")
        for i in range(16):
            cmd=feed(fb,clear,i*.1,0.,0.,0.)
            if cause=="monitor":
                assert cmd==(0.,0.)
        ctl=fb.ctl
        if cause=="monitor":
            assert ctl.ready
            continue
        assert cmd==(.1,0.) and fb.ready()
        if cause=="unknown":
            empty=np.zeros_like(clear[0])
            feed(fb,(empty,k,assess_3d(empty,k,CAL)),1.6,0.,0.,0.)
        elif cause=="manual":
            ctl.guard.stop("收到 SIGINT")
        elif cause in ("depth","imu","odom"):
            ctl.guard.expires[cause]=1.55
        assert fb.tick(1.6,cause!="link",cause=="competing")== (0.,0.)
        assert ctl.guard.state=="STOPPED"
        assert feed(fb,clear,1.7,0.,0.,0.)==(0.,0.)
    fb,sides,_,v,w=run_scene(((0.,1.60,7.6,.1,.55),),3.)
    assert fb.ctl.guard.state=="STOPPED" and not sides and (v,w)==(0.,0.)
    assert "通道" in fb.ctl.guard.reason


def main():
    check_feedback()
    check_stops()
    f,s,_,v,w=run_scene([],11.)
    assert not s and f.nav.y>10.99 and v==.1 and f.ctl.guard.state=="FORWARD"
    for sign in (1,-1):
        boxes=[(sign*x,*dims) for x,*dims in TWO]
        f,s,_,v,w=run_scene(boxes,scale=1 if "--full" in sys.argv else 4)
        assert f.nav.completed==2 and s==[-sign,sign] and f.nav.phase=="CRUISE"
        assert abs(f.nav.x)<.025 and f.nav.y>=8. and v==.1
    # Slow, coupled streams used to trip the stop latch while collecting
    # the initial pose pairs. The chassis must stand still until ready.
    objects=((0.,1.35,.476,.30,.39),(.17,5.15,.42,.26,.32),(-.165,9.1,.40,.29,.30))
    fb,_,_,speed,_=run_scene(objects,12.5,scale=4,duration=240.,dt=.13)
    assert fb.nav.completed==3 and fb.nav.y>=12.5 and speed==.1
    print("PASS: named/paired odometry, stop on faults, no gap, clear > 90 s, repeated detours and return")


if __name__=="__main__":
    main()
