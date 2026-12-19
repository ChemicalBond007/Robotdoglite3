"""Hardware-free tests for the Lite3 clock, extrinsics and 20 cm stop."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as Obj
from unittest.mock import patch

import numpy as np

from box_measure import box_estimate
from check_capture import pair
from check_corridor import example_calibration, synthetic_scene
from check_lab import sample
from corridor_geometry import assess_3d, _rays, Intrinsics
from floor_measure import measure
from lab_capture import Recorder, read_meta, frames
from lab_run import LabControl
from motion_time import MotionTime
from stop20 import Stop20Mission, SPEED, TARGET_M


def reject(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("expected rejection")


def clocks(k,cal):
    wall,mono=1781679150000000000,5882777000000
    clock=Obj(now=lambda:Obj(nanoseconds=wall))
    with patch.object(time,"monotonic_ns",return_value=mono),patch.object(time,"time_ns",return_value=wall):
        t=MotionTime(clock)
        assert t.convert("imu",mono-10000000)==wall-10000000
        assert t.convert("odom",mono-7000000)==wall-7000000
        reject(lambda:t.convert("imu",mono-10000000))
        reject(lambda:t.convert("odom",wall))
        reject(lambda:MotionTime(clock).convert("imu",mono-310000000))
        reject(lambda:MotionTime(clock).convert("odom",mono+60000000))
        assert MotionTime(clock).convert("imu",wall)==wall
        with TemporaryDirectory() as folder:
            path=Path(folder)/"time.l3cap"
            raw=synthetic_scene(k,cal)
            image,info=pair(k,raw,0)
            image.header.stamp=Obj(sec=wall//10**9,nanosec=0)
            header=Obj(stamp=Obj(sec=mono//10**9,nanosec=mono%10**9),frame_id="base")
            q=Obj(x=0.,y=0.,z=0.,w=1.)
            imu=Obj(header=header,linear_acceleration=q,angular_velocity=q,orientation=q)
            odom=Obj(header=header,child_frame_id="body",pose=Obj(pose=Obj(position=q,orientation=q)))
            with path.open("xb") as out:
                rec=Recorder(out,cal,5,8,"/leg_odom2",motion_time=MotionTime(clock))
                for ch,msg in (("imu",imu),("odom",odom),("depth",image),("info",info)):
                    rec.receive(ch,msg,wall)
                assert rec.count["paired_imu"]==rec.count["paired_odom"]==1
            with path.open("rb") as f:
                read_meta(f)
                row=next(frames(f))[0]
                for key in ("imu","odom"):
                    assert row[key]["stamp_ns"]==wall and row[key]["source_stamp_ns"]==mono
            ctl=LabControl(Stop20Mission(cal,.45,.27),0.,monitor=True,motion_time=MotionTime(clock))
            ctl.imu(imu,wall,0.)
            ctl.odom(odom,wall,0.)
            assert ctl.guard.stamps=={"imu":wall,"odom":wall}
        wall+=30000000
        reject(lambda:t.convert("imu",mono))


def geometry(cal):
    k=Intrinsics(848,480,425.,425.,424.,240.)
    level=replace(cal,camera_height_m=.4169,pitch_down_deg=19.47,roll_right_down_deg=.75,
                  camera_forward_m=0.)
    c=replace(level,camera_forward_m=-.03,camera_right_m=.026,yaw_right_deg=2.)
    rr,rf,ru=_rays(k,c)
    depth=np.minimum(2.42,c.camera_height_m/np.maximum(.00001,-ru))
    np.testing.assert_allclose(measure(np.round(depth*1000).astype('uint16'),k),
                               [41.69,19.47,.75],atol=.06)
    assert measure(np.zeros_like(depth),k) is None and measure(np.full_like(depth,1300),k) is None
    z=(.60-c.camera_forward_m)/rf
    h=c.camera_height_m+ru*z
    hit=(abs(rr*z+c.camera_right_m)<.20)&(h>0)&(h<.32)
    depth[hit]=z[hit]
    data=np.round(depth*1000).astype('uint16')
    np.testing.assert_allclose(box_estimate(data,k,level,.60)[:3],[-3.,2.6,2.],atol=.2)
    assert box_estimate(data*0,k,level,.60) is None


def run():
    k,cal=example_calibration()
    clocks(k,cal)
    geometry(cal)
    def frame(d):
        boxes=[] if d is None else [((-.15,d,0.),(.15,d+.1,.34))]
        raw=synthetic_scene(k,cal,boxes)
        return raw,k,assess_3d(raw,k,cal)

    for invalid in (-1,0,21,float('nan'),float('inf')):
        reject(lambda:Stop20Mission(cal,.45,.27,invalid))
    # Synthetic only. The 2 cm test fixture is not a real measured brake distance.
    ctl=LabControl(Stop20Mission(cal,.45,.27,2.),0.)
    y=0.
    crossed=False
    for i in range(250):
        gap=1.2-y
        cmd=sample(ctl,frame(gap),i*.1,y)
        if ctl.guard.state=="STOPPED":
            break
        if gap<1.:
            assert cmd==(SPEED,0.)
            crossed=True
        y+=cmd[0]*.1
    assert crossed and ctl.mission.braked and cmd==(0.,0.) and abs(gap-.02-TARGET_M)<.001
    assert sample(ctl,frame(None),26.,y)==(0.,0.)
    f=frame(.60)
    monitor=LabControl(Stop20Mission(cal,.45,.27),0.,monitor=True)
    for i in range(15):
        assert sample(monitor,f,.1*i)==(0.,0.)
    assert monitor.ready
    blank=np.zeros_like(f[0])
    for obs,kw in ((frame(None),{}),(frame(.40),{}),(f,{"skew":.2}),
                   ((blank,k,assess_3d(blank,k,cal)),{}),(f,{"competing":True}),(f,{"link":False})):
        ctl=LabControl(Stop20Mission(cal,.45,.27,2.),0.)
        for i in range(10):
            cmd=sample(ctl,f,.1*i)
        assert cmd==(SPEED,0.)
        assert sample(ctl,obs,1.,**kw)==(0.,0.) and ctl.guard.state=="STOPPED"
        assert not ctl.mission.braked
    for val,coast in ((.60,None),(.20,2.)):
        ctl=LabControl(Stop20Mission(cal,.45,.27,coast),0.)
        assert sample(ctl,frame(val),0.)==(0.,0.) and ctl.guard.state=="STOPPED"
    print("PASS: clocks, capture, camera pose, no drive in monitor, 1 m crossing, 20 cm target, loss/stop latch")


if __name__=="__main__":
    run()
