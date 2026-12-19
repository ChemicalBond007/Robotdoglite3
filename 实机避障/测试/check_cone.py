"""Offline cone geometry checks. Collision ground truth is never given to control."""
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"程序"))
import check_cruise as c
from corridor_geometry import _rays, assess_3d
from cone_detour import cone_axis,ConeMission


def scene(k,x,y,yaw,offset,side=.32,gap=1.55,noise=0.,rng=None,cal=c.CAL):
    rr,rf,ru=_rays(k,cal)
    s,b=math.sin(math.radians(yaw)),math.cos(math.radians(yaw))
    cx=x+(c.PIVOT+cal.camera_forward_m)*s+cal.camera_right_m*b
    cy=y+(c.PIVOT+cal.camera_forward_m)*b-cal.camera_right_m*s
    rx,ry=rr*b+rf*s,rf*b-rr*s
    z=cal.camera_height_m
    depth=np.minimum(z/np.maximum(1.e-6,-ru), (12.-cy)/np.maximum(ry,1.e-5))
    depth=np.minimum(depth,np.where(rx>=0.,4.5-cx,4.5+cx)/np.maximum(abs(rx),1.e-5))
    dx,dy=cx-offset,cy-gap-c.PIVOT
    # Upright taper, independent of the controller's fit.
    h=.67
    slope=(side*.42-.04)/h
    r=side*.42-slope*z
    a=rx*rx+ry*ry-(slope*ru)**2
    b=dx*rx+dy*ry+r*slope*ru
    q=dx*dx+dy*dy-r*r
    disc=b*b-a*q
    t=(-b-np.sqrt(np.maximum(0.,disc)))/np.where(abs(a)>1e-7,a,1.e-7)
    depth=np.where((disc>0)&(t>0)&(z+t*ru>=0.)&(z+t*ru<h),np.minimum(t,depth),depth)
    # Square base only 2.5 cm high, invisible to the 10 cm obstacle predicate.
    lo,hi=-np.inf,np.inf
    for start,d,low,high in ((dx,rx,-side/2,side/2),(dy,ry,-side/2,side/2),(z,ru,0.,.025)):
        den=np.where(d==0,1.e-9,d)
        l,u=(low-start)/den,(high-start)/den
        lo=np.maximum(lo,np.minimum(l,u))
        hi=np.minimum(hi,np.maximum(l,u))
    depth=np.where((lo>0)&(lo<hi),np.minimum(depth,lo),depth)
    if noise:
        depth+=rng.normal(0.,noise,depth.shape)
    raw=np.rint(depth*1000).astype(np.uint16)
    return raw,k,assess_3d(raw,k,cal,boxes=True)


def run(offset,side=.32,scale=4,base=40.,noise=0.,dt=.13,gap=1.55):
    k=c.intrinsics(scale)
    nav=ConeMission(c.CAL,.45,c.PIVOT,base)
    fb=c.CruiseFeedback(c.LabControl(nav,0.),("odom","base_link"),())
    fb.boxes=True
    x=y=yaw=peak=0.
    clearance=99.
    rng=np.random.RandomState(4321)
    for i in range(round(85/dt)):
        obs=scene(k,x,y,yaw,offset,side,gap,noise,rng)
        v,w=c.feed(fb,obs,i*dt,x,y,yaw)
        peak=max(peak,abs(x))
        if fb.ctl.guard.state=='STOPPED' or y>=4.40:
            break
        assert not v or obs[-1].state=="CLEAR"
        angle=math.radians(yaw)
        dx,dy=offset-x,gap+c.PIVOT-y
        a,b=math.sin(angle),math.cos(angle)
        if w and not v:
            dist=math.hypot(dx,dy)-nav.turn_radius-side/math.sqrt(2.)
        else:
            dist=math.hypot(max(0.,abs(b*dx-a*dy)-c.CAL.half_width_m),
                            max(0.,abs(a*dx+b*dy)-c.PIVOT))-side/math.sqrt(2.)
        clearance=min(clearance,dist)
        x+=v*dt*a
        y+=v*dt*b
        yaw-=math.degrees(w)*dt
    print('SIM cone',offset,side,'peak',round(peak,3),'gap',round(clearance,3),
          'x',round(x,3),'y',round(y,3),'state',fb.ctl.guard.state,fb.ctl.guard.reason,nav.cone,flush=True)
    assert peak<=.85 and clearance>0
    if fb.ctl.guard.state=='STOPPED':
        assert v==w==0.
    else:
        assert nav.completed==1 and y>=4.4 and abs(x)<.04 and abs(yaw)<1.3 and len(nav.turns)==3 and v>0.
        if abs(offset)>.04:
            assert nav.turns[0][5]*offset<0.
    return fb


def checks():
    from local_detour import Pose
    from cruise_probe import candidate
    from dataclasses import replace
    k=c.intrinsics(1)
    for x in (-.10,.10):
        data=scene(k,0.,0.,0.,x,gap=.94)
        msg=candidate(*data,(c.CAL,c.PIVOT,.45),True,True)
        assert ("右绕" if x<0 else "左绕") in msg,msg
    raw,k,hit=c.scene(k,0.,0.,0.,[(0.,.80,.34,.32,.38)])
    assert cone_axis(raw,k,hit.ground_plane,c.CAL,hit.forward_m) is None
    nav=ConeMission(c.CAL,.45,c.PIVOT)
    nav.anchor=Pose(0.,c.PIVOT,0.)
    nav.brake_since=0.
    clear=replace(hit,state='CLEAR',forward_m=None)
    for tick in range(24):
        assert not nav.confirm_brake(hit if tick%2 else clear,tick*.1)
        assert nav.command==(0.,0.)
        if nav.phase=='STOP':
            break
    assert nav.phase=='STOP'
    nav=ConeMission(c.CAL,.45,c.PIVOT)
    nav.anchor=Pose(0.,c.PIVOT,0.)
    assert nav.update(raw,k,hit,Pose(.851,c.PIVOT,0.),0.)==(0.,0.) and nav.phase=="STOP"
    for offset in (0.,.12,-.12):
        fb=run(offset,noise=.002)
        assert fb.nav.completed==1 and fb.ctl.guard.state=='FORWARD'
    blocked=run(0.,base=55.)
    assert blocked.ctl.guard.state=='STOPPED' and not blocked.nav.turns
    if '--full' in sys.argv:
        fb=run(0.,scale=1,dt=.14)
        assert fb.nav.completed==1
    print("PASS centered and offset cones, bounded lateral travel, geometry veto and stationary recheck")


if __name__=='__main__':
    checks()
