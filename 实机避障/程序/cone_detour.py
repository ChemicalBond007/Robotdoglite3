"""Single upright cone on a clear level floor. Never suppress a depth return."""
import math

import numpy as np
from corridor_geometry import _rays
from local_detour import wrapped
from triangle_detour import TriangleMission


def cone_axis(depth,k,plane,cal,near):
    """Fit the axis of a taper using the visible lower body, not the orange tip.

    For horizontal coordinates u,v at height h the radial constraint is
    (u-x)^2 + (v-y)^2 = (a+b*h)^2. The expanded form is linear in x,y
    plus three nuisance parameters. Inconsistent geometry vetoes a turn.
    """
    rr,rf,ru=_rays(k,cal)
    skip=max(1,k.width//350)
    sub=np.s_[::skip,::skip]
    raw=depth[sub]
    d=raw.astype(np.float32)*.001
    right=cal.camera_right_m+rr[sub]*d
    front=cal.camera_forward_m+rf[sub]*d
    height=plane.height_above(right,front,cal.camera_height_m+ru[sub]*d)
    keep=((raw>0)&(raw<65535)&(height>=.105)&(height<=.34)&
          (np.abs(right)<cal.half_width_m+.25)&(front>=near-.06)&(front<near+.29))
    if np.count_nonzero(keep)<80:
        return None
    u,v,h=[a[keep].astype(np.float64) for a in (right,front,height)]
    v-=near
    if len(u)>3200:
        step=(len(u)+3199)//3200
        u,v,h=[a[::step] for a in (u,v,h)]
    if np.ptp(u)<.09 or np.ptp(h)<.16:
        return None
    c=np.column_stack((2*u,2*v,np.ones_like(u),h,h*h))
    q=u*u+v*v
    good=np.ones(len(u),dtype=bool)
    for tol in (.022,.012,.009):
        if good.sum()<max(70,len(u)*.80):
            return None
        p,_,rank,_=np.linalg.lstsq(c[good],q[good],rcond=None)
        if rank<5 or not np.isfinite(p).all():
            return None
        x,y=p[:2]
        radius=np.hypot(u-x,v-y)
        good=np.abs(c@p-q)<=2*tol*radius
    if good.sum()<.8*len(u) or not .04<=y<=.215 or abs(x)>cal.half_width_m+.15:
        return None
    radii=[]
    for lo,hi in ((.105,.17),(.175,.25),(.26,.34)):
        band=good & (h>=lo) & (h<hi)
        if band.sum()<15 or np.ptp(u[band])<.065:
            return None
        a,b=np.percentile(u[band],[2,98])
        if abs(.5*(a+b)-x)>.04:
            return None
        radii.append(float(np.median(radius[band])))
    if not .04<radii[2]<radii[0]-.008 or radii[0]>.20:
        return None
    return float(x),float(y+near),radii[0]


def static_summary(snaps,planes,cal,configured):
    """Locate a stationary cone beyond the stop gate for display only."""
    centers=[]
    for (raw,k),plane in zip(snaps,planes):
        if plane is None:
            continue
        sub=np.s_[::3,::3]
        rr,rf,ru=(d[sub] for d in _rays(k,cal))
        d=raw[sub].astype(np.float32)*.001
        r,f=cal.camera_right_m+rr*d,cal.camera_forward_m+rf*d
        h=plane.height_above(r,f,cal.camera_height_m+ru*d)
        mask=(d>0)&(f>.10)&(f<2.40)&(abs(r)<=cal.half_width_m)&(h>=.105)&(h<=.34)
        if not mask.any():
            continue
        fit=cone_axis(raw,k,plane,cal,float(f[mask].min()))
        if fit is not None:
            centers.append(fit[:2])
    print("路锥轴线拟合 %d/%d 帧"%(len(centers),len(snaps)))
    if len(centers)<max(3,.6*len(snaps)):
        print("未稳定定位路锥。空场时正常，有锥时请核对画面。")
        return
    lo,mid,hi=np.percentile(centers,[10,50,90],axis=0)
    if np.max(hi-lo)>.05:
        print("路锥位置波动，保持禁动。")
        return
    print("路锥轴线%s  前方 %.1f cm，右侧 %+.1f cm。底座尺寸未实测。"%(
        "（按当前标定）" if configured else "（仅预览假设）",100*mid[1],100*mid[0]))
    if mid[1]>1.2:
        print("路锥在一米触发区外，接近后才计算实际绕行方向。")


class ConeMission(TriangleMission):
    """The square base must be centered on the upright cone and bounded on site."""
    MAX_X=.85

    def __init__(self,cal,turn_radius,front_offset,base_cm=40.):
        super().__init__(cal,turn_radius,front_offset)
        if not 25.<=base_cm<=55.:
            raise ValueError("请核实底座较长边的上限，单位厘米")
        self.base_cm=base_cm
        self.base_radius=base_cm*.01/math.sqrt(2.)+.03
        self.cone=None
        self.brake_hits=[]

    def confirm_brake(self,result,now):
        # Remain stationary if the cone flickers across the one-metre gate.
        # Never resume straight ahead on a missing hit.
        if now-self.brake_since>2.:
            self.stop("停车后未能稳定复核路锥")
            return False
        if result.state!="DANGER" or result.forward_m is None:
            self.brake_hits.clear()
            return False
        self.brake_hits.append(result.forward_m)
        if max(self.brake_hits)-min(self.brake_hits)>.05:
            self.stop("停车时路锥位置变化")
            return False
        if len(self.brake_hits)<2:
            return False
        self.brake_hits.clear()
        return True

    def observe(self,depth,k,plane,pose,x,y):
        super().observe(depth,k,plane,pose,x,y)
        if self.phase!="CRUISE":
            return
        self.cone=None
        fit=cone_axis(depth,k,plane,self.cal,self.front_y-y)
        if fit is None or fit[2]>self.base_cm*.005:
            return
        r,f,_=fit
        yaw=math.radians(wrapped(pose.heading_deg-self.anchor.heading_deg))
        cs,sn=math.cos(yaw),math.sin(yaw)
        self.cone=(x+cs*r+sn*f,y-sn*r+cs*f)

    def turn_free(self,x,y):
        if self.cone is None:
            return False
        cx,cy=self.cone
        return (math.hypot(cx-x,cy-y)>=self.turn_margin+self.base_radius
                and super().turn_free(x,y))

    def leg_clearance(self,x,y,heading,distance,lookahead=1.):
        room=super().leg_clearance(x,y,heading,distance,lookahead)
        if self.cone is None:
            return 0.
        cx,cy=self.cone
        a=math.radians(heading)
        sn,cs=math.sin(a),math.cos(a)
        dx,dy=cx-x,cy-y
        along=sn*dx+cs*dy
        if -self.turn_radius-self.base_radius<=along<=distance+self.front_offset+lookahead+self.base_radius:
            room=min(room,abs(cs*dx-sn*dy)-self.base_radius)
        return room

    def choose(self,x,y):
        px,py=self.turn_center(x,y,self.last_pose.heading_deg)
        if self.cone is None:
            return self.stop("未可靠定位路锥轴线，保留障碍，禁止绕行")
        if not self.turn_free(px,py):
            return self.stop("路锥底座或近物进入转身范围")
        cx,cy=self.cone
        sides=(-1,1) if cx>=0 else (1,-1)
        # Shortest sideways departure first. Every proposed gate crossing
        # must have live sight lines past the near face, on the chosen side.
        for cm in range(30,83):
            for side in sides:
                if side in self.tried:
                    continue
                ax=side*cm*.01
                radius=self.turn_margin+self.base_radius+.014
                tangent=math.sqrt(max(0.,radius*radius-(cx-ax)**2))
                first=max(tangent+.0001,self.front_y+.181-cy,.10)
                if first>.40:
                    continue
                for extra in (first,.15,.20,.25,.30,.35,.40):
                    ay=cy+extra
                    if ay<self.front_y+.18 or ay<=py:
                        continue
                    if math.hypot(cx-ax,cy-ay)<self.turn_margin+self.base_radius+.014:
                        continue
                    slope=(ax-px)/(ay-py)
                    gate=px+slope*(self.front_y-py)
                    if np.count_nonzero(abs(self.open_cols-round(gate/self.CELL))<=4)<6:
                        continue
                    angle=math.degrees(math.atan(abs(slope)))
                    if angle<13.5 or not self._triangle(px,py,ax,angle-1.2,side):
                        continue
                    path=self._triangle(px,py,ax,angle,side)
                    if not path:
                        continue
                    self.plan=path
                    self.side=side
                    self.out_angle=self.bend_angle=angle
                    self.bend=self.lane=ax
                    self.tried.add(side)
                    return self.transition("LOOK_OUT")
        self.plan=[]
        return self.stop("横移限制内没有足够的路锥绕行净空")

    def update(self,depth,k,result,pose,now):
        if self.anchor is not None and abs(self.relative(pose)[0])>=self.MAX_X:
            return self.stop("横移达到 85 cm 限制")
        return super().update(depth,k,result,pose,now)
