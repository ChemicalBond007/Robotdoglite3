"""Short, depth-observed detours on level ground; right/forward metres and clockwise degrees."""
from dataclasses import dataclass
import math

import numpy as np
from corridor_geometry import MIN_HEIGHT_MM, _rays
from lite3_ros import FORWARD_MPS


def wrapped(angle):
    return (angle+180.)%360.-180.


@dataclass(frozen=True)
class Pose:
    right: float
    forward: float
    heading_deg: float


class LocalDetour:
    """Receives only RGB-D geometry and odometry. All turns are made at zero forward speed."""

    descriptions = {"CRUISE":"沿原方向前进","BRAKE":"停车复核","LOOK_OUT":"转向候选通道","OUT":"向外绕行",
                    "FACE_ROUTE":"转回原朝向","PASS":"沿侧方通道通过","LOOK_IN":"观察回线路径",
                    "MERGE":"回到原路线","RESTORE":"恢复原朝向","STOP":"锁停",
                    "BEND":"收小转角","OUTER":"沿斜线进入侧方通道",
                    "REFACE":"复核回线方向","FINISH_IN":"沿小角度回线"}
    # (departure, approach) headings in degrees, relative to the original line.
    ANGLES=((35.,35.),(45.,30.),(50.,35.),(55.,40.),(60.,38.),
            (40.,26.),(35.,26.),(45.,24.),(50.,28.),(55.,30.),
            (60.,40.),(60.,35.),(60.,45.),(45.,45.),(55.,55.),(60.,60.))
    CELL=.025
    ENTRY_TOL=.012
    MERGE_TOL=.032
    MAX_RETURN=63.5
    MAP_LEFT=3.
    MAP_BEHIND=1.4

    def __init__(self,cal,turn_radius=.45,front_offset=0.):
        self.cal=cal
        self.turn_radius=turn_radius
        self.front_offset=front_offset
        self.anchor=None
        self.phase="CRUISE"
        self.command=(0.,0.)
        self.reason=""
        self.side=0
        self.completed=0
        self.aligned=0
        self.last_pose=None
        self.progress_pose=None
        self.settle_pose=None
        self.occupied=np.zeros((round(7.55/self.CELL)+1,
                                round(2*self.MAP_LEFT/self.CELL)+1), dtype=bool)
        self.grid_error=self.CELL/math.sqrt(2)
        self.straight_margin=self.cal.half_width_m+self.grid_error+.012
        self.turn_margin=self.turn_radius+.04+self.grid_error
        self.plan=[]
        self.limit=math.inf
        self.in_angle=35.
        self.final_angle=None

    def stop(self,why):
        self.phase,self.reason="STOP",why
        self.command=(0.,0.)
        return self.command

    def transition(self,phase):
        if self.command[0]>0:
            # Publish zero before searching or pivoting. On the real chassis
            # this request takes time to take effect; verify it in odometry.
            self.settle_pose=self.last_pose
            self.brake_since=self.still_since=self.now
            self.still_samples=0
        self.phase=phase
        self.command=(0.,0.)
        self.aligned=0
        self.progress_pose=None
        return self.command

    def settling(self,pose,now):
        ref=self.settle_pose
        if ref is None:
            return False
        if now-self.brake_since>2.:
            self.stop("停车后里程计未稳定")
            return True
        if (math.hypot(pose.right-ref.right,pose.forward-ref.forward)>.012 or
                abs(wrapped(pose.heading_deg-ref.heading_deg))>1.):
            self.settle_pose,self.still_since,self.still_samples=pose,now,0
        else:
            self.still_samples+=1
        if now-self.still_since<.18 or self.still_samples<2:
            return True
        self.settle_pose=None
        return False

    def coordinates(self,pose):
        angle=math.radians(self.anchor.heading_deg)
        x,y=pose.right-self.anchor.right,pose.forward-self.anchor.forward
        return (x*math.cos(angle)-y*math.sin(angle),x*math.sin(angle)+y*math.cos(angle))

    def observe(self,depth,k,plane,pose,x,y):
        # Occupancy is the union of measured returns during this encounter.
        # Never fill occluded space with "free" cells from the simulator.
        d=depth.astype(np.float32)*.001
        rr,rf,ru=_rays(k,self.cal)
        r=self.cal.camera_right_m+rr*d
        f=self.cal.camera_forward_m+rf*d
        h=plane.height_above(r,f,self.cal.camera_height_m+ru*d)
        angle=math.radians(pose.heading_deg-self.anchor.heading_deg)
        c,s=math.cos(angle),math.sin(angle)
        if self.phase == "CRUISE":
            # A candidate must be supported by sight lines passing the first
            # obstacle. A wall cut off by the image edge is not an opening.
            cx=x+c*self.cal.camera_right_m+s*self.cal.camera_forward_m
            cy=y-s*self.cal.camera_right_m+c*self.cal.camera_forward_m
            far=y-s*r+c*f
            mask=(depth>0)&(depth<65535)&(f>0)&(far>self.front_y+.08)&(far>cy+.02)
            at_gate=cx+(x+c*r[mask]+s*f[mask]-cx)*(self.front_y-cy)/(far[mask]-cy)
            # Bin the sight lines in linear time without sorting all pixels.
            half=round(self.MAP_LEFT/self.CELL)
            visible=np.zeros(2*half+1,dtype=bool)
            visible[np.clip(np.rint(at_gate/self.CELL).astype(np.intp)+half,0,2*half)]=True
            self.open_cols=np.flatnonzero(visible)-half
        mask=(depth!=0)&(f>0)&(f<2.8)&(np.abs(r)<2.6)&(h>=MIN_HEIGHT_MM*.001-1e-7)
        r,f=r[mask],f[mask]
        dx=x+c*r+s*f
        dy=y-self.start_y-s*r+c*f
        col=np.rint(dx/self.CELL).astype(int)+round(self.MAP_LEFT/self.CELL)
        row=np.rint(dy/self.CELL).astype(int)+round(self.MAP_BEHIND/self.CELL)
        ok=(row>=0)&(row<len(self.occupied))&(col>=0)&(col<self.occupied.shape[1])
        self.occupied[row[ok],col[ok]]=True
        row,col=np.nonzero(self.occupied)
        self.ox=(col-round(self.MAP_LEFT/self.CELL))*self.CELL
        self.oy=(row-round(self.MAP_BEHIND/self.CELL))*self.CELL+self.start_y

    def turn_center(self, x, y, heading):
        angle = math.radians(heading - self.anchor.heading_deg)
        return x - self.front_offset*math.sin(angle), y - self.front_offset*math.cos(angle)

    def turn_free(self,x,y):
        return not np.any((self.ox-x)**2+(self.oy-y)**2 < self.turn_margin**2)

    def leg_clearance(self, x, y, heading, distance, lookahead=1.):
        """Lateral clearance over the body sweep plus the depth gate at the end."""
        angle = math.radians(heading)
        sn, cs = math.sin(angle), math.cos(angle)
        dx, dy = self.ox - x, self.oy - y
        along = sn*dx + cs*dy
        across = cs*dx - sn*dy
        in_leg = ((along >= -self.turn_radius - self.CELL) &
                  (along <= distance + self.front_offset + lookahead + self.CELL))
        return float(np.min(np.abs(across[in_leg]))) if in_leg.any() else float("inf")

    def lanes(self, px):
        # Rank cross-sections before testing individual turns. This keeps the
        # angle search small even on a dense camera frame.
        section = self.ox[(self.oy >= self.front_y-.20) & (self.oy <= self.front_y+.85)]
        if not section.size:
            return []
        choices=[]
        for side in (-1,1):
            if side in self.tried:
                continue
            for index in range(12,53):
                lane=side*index*self.CELL
                if side*(lane-px)<.15:
                    continue
                if np.count_nonzero(abs(self.open_cols-side*index)<=4)<6:
                    continue
                room=float(np.min(abs(section-lane)))
                if room<self.straight_margin:
                    continue
                # Leave extra room for hidden edges when possible. Between
                # two close flanks this chooses the centre of the opening.
                cost=abs(lane-px)-2.*min(room-self.straight_margin,.13)
                if self.side and side!=self.side:
                    cost+=.10  # Prefer a viable measured lane over another large pivot.
                choices.append((round(cost,5),-round(room,5),side,lane))
        return sorted(choices)

    def entry(self,px,py,lane,side):
        # Use the odometry pivot, not the swinging nose, for every waypoint.
        # A second, gentler heading avoids pointing the 1 m gate into a side wall.
        for first,second in self.ANGLES:
            bend=lane if first==second else px+.46*(lane-px)
            bx,by=px,py
            path=[]
            for angle,tx in ((first,bend),(second,lane)):
                length=abs(tx-bx)/math.sin(math.radians(angle))
                if self.leg_clearance(bx,by,side*angle,length)<self.straight_margin:
                    break
                bx,by=tx,by+length*math.cos(math.radians(angle))
                if not self.turn_free(bx,by):
                    break
                path.append((bx,by))
                if bx==lane:
                    break
            if path and path[-1][0]==lane and self.leg_clearance(
                    lane,by,0.,max(0.,self.pass_to-self.front_offset-by))>=self.straight_margin:
                return first,second,bend,path
        return None

    def choose(self,x,y):
        px,py=self.turn_center(x,y,self.last_pose.heading_deg)
        if not self.turn_free(px,py):
            return self.stop("已观测障碍侵入转身余量")
        lanes=self.lanes(px)
        too_late=False
        for _,_,side,lane in lanes:
            # Even the steepest permitted return requires forward travel.
            # Reject a definitely impossible finish before turning away.
            min_cross=max(0.,abs(lane)-self.ENTRY_TOL-self.MERGE_TOL)
            if self.pass_to+min_cross/math.tan(math.radians(self.MAX_RETURN))>=self.limit:
                too_late=True
                continue
            entry=self.entry(px,py,lane,side)
            if entry is None:
                continue
            self.side,self.lane=side,lane
            self.out_angle,self.bend_angle,self.bend,path=entry
            self.tried.add(side)
            self.plan=[(px,py)]+path+[(lane,max(self.pass_to-self.front_offset,path[-1][1]))]
            return self.transition("LOOK_OUT")
        if too_late:
            return self.stop("剩余纵深不足以绕回原线")
        self.blocked_by=("转身或斜向通道净空不足" if lanes else
                         "转向后未确认通路" if self.tried else "两侧可见空隙不足以容纳机身")
        self.plan=[]
        return self.stop("两侧均无可用通道")

    def return_angle(self,px,py):
        # Check the back corners before starting a turn. A new depth frame
        # still has to confirm the way forward after the turn.
        behind=self.oy<=py
        buffer=self.turn_radius+.04+self.cal.side_margin_m+self.CELL/2
        if np.any((self.ox[behind]-px)**2+(self.oy[behind]-py)**2<buffer**2):
            return None
        if not self.turn_free(px,py):
            return None
        # After a long passage, a shallow merge uses extra runway and can
        # leave too little visible floor at the far wall for a heading check.
        long_pass=py+self.front_offset>self.front_y+1.20
        angles=(60.,self.MAX_RETURN,55.,45.,35.) if long_pass else (35.,45.,55.,60.,self.MAX_RETURN)
        self.final_angle=None
        for angle in angles:
            length=abs(px)/math.sin(math.radians(angle))
            ty=py+length*math.cos(math.radians(angle))
            # Reserve the straightening point inside a finite mission.
            restore_y=ty+self.front_offset
            if restore_y>self.limit-.035 and angle<self.MAX_RETURN:
                continue
            if restore_y-self.MERGE_TOL/math.tan(math.radians(angle))>=self.limit:
                continue
            if not self.turn_free(0.,ty):
                continue
            if self.leg_clearance(px,py,-self.side*angle,length)>=self.straight_margin:
                self.plan=[(px,py),(0.,ty)]
                return angle
        # A desk beyond the centre line can intercept the last metre of a
        # diagonal sight line. Restore in two stages only when both sweeps
        # and the stationary pivot between them have measured clearance.
        for offset in (.225,.25,.275,.30,.35):
            if offset>abs(px)-.12:
                break
            mx=self.side*offset
            for first in (60.,self.MAX_RETURN,55.,50.):
                distance=abs(mx-px)/math.sin(math.radians(first))
                my=py+distance*math.cos(math.radians(first))
                if not self.turn_free(mx,my):
                    continue
                if self.leg_clearance(px,py,-self.side*first,distance)<self.straight_margin:
                    continue
                for second in (25.,27.,30.,32.,22.):
                    length=offset/math.sin(math.radians(second))
                    ty=my+length*math.cos(math.radians(second))
                    if ty+self.front_offset>self.limit-.035 or not self.turn_free(0.,ty):
                        continue
                    if self.leg_clearance(mx,my,-self.side*second,length)>=self.straight_margin:
                        self.plan=[(px,py),(mx,my),(0.,ty)]
                        self.final_angle,self.inner_bend=second,mx
                        return first
        return None

    def progress(self,pose,now):
        if self.command==(0.,0.):
            self.progress_pose=None
        if self.progress_pose is None:
            self.progress_pose,self.progress_time=pose,now
        prev=self.progress_pose
        speed,yaw=self.command
        if speed:
            heading=math.radians(prev.heading_deg)
            forward=(pose.right-prev.right)*math.sin(heading)+(pose.forward-prev.forward)*math.cos(heading)
            advanced=forward>.015
        else:
            turned=wrapped(pose.heading_deg-prev.heading_deg)
            advanced=bool(yaw) and turned*math.copysign(1.,yaw)>1.5
        if advanced:
            self.progress_pose,self.progress_time=pose,now
        return now-self.progress_time<=2.5

    def finish_out(self,px,py):
        return self.transition("FACE_ROUTE" if self.bend==self.lane else "BEND")

    def blocked_return(self,py):
        self.pass_to=py+self.front_offset+.42
        self.plan=[]
        return self.transition("FACE_ROUTE")

    def confirm_brake(self,result,now):
        if result.state=="CLEAR":
            self.stop("停车时障碍状态改变，需复核")
            return False
        return True

    def update(self,depth,k,result,pose,now):
        if self.phase=="STOP": return self.command
        if result.state not in ("CLEAR","DANGER") or result.coverage_problem or result.ground_plane is None:
            return self.stop("前方深度或地面覆盖不足")
        if not all(math.isfinite(v) for v in (pose.right,pose.forward,pose.heading_deg,now)):
            return self.stop("里程计无效")
        if self.last_pose is not None:
            old=self.last_pose
            if (math.hypot(old.right-pose.right,old.forward-pose.forward)>.28 or
                    abs(wrapped(old.heading_deg-pose.heading_deg))>16):
                return self.stop("里程计位姿跳变")
        self.last_pose,self.now=pose,now
        if self.settling(pose,now):
            return self.command
        if not self.progress(pose,now): return self.stop("指令发出后位姿无进展")
        if self.anchor is None: self.anchor=pose
        x,y=self.coordinates(pose)
        clear=result.state=="CLEAR"
        if self.phase=="BRAKE":
            if not self.confirm_brake(result,now):
                return self.command
            self.phase="CRUISE"
        if self.phase=="CRUISE":
            if clear:
                # Correct small heading errors without losing the original route.
                desired=self.anchor.heading_deg-np.clip(x*25,-8,8)
                error=wrapped(desired-pose.heading_deg)
                if abs(error)>12: return self.stop("直行航向偏差过大")
                self.command=(FORWARD_MPS,float(np.clip(error*1.5,-8,8)))
                return self.command
            if self.command[0]>0:
                return self.transition("BRAKE")
            self.occupied.fill(False)
            self.start_y,self.started=y,now
            self.front_y=y+result.forward_m
            self.pass_to=self.front_y+max(.75,self.turn_radius+.25)
            self.tried=set()
            self.replans=0
            self.observe(depth,k,result.ground_plane,pose,x,y)
            return self.choose(x,y)

        if now-self.started>150 or y-self.start_y>5.: return self.stop("局部绕行范围已用尽")
        self.observe(depth,k,result.ground_plane,pose,x,y)
        # A turning chassis sweeps a wider area than a straight front gate.
        pivot_x,pivot_y=self.turn_center(x,y,pose.heading_deg)
        if self.phase in ("LOOK_OUT","BEND","FACE_ROUTE","LOOK_IN","REFACE","RESTORE"):
            if not self.turn_free(pivot_x,pivot_y):
                return self.stop("已观测障碍侵入转身余量")
            offset={"LOOK_OUT":self.out_angle,"BEND":self.bend_angle,"LOOK_IN":-self.in_angle,
                    "REFACE":-(self.final_angle or 0.)}.get(self.phase,0.)
            error=wrapped(self.anchor.heading_deg+self.side*offset-pose.heading_deg)
            if abs(error)>1.2:
                self.aligned=0
                self.command=(0.,math.copysign(min(24.,max(3.,abs(error)*2)),error))
                return self.command
            if self.phase=="LOOK_OUT" and self.aligned==0 and clear:
                # The new field of view can reveal a side wall which was not
                # visible head-on. Check the entire approach again at rest.
                entry=self.entry(pivot_x,pivot_y,self.lane,self.side)
                if entry is None or entry[:2]!=(self.out_angle,self.bend_angle):
                    if self.replans<3:
                        self.replans+=1
                        self.tried.discard(self.side)
                    return self.choose(x,y)
            if not clear:
                if self.phase=="LOOK_OUT": return self.choose(x,y)
                if self.phase=="LOOK_IN":
                    return self.blocked_return(pivot_y)
                return self.stop("绕行出口受阻")
            self.aligned+=1
            if self.aligned<3:
                self.command=(0.,0.)
                return self.command
            if self.phase=="RESTORE":
                self.completed+=1
                self.side=0
                self.plan=[]
            return self.transition({"LOOK_OUT":"OUT","BEND":"OUTER","FACE_ROUTE":"PASS","LOOK_IN":"MERGE",
                                    "REFACE":"FINISH_IN","RESTORE":"CRUISE"}[self.phase])

        if self.phase=="OUT" and self.side*(self.bend-pivot_x)<=self.ENTRY_TOL:
            return self.finish_out(pivot_x,pivot_y)
        if self.phase=="OUTER" and self.side*(self.lane-pivot_x)<=self.ENTRY_TOL:
            return self.transition("FACE_ROUTE")
        if self.phase=="PASS" and pivot_y+self.front_offset>=self.pass_to:
            angle=self.return_angle(pivot_x,pivot_y)
            if angle is not None:
                self.in_angle=angle
                return self.transition("LOOK_IN")
            min_cross=max(0.,abs(pivot_x)-self.MERGE_TOL)
            if pivot_y+self.front_offset+min_cross/math.tan(math.radians(self.MAX_RETURN))>=self.limit:
                return self.stop("剩余纵深不足以绕回原线")
        if self.phase=="MERGE" and self.final_angle is not None:
            if self.side*(pivot_x-self.inner_bend)<=self.ENTRY_TOL:
                return self.transition("REFACE")
        elif self.phase in ("MERGE","FINISH_IN"):
            tolerance=self.MERGE_TOL if self.limit-(pivot_y+self.front_offset)<.06 else .018
            if self.side*pivot_x<=tolerance:
                return self.transition("RESTORE")
        if not clear: return self.stop("绕行途中出现新障碍")
        heading=pose.heading_deg-self.anchor.heading_deg
        if (self.leg_clearance(pivot_x,pivot_y,heading,0.,lookahead=self.CELL)
                < self.cal.half_width_m+self.grid_error):
            return self.stop("已观测障碍侵入机身通道")
        offset={"OUT":self.out_angle,"OUTER":self.bend_angle,"PASS":0.,
                "MERGE":-self.in_angle,"FINISH_IN":-(self.final_angle or 0.)}[self.phase]
        error=wrapped(self.anchor.heading_deg+self.side*offset-pose.heading_deg)
        if abs(error)>10: return self.stop("绕行航向偏差过大")
        self.command=(FORWARD_MPS,float(np.clip(error*1.5,-6.,6.)))
        return self.command
