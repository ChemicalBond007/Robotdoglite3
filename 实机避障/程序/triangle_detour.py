"""Grounded boxes only. Two measured sloping legs and three stationary turns.

All points below refer to the odometry pivot, in the original route frame.
Positive x and heading are right. A proposal never clears a sensor veto.
"""
import csv
import math
from collections import deque

from lab_mission import LabMission
from local_detour import wrapped


class TriangleMission(LabMission):
    descriptions = dict(LabMission.descriptions, OUT="沿第一条斜边直行",
                        LOOK_IN="在顶点转向原线", MERGE="沿第二条斜边回线")

    def __init__(self, cal, turn_radius, front_offset):
        super().__init__(cal, turn_radius, front_offset, "cruise")
        self.turns = deque(maxlen=1200)
        self.turn_start = None

    def _return(self, x, y, angle, side):
        """Test the observed footprint on the inward leg AND after straightening."""
        if side*x<=self.MERGE_TOL or not 10.<=angle<=self.MAX_RETURN:
            return None
        length=abs(x)/math.sin(math.radians(angle))
        end_y=y+length*math.cos(math.radians(angle))
        if end_y+self.front_offset<self.pass_to or end_y-self.start_y>4.8:
            return None
        if not self.turn_free(x,y) or not self.turn_free(0.,end_y):
            return None
        if self.leg_clearance(x,y,-side*angle,length)<self.straight_margin:
            return None
        if self.leg_clearance(0.,end_y,0.,0.)<self.straight_margin:
            return None
        return (0.,end_y)

    def _triangle(self, x, y, apex_x, angle, side):
        if not 12.<=angle<=58. or side*(apex_x-x)<.15 or abs(apex_x)>1.30:
            return None
        length=abs(apex_x-x)/math.sin(math.radians(angle))
        apex_y=y+length*math.cos(math.radians(angle))
        if apex_y<self.front_y+.15 or not self.turn_free(x,y):
            return None
        if self.leg_clearance(x,y,side*angle,length)<self.straight_margin:
            return None
        end=self._return(apex_x,apex_y,angle,side)
        if end is not None:
            return [(x,y),(apex_x,apex_y),end]
        return None

    def choose(self,x,y):
        px,py=self.turn_center(x,y,self.last_pose.heading_deg)
        if not self.turn_free(px,py):
            return self.stop("已观测障碍侵入转身余量")
        run=self.front_y-py
        if run<=0.:
            return self.stop("障碍位置无法确认")
        # Rank measured openings from BOTH sides. Project the ray through the
        # opening to a provisional apex beyond the observed front face.
        # The back of the box may be hidden. Recheck after the apex turn.
        for _,_,side,gate_x in self.lanes(px):
            slope=(gate_x-px)/run
            angle=math.degrees(math.atan(abs(slope)))
            apex_x=gate_x+slope*max(.33,.75*self.turn_radius)
            path=self._triangle(px,py,apex_x,angle,side)
            if path is None:
                continue
            self.plan=path
            self.side=side
            self.out_angle=self.bend_angle=angle
            self.bend=self.lane=apex_x
            self.tried.add(side)
            return self.transition("LOOK_OUT")
        self.plan=[]
        self.blocked_by="两侧都未找到能安全转身和回线的三角形通道"
        return self.stop(self.blocked_by)

    def entry(self,px,py,lane,side):
        # Called by the shared controller while stationary, AFTER turning.
        if self._triangle(px,py,lane,self.out_angle,side) is not None:
            return self.out_angle,self.bend_angle
        return None

    def finish_out(self,px,py):
        # Mirror the heading measured at departure, never a timed motor pulse.
        end=self._return(px,py,self.measured_out,self.side)
        if end is None:
            return self.stop("顶点或斜回通道净空不足")
        self.in_angle=self.measured_out
        self.plan=[(px,py),end]
        return self.transition("LOOK_IN")

    def blocked_return(self,py):
        return self.stop("顶点转向后实测回线路径受阻")

    def transition(self,phase):
        pose=self.last_pose
        px,py=self.turn_center(*self.coordinates(pose),pose.heading_deg)
        yaw=wrapped(pose.heading_deg-self.anchor.heading_deg)
        if phase in ("LOOK_OUT","LOOK_IN","RESTORE"):
            if phase=="RESTORE" and abs(px)>.04:
                return self.stop("回线位置超差")
            self.turn_start=pose.heading_deg
        if phase in ("OUT","MERGE","CRUISE"):
            if self.turn_start is None:
                return self.stop("转向起始航向缺失")
            delta=wrapped(pose.heading_deg-self.turn_start)
            # Recheck the actual heading after three clear frames at rest.
            if phase=="OUT":
                self.measured_out=self.side*yaw
                path=self._triangle(px,py,self.lane,self.measured_out,self.side)
                if path is None:
                    return self.stop("实测出发角不满足斜边净空")
                self.plan=path
                self.out_angle=self.measured_out
            elif phase=="MERGE":
                actual=-self.side*yaw
                end=self._return(px,py,actual,self.side)
                if end is None:
                    return self.stop("转向后斜回通道受阻")
                self.in_angle=actual
                self.plan=[(px,py),end]
            elif abs(px)>.04 or abs(yaw)>1.2:
                self.completed-=1
                return self.stop("回正位置或角度超差")
            label={"OUT":"出发","MERGE":"顶点","CRUISE":"回正"}[phase]
            n=self.completed+int(phase!="CRUISE")
            self.turns.append((n,label,self.now,self.turn_start,pose.heading_deg,delta,yaw,px,py+self.front_offset))
            print("第 %d 次 · %s 实际%s转 %.1f°，相对原线 %+.1f°，横向 %+.1f cm"%
                  (n,label,"右" if delta>=0 else "左",abs(delta),yaw,px*100),flush=True)
            self.turn_start=None
        return super().transition(phase)

    def save_turns(self,directory):
        with (directory/"turns.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(("encounter","turn","monotonic_s","start_right_deg","end_right_deg",
                             "actual_right_deg","relative_right_deg","x_right_m","y_forward_m"))
            writer.writerows(self.turns)
