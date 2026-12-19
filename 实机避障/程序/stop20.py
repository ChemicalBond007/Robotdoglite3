"""Straight approach to one stationary, broad test target. No ROS publisher here."""
import math

import numpy as np

from corridor_geometry import MIN_HEIGHT_MM, _rays
from lab_mission import LabMission
from lite3_ros import PERIOD

TARGET_M = .20
SPEED = .05


def front_face(raw, k, cal, result):
    """Require the nearest return to belong to a visible face across the centreline."""
    if result.ground_plane is None or result.coverage_problem or result.state not in ("CLEAR","DANGER"):
        return None
    # Also look beyond the normal 1 m detection gate, to track the same target
    # continuously through that boundary without changing the detour planner.
    rr, rf, ru = _rays(k,cal)
    d = raw.astype(np.float32)*.001
    r, f = cal.camera_right_m + rr*d, cal.camera_forward_m + rf*d
    h = result.ground_plane.height_above(r,f,cal.camera_height_m + ru*d)
    mask = ((raw>0) & (raw<65535) & (f>0) & (f<=1.35) &
            (np.abs(r)<=cal.half_width_m) & (h>=MIN_HEIGHT_MM*.001-1e-7))
    if not mask.any():
        return None
    gap = float(f[mask].min())
    if result.state=="DANGER":
        if result.forward_m is None or not math.isfinite(result.forward_m) or abs(gap-result.forward_m)>.001:
            return None
        gap = min(gap,result.forward_m)
    elif gap<=1.:
        return None
    face = mask & (f<=gap+.025) & (np.abs(r)<.075)
    # Require returns on both sides and in the middle. Do not ignore an
    # unsupported closer hit to select a larger object in the background.
    horizontal, vertical = r[face], h[face]
    for lo in (-.06,-.02,.02):
        heights = vertical[(horizontal>=lo)&(horizontal<lo+.04)]
        if heights.size<12 or np.ptp(heights)<.05:
            return None
    return gap


class Stop20Mission(LabMission):
    """One-speed approach with measured post-zero travel. No steering or automatic restart."""
    def __init__(self, cal, turn_radius, front_offset, coast_cm=None):
        super().__init__(cal,turn_radius,front_offset,"step")
        self.task, self.title = "stop20", "静态单障前缘 20 cm 定点停车"
        self.goal, self.timeout = None, 30.
        if coast_cm is not None and not 0 < coast_cm <= 20:
            raise ValueError("请核对同速实测制动余程，须大于 0 且不超过 20 cm")
        self.coast = None if coast_cm is None else coast_cm/100.
        self.reference = self.gap = self.exposure = None
        self.samples = 0
        self.braked = False
        self.note = "等待已标定的正前方静态目标"

    def observe_target(self, raw,k,result,pose,now,age,armed,monitor):
        if self.phase=="STOP":
            return
        x,y,a = self.relative(pose)
        gap = front_face(raw,k,self.cal,result)
        self.gap = gap
        if self.trail:
            dt = now-self.trail[-1][0]
            if (not 0 <= dt < .35 or math.hypot(x-self.x,y-self.y) > .025+.15*dt
                    or abs(a-self.heading)>3.+15.*dt):
                return self.stop("观测中断或里程计突变")
        self.record_view(raw,k,result,pose,now)
        if gap is None:
            self.note = "未持续看清正前方同一障碍面"
            self.samples = 0
            if not monitor:
                return self.stop(self.note)
            return
        self.note = "前缘 %.1f cm，距停稳目标 %+.1f cm"%(gap*100,(gap-TARGET_M)*100)
        if monitor:
            self.samples += 1
            return
        if self.coast is None:
            return self.stop("缺少 5 cm/s 下实测的制动余程")
        if not all(math.isfinite(n) for n in (x,y,a,now,age,gap)) or not -.05<=age<.35:
            return self.stop("位姿、距离或时间异常")
        if abs(x)>.04 or abs(a)>3 or y<-.02 or y>1.10:
            return self.stop("超出直行实验范围")
        if self.reference is None:
            if not .45<=gap<=1.25:
                return self.stop("起点应持续看到前方 45 至 125 cm 的单个静态宽箱面")
            self.reference = gap
        if abs(gap+y-self.reference)>.035:
            return self.stop("障碍位置变化或深度和里程计不一致")
        if self.t0 is None:
            if math.hypot(x,y)>.015 or abs(a)>1.5 or abs(gap-self.reference)>.02:
                return self.stop("起点未静止")
            self.samples += 1
            if not armed or self.samples<5:
                return
            self.t0=now
        if not self.progress(pose,now):
            return self.stop("里程计无前进进展")
        self.exposure = now-max(0.,age)
        self.command=(SPEED,0.)
        self.brake_if_due(now)

    def brake_if_due(self, now):
        if self.phase=="STOP" or self.t0 is None:
            return
        if self.exposure is None or self.gap is None or self.coast is None or not 0<=now-self.exposure<.35:
            return self.stop("前向测量失效")
        # Both the measured face and independent odometry can veto further travel.
        gap = min(self.gap,self.reference-self.y)
        remaining = gap - SPEED*(now-self.exposure+PERIOD) - self.coast
        if remaining <= TARGET_M+1.e-7:
            self.braked=True
            return self.stop("已请求停车，前缘观测 %.1f cm，预计停稳 %.1f cm，停稳后请实测" %
                             (100*self.gap,100*(remaining+SPEED*PERIOD)))
