"""Forward-referenced lab tasks shared by ROS and the simulator."""
from collections import deque
import math
import numpy as np

from corridor_geometry import MIN_HEIGHT_MM, _rays
from local_detour import LocalDetour, wrapped
from lite3_ros import FORWARD_MPS


TASKS = {"step": ("直行 0.5 m", .50, 15.), "go": ("绕障 3.2 m", 3.20, 90.)}


class MappedDetour(LocalDetour):
    """Depth/odometry display shared by the unbounded simulator and lab missions."""

    def __init__(self,cal,turn_radius,front_offset):
        super().__init__(cal,turn_radius,front_offset)
        self.goal=None
        self.arrived=False
        self.x=self.y=self.heading=0.
        self.trail = []
        self.last_integration = -math.inf
        # 2.5 cm cells. Map is displayed and logged, never used as ground truth.
        self.observed = np.zeros((201, 241), np.uint8)
        self.map_offset = 0.

    def relative(self, pose):
        x,y = self.coordinates(pose)
        px,py = self.turn_center(x,y,pose.heading_deg)
        return px,py+self.front_offset,wrapped(pose.heading_deg-self.anchor.heading_deg)

    def record_view(self, depth,k,result,pose,now):
        if self.anchor is None:
            return
        self.x,self.y,self.heading=self.relative(pose)
        self.trail.append((now,self.x,self.y))
        if getattr(self,"task",None)=="cruise" and self.y-self.map_offset>=2.:
            # Display only. Slide the map in 1 m increments with the robot.
            rows = min(len(self.observed), 40*int(self.y-self.map_offset-1.))
            self.observed[rows:] = self.observed[:-rows].copy()
            self.observed[:rows] = 0
            self.map_offset += rows/40.
        if result.ground_plane is not None and now-self.last_integration>=.19:
            self.integrate(depth,k,result)
            self.last_integration=now

    def integrate(self, depth, k, result, into=None):
        if result.coverage_problem or result.ground_plane is None:
            return
        # Only observed returns, without filling areas behind a surface or assuming
        # unobserved cells are free. Point heights are measured above the fitted floor.
        step = max(1, k.width//300)
        sub = np.s_[::step, ::step]
        d = depth[sub].astype(np.float32)*.001
        rr,rf,ru = _rays(k,self.cal)
        r = self.cal.camera_right_m + rr[sub]*d
        f = self.cal.camera_forward_m + rf[sub]*d
        h = result.ground_plane.height_above(r,f,self.cal.camera_height_m+ru[sub]*d)
        angle = math.radians(self.heading)
        c,s = math.cos(angle),math.sin(angle)
        x = self.x + c*r + s*(f+self.front_offset)
        y = self.y - s*r + c*(f+self.front_offset)
        col = np.rint(120 + 40*x).astype(np.intp)
        row = np.rint(176 - 40*(y-self.map_offset)).astype(np.intp)
        seen = (d>0)&(d<=5.)&(f>0)&(col>=0)&(col<241)&(row>=0)&(row<201)
        floor = seen & result.ground_mask[sub]
        high = seen & (h >= MIN_HEIGHT_MM*.001-1e-7)
        grid=self.observed if into is None else into
        grid[row[floor],col[floor]] = np.maximum(1,grid[row[floor],col[floor]])
        grid[row[high],col[high]] = 2

    def map_rgb(self, preview=None):
        colours=np.array([[19,36,45],[56,86,93],[248,139,79]],np.uint8)
        grid=self.observed
        if preview is not None and not self.trail and preview[2].ground_plane is not None:
            grid=np.zeros_like(self.observed)
            self.integrate(*preview,into=grid)
        rgb=colours[grid]
        rgb[16::40,::2]=[92,120,130]
        rgb[::2,::40]=[92,120,130]
        if self.goal is not None:
            goal=176-round(self.goal*40)
            rgb[goal:177:4,120]=[162,189,201]
            rgb[goal-1:goal+2,113:128]=[253,213,106]
        # The planner uses a nose-referenced origin, the map starts at the
        # odometry pivot. Blue dashes are tentative, never odometry samples.
        if self.phase!="STOP":
            for (x0,y0),(x1,y1) in zip(self.plan,self.plan[1:]):
                n=max(1,round(math.hypot(x1-x0,y1-y0)*40))
                for i in range(n+1):
                    if i%6>=4:
                        continue
                    u=120+round((x0+(x1-x0)*i/n)*40)
                    v=176-round((y0+(y1-y0)*i/n+self.front_offset-self.map_offset)*40)
                    if 1<=u<rgb.shape[1]-1 and 1<=v<rgb.shape[0]-1:
                        rgb[v-1:v+1,u-1:u+1]=[100,183,255]
        for _,x,y in self.trail:
            y -= self.map_offset
            if not (-2.9<x<2.9 and -.5<y<4.3):
                continue
            u,v=round(120+40*x),round(176-40*y)
            rgb[v-1:v+2,u-1:u+2]=[64,232,194]
        if not (-2.7<self.x<2.7 and -.3<self.y-self.map_offset<4.1):
            return rgb
        u,v=round(120+40*self.x),round(176-40*(self.y-self.map_offset))
        rgb[v-2:v+3,u-2:u+3]=[250,255,255]
        theta=math.radians(self.heading)
        for i in range(10):
            rgb[v-round(i*math.cos(theta)),u+round(i*math.sin(theta))]=[250,255,255]
        return rgb


class LabMission(MappedDetour):
    """The origin is the initial rotation centre. Never integrate requested velocities."""

    def __init__(self, cal, turn_radius, front_offset, task):
        if task not in TASKS and task!="cruise":
            raise ValueError("未知实验任务")
        if not (math.isfinite(turn_radius) and 0 <= front_offset <= turn_radius and
                turn_radius >= cal.half_width_m):
            raise ValueError("转心或转身半径不正确")
        super().__init__(cal, turn_radius, front_offset)
        self.task = task
        if task=="cruise":
            self.title = "连续巡航绕障，直至人工停止或保护停车"
            self.timeout = math.inf
            self.trail = deque(maxlen=2400)
        else:
            self.title, self.goal, self.timeout = TASKS[task]
            self.limit = self.goal
        self.start_hit = None
        self.hit_frames = 0
        self.t0 = None
        self.path = 0.
        self.path_anchor = (0.,0.)

    def update(self, depth, k, result, pose, now):
        if self.phase == "STOP":
            return self.command
        if result.state not in ("CLEAR", "DANGER") or result.ground_plane is None or result.coverage_problem:
            return self.stop("地面或深度未确认")
        if not all(math.isfinite(n) for n in (now, pose.right, pose.forward, pose.heading_deg)):
            return self.stop("里程计无效")
        if self.t0 is None:
            self.t0 = now
            if self.anchor is None:
                self.anchor = pose
            dx,dy,da = self.relative(pose)
            if math.hypot(dx,dy)>.04 or abs(da)>3:
                return self.stop("起步时里程计位姿变化")
            if result.state == "DANGER" and self.task in ("go","cruise"):
                self.start_hit = result.forward_m
        x,y,angle = self.relative(pose)
        if self.trail:
            elapsed = now-self.trail[-1][0]
            delta = math.hypot(x-self.x,y-self.y)
            if (elapsed < 0 or elapsed > .40 or delta > .045+.45*elapsed or
                    abs(wrapped(angle-self.heading)) > 4.+55.*elapsed):
                return self.stop("任务观测中断或位姿跳变")
            if self.progress_pose is not None:
                px,py,pa = self.relative(self.progress_pose)
                speed,yaw = self.command
                if yaw and wrapped(angle-pa)*math.copysign(1.,yaw)<-3.:
                    return self.stop("里程计转向与请求相反")
                if speed and (x-px)*math.sin(math.radians(pa))+(y-py)*math.cos(math.radians(pa))<-.03:
                    return self.stop("里程计位移与请求相反")
            # Accumulate short chords instead of every jittering odometry sample.
            chord = math.hypot(x-self.path_anchor[0],y-self.path_anchor[1])
            if chord>=.025:
                self.path += chord
                self.path_anchor = x,y
        self.record_view(depth,k,result,pose,now)
        if self.goal is not None and (now-self.t0 >= self.timeout or self.path > self.goal+1.8):
            return self.stop("超过任务时长或行程限制")
        if y < -.08 or abs(x) > (.08 if self.task=="step" else 1.45) or abs(angle)>65:
            return self.stop("超出实验边界或方向异常")
        if self.task == "step" and (abs(angle)>5 or result.state!="CLEAR"):
            return self.stop("短程直行遇障或航向偏离")
        if self.start_hit is not None:
            # A near start must remain stationary with a consistent obstacle.
            # This phase cannot issue motion, even if the obstacle disappears.
            if (math.hypot(x,y)>.04 or abs(angle)>3 or result.state!="DANGER"
                    or abs(result.forward_m-self.start_hit)>.05):
                return self.stop("起步障碍或机身位置发生变化")
            self.hit_frames += 1
            if self.hit_frames<5 or now-self.t0<.35:
                return self.command
            self.start_hit = None
        if self.goal is not None and y >= self.goal-1e-6:
            if self.phase!="CRUISE" or abs(x)>.08 or abs(angle)>5 or y>self.goal+.08:
                return self.stop("到达纵向边界但未回正，停止")
            if result.state!="CLEAR":
                return self.stop("终点通道受阻，停止")
            self.arrived = True
            return self.stop("到点停车 {:.2f} m".format(y))
        if self.task == "step":
            if not self.progress(pose,now):
                return self.stop("直行无里程进展")
            self.command=(FORWARD_MPS,0.)
            return self.command
        if self.task=="go" and self.phase=="CRUISE" and result.state=="DANGER" and (self.completed or self.goal-y<1.):
            return self.stop("再次受阻或终点前绕行空间不足")
        super().update(depth,k,result,pose,now)
        if self.command[0]>0 and result.state!="CLEAR":
            return self.stop("正前方受阻，禁止前进")
        return self.command
