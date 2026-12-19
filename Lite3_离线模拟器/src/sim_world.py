"""Virtual RGB-D room. All distances in metres; all motion stays in memory."""
from dataclasses import dataclass, replace
import csv
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

# The portable distribution bundles the nodes beside this file.
HERE = Path(__file__).resolve().parent
if not (HERE / "corridor_geometry.py").is_file():
    sys.path.append(str(HERE.parents[1] / "实机避障" / "程序"))
from lab_camera import render, RobotPose
from sensor_trials import corrupt
from gauge_board import plate_geometry
from scene_objects import (from_layout,STOOLS,DIALS,CABINETS,CONES,TABLE,BARS,BINS,NAMES,POST,STOOL,VISIBLE,
                           X,Y,Z,WIDTH,HEIGHT,LIGHTS,POWER,KELVIN,default_lights,visible_in)
from corridor_geometry import Calibration, Intrinsics, camera_rotation
from depth_filter_5m import DepthFilter, pack_image
from depth_evidence import LOW_EDGE, TILT
from horizon_distance import inspect_pair
from lite3_ros import FORWARD_MPS
from walk_until_1m import WalkGuard, DetourGuard
from local_detour import wrapped
from lab_mission import LabMission, MappedDetour

DT = 0.1
TURN_TO_FRONT = .27
REST = (0., 0., 0., 0., 0.)


def advance_gait(previous, forward, right, yaw_deg):
    """Integrate the same footfall cadence as robot_foot in the renderer."""
    yaw = math.radians(yaw_deg)
    speed = math.hypot(forward, right) + .22*abs(yaw)
    if speed < .0001:
        return (previous[0], 0., 0., 0., 0.)
    frequency = min(2.2, 1.1 + 2.25*speed)
    return (previous[0] + math.tau*frequency*DT, min(1.,speed/.07), forward, right, yaw)
K = Intrinsics(384, 288, 240., 240., 191.5, 143.5)
CAL = Calibration(camera_height_m=.40, camera_forward_m=-.10, camera_right_m=0.,
                  pitch_down_deg=0., yaw_right_deg=0., roll_right_down_deg=0.,
                  swept_width_m=.40, side_margin_m=.05)
V, U = np.indices((K.height, K.width), dtype=np.float32)
DX, DY = (U-K.cx)/K.fx, (V-K.cy)/K.fy


@dataclass
class Scene:
    distance: float = 1.45
    lateral: float = 0.
    height: float = .32
    width: float = .12
    dropout: bool = False
    spikes: bool = False
    stereo_noise: bool = False
    stool: bool = False
    gait: bool = False
    gauges: bool = False
    gauge_year: int = 2026
    gauge_sample: int = 0
    gauge_rotations: tuple = (0,)*6
    gauge_distances: tuple = (1.30,)*6
    contest: bool = False
    contest_dials: tuple = (2,0,3,5)
    contest_letters: tuple = (0,1,2,3)
    cones: tuple = (.85,-2.24,-.52,-2.54)
    objects: object = None
    single_obstacle: bool = False
    tall_stool_xy: tuple = (-.34, 2.86)
    fault: str = "无附加干扰"


PRESETS = {
    "正前方立柱": Scene(),
    "通道外近物": Scene(.85, -.52, .35, .14),
    "8 cm 矮块": Scene(.85, 0., .08, .18),
    "12 cm 障碍": Scene(.85, 0., .12, .18),
    "中央细杆": Scene(1.25, .02, .32, .035),
    "空地": Scene(height=0.),
    "深度缺失": Scene(dropout=True),
    "实验室圆凳": Scene(distance=1.45,height=.47,width=.36,stool=True),
    "表盘巡检台": Scene(height=0., gauges=True),
    "大型组赛场": Scene(height=0.,contest=True),
    "单障绕行": Scene(distance=1.20, stool=True, height=.47, width=.36, single_obstacle=True),
    "三凳窄通道": Scene(distance=1.45, stool=True, height=.47, width=.36, tall_stool_xy=(-.64, 1.76)),
}


def near_stool_layout(contest):
    """Recreate the near stool in front of the field or lab start position."""
    sc=Scene(height=0.,gauges=contest,single_obstacle=True)
    sc.objects=from_layout(sc)
    sc.contest=contest
    sc.objects[LIGHTS]=default_lights(contest)
    x,y=(1.02,-2.39) if contest else (-.04,1.13)
    sc.objects[STOOLS[-1]]=(1,x,y,0.,.54,.34)
    return sc


def stereo_observation(ideal_mm, frame, k=K):
    """Illustrative rectified stereo disparity model; parameters are simulation settings."""
    rng = np.random.default_rng(20261210 + frame)
    focal_baseline_mm = k.fx * 50.0  # virtual 50 mm stereo baseline
    good = (ideal_mm > 0) & (ideal_mm < 65535)
    disparity = np.divide(focal_baseline_mm, ideal_mm, out=np.zeros_like(ideal_mm, np.float32), where=good)
    jitter = rng.normal(0., .035, ideal_mm.shape).astype(np.float32)
    observed = np.maximum(np.rint((disparity+jitter)*32.)/32., 1./32.)
    raw = np.clip(np.rint(focal_baseline_mm/observed),1,65535).astype(np.uint16)
    raw[~good] = 0
    # A nearer surface can hide background pixels from the second imager.
    for shift in (1,2,3):
        occluded = good[:,:-shift] & (disparity[:,:-shift] - disparity[:,shift:] > shift + .5)
        raw[:,shift:][occluded] = 0
    return raw


def sensor_pose(scene, travelled, robot):
    """Camera origin and optical axes in room coordinates for this exposure."""
    mount = CAL
    if scene.gait:
        # Phase is tied to progress, so pausing freezes the exposure pose.
        phase = travelled * 2*np.pi/.16
        mount = replace(CAL, camera_height_m=CAL.camera_height_m+.012*np.sin(2*phase),
                        pitch_down_deg=3.*np.sin(phase), roll_right_down_deg=1.5*np.sin(2*phase))
    if scene.fault == "安装偏航 +3°":
        mount = replace(mount, yaw_right_deg=mount.yaw_right_deg+3.)
    elif scene.fault == "相机后移 2 cm":
        mount = replace(mount, camera_forward_m=mount.camera_forward_m-.02)
    origin = robot.to_world((mount.camera_right_m, mount.camera_forward_m, mount.camera_height_m))
    return np.vstack((origin, camera_rotation(mount).T @ robot.basis()))


def virtual_camera(scene, travelled, frame, start_pose=RobotPose(),current_pose=None,motion=REST):
    """Generate the virtual exposure; the detector gets only depth and its nominal mount."""
    robot = current_pose or start_pose.advance(travelled)
    pose = sensor_pose(scene, travelled, robot)
    # In vision scenes expose a finer RGB grid at the same FOV; the even-indexed
    # rays coincide exactly with the depth grid for metric probes.
    s = 2 if scene.contest or visible_in(scene,(*DIALS,*CABINETS)) else 1
    rgb, raw = render(scene, robot,(K.width*s,K.height*s),
                      (K.fx*s,K.fy*s,K.cx*s,K.cy*s),pose,motion=motion)
    raw = np.ascontiguousarray(raw[::s,::s])
    if scene.stereo_noise:
        raw = stereo_observation(raw, frame)
    if scene.spikes:
        salt = ((U*7 + V*13 + frame*19) % 107 == 0) & (raw >= 3150)
        raw[salt] = np.minimum(raw[salt].astype(np.int32)+380,65535)
    corrupt(raw, scene.fault, frame)
    if scene.dropout:
        raw[:, K.width//4:3*K.width//4] = 0
    return raw, rgb


def camera_messages(raw, frame, k=K):
    """Fields consumed by the real inspect_pair entry point; depth is little-endian mm."""
    ns = (frame + 1) * 100_000_000
    sec,nanosec = divmod(ns,1_000_000_000)
    header = SimpleNamespace(frame_id="virtual_depth_optical_frame",
                             stamp=SimpleNamespace(sec=sec,nanosec=nanosec))
    image = pack_image(SimpleNamespace,header,raw.astype("<u2",copy=False),"16UC1")
    info = SimpleNamespace(header=header,width=k.width,height=k.height,
                           k=[k.fx,0,k.cx,0,k.fy,k.cy,0,0,1],
                           p=[k.fx,0,k.cx,0,0,k.fy,k.cy,0,0,0,1,0])
    return image,info


class Experiment:
    def __init__(self, scene, start_pose=RobotPose(), avoid=False, task=None):
        self.scene = scene
        self.start_pose = start_pose
        self.task = task
        self.avoid = avoid or task is not None
        self.reset()

    @property
    def robot_pose(self):
        return self._pose

    def reset(self):
        self._pose=self.start_pose
        self.motion=REST
        self.manual_command=None
        self.travelled = 0.
        self.frame = 0
        self.reset_control()
        self.filter = DepthFilter()
        self.imu_missing = False
        self.records = []
        self.inspections = {}
        self.observe()
        self.record()

    def reset_control(self):
        self.guard = (DetourGuard if self.avoid else WalkGuard)(self.frame*DT)
        self._path_stop = False
        if self.task:
            self.navigator = LabMission(CAL, .45, TURN_TO_FRONT, self.task)
        else:
            self.navigator = MappedDetour(CAL, .45, TURN_TO_FRONT) if self.avoid else None

    def set_avoid(self, enabled, task=None):
        enabled = enabled or task is not None
        if enabled != self.avoid or self.task != task:
            self.task = task
            self.avoid = enabled
            self.manual_command = None
            self.reset_control()
            self.record()

    def observe(self):
        raw, self.rgb = virtual_camera(self.scene,self.travelled,self.frame,current_pose=self.robot_pose,
                                       motion=self.motion)
        self._readings = None
        self._targets = None
        image,info = camera_messages(raw,self.frame)
        self.raw, _, self.result = inspect_pair(image,info,CAL)
        self.filtered = self.filter.apply(self.raw,(self.frame+1)*DT,image.header.frame_id)

    def reposition(self):
        """Start a fresh stationary exposure while keeping this field run's observations."""
        self.travelled = 0.
        self._pose=self.start_pose
        self.motion=REST
        self.manual_command=None
        self.frame += 1
        self.reset_control()
        self.filter = DepthFilter()
        self.observe()
        self.record()

    @property
    def gauge_readings(self):
        if self._readings is None:
            from gauge_reader import read_gauges
            self._readings = read_gauges(self.rgb)
        return self._readings

    @property
    def vision_targets(self):
        if self._targets is None:
            from field_vision import read_field
            self._targets = read_field(self.rgb,self.raw,self.gauge_readings)
        return self._targets

    def refresh_board(self,geometry_changed=False):
        if geometry_changed:
            if self.frame and self.guard.state!="STOPPED":
                self.step(advance=False)
                return
            self.observe()
        else:
            _,self.rgb = virtual_camera(self.scene,self.travelled,self.frame,current_pose=self.robot_pose,
                                        motion=self.motion)
            self._readings = None
            self._targets = None
        self.record()

    def gauge_at_pixel(self,u,v):
        """Editor picking only. Resolve the nearest visible plate using the camera ray."""
        sc = self.scene
        if not sc.gauges:
            return None
        camera = sensor_pose(sc,self.travelled,self.robot_pose)
        ray = np.array([DX[v,u],DY[v,u],1.]) @ camera[1:]
        if ray[1] <= .001:
            return None
        hits = []
        labels,owners=plate_geometry(sc)
        for (cx,y,cz,_,width,height,tile),owner in zip(labels,owners):
            if owner not in DIALS:
                continue
            depth = (y-camera[0,1])/ray[1]
            if depth<=0:
                continue
            x,_,z = camera[0]+depth*ray
            inside = abs(x-cx)<=width/2 and abs(z-cz)<=height/2
            if inside and 0<self.raw[v,u]<65535 and depth<=self.raw[v,u]*.001+.025:
                hits.append((depth,int(tile)+1))
        return min(hits)[1] if hits else None

    @property
    def velocity(self):
        return self.auto_command[0]

    @property
    def auto_command(self):
        if self.guard.state!="FORWARD":
            return (0.,0.)
        return self.navigator.command if self.avoid else (FORWARD_MPS,0.)

    def turned_pose(self, yaw):
        """The pose tracks the nose. Both driving modes turn about the chassis centre."""
        if not yaw:
            return self._pose
        pivot=self._pose.advance(-TURN_TO_FRONT)
        heading=wrapped(pivot.heading_deg+yaw)
        return RobotPose(pivot.right,pivot.forward,heading).advance(TURN_TO_FRONT)

    def step(self, advance=True):
        if self.guard.state == "STOPPED":
            return
        if self.avoid and self.manual_command is not None:
            self.reset_control()
        self.manual_command=None
        if advance:
            speed,yaw=self.auto_command
            self.motion=advance_gait(self.motion,speed,0.,yaw)
            distance=speed*DT
            self._pose=self.turned_pose(yaw*DT).advance(distance)
            self.travelled += distance
        self.next_exposure()

    @property
    def geometry_only(self):
        # A near wall can alternately obscure the ground, enter the 1 m gate
        # and sit on its boundary. A missing-depth or IMU fault is different.
        return (not self.imu_missing and not self.scene.dropout
                and self.result.coverage_problem in (None,TILT,LOW_EDGE))

    @property
    def can_retreat(self):
        """Only a front-view stop can be cleared by repositioning the virtual dog."""
        return self._path_stop and self.guard.state=="STOPPED" and self.geometry_only

    def drive(self,side,forward,turn_deg):
        """One simulated tick in body coordinates. Turning and reversing allow inspection."""
        if self.guard.state=="STOPPED" and not self.can_retreat:
            return
        if forward>0 and (self.result.state!="CLEAR" or self.imu_missing or self.can_retreat):
            forward=0.
        if self.can_retreat and not (side or forward or turn_deg):
            return
        turned=self.turned_pose(turn_deg)
        x,y,_=turned.to_world((side,forward,0))
        bounds=((-4.15,4.15),(-4.55,4.55)) if self.scene.contest else ((-1.22,1.22),(-2.65,4.02))
        x=float(np.clip(x,*bounds[0]))
        y=float(np.clip(y,*bounds[1]))
        self._pose=RobotPose(x,y,turned.heading_deg)
        delta=np.array([x-turned.right,y-turned.forward,0.])@turned.basis().T
        self.travelled+=float(np.hypot(delta[0],delta[1]))
        self.manual_command=(delta[1]/DT,delta[0]/DT,turn_deg/DT)
        self.motion=advance_gait(self.motion,*self.manual_command)
        self.next_exposure()

    def next_exposure(self):
        self.frame += 1
        now = self.frame * DT
        stamp = (1 + self.frame) * 100_000_000
        self.observe()
        # Re-observe after an explicit manual manoeuvre. Discard the old route,
        # but keep the pose, mileage, inspection results and previous frames.
        if self.can_retreat and self.manual_command is not None and self.result.state=="CLEAR":
            self.reset_control()
        if not self.imu_missing:
            self.guard.fresh("imu", stamp, stamp, now)
        if self.avoid:
            self.guard.fresh("odom", stamp, stamp, now)
        stopped=self.guard.state=="STOPPED"
        self.guard.depth(self.result, stamp, stamp, now)
        if not stopped and self.guard.state=="STOPPED":
            # Only a fresh depth observation can cause a recoverable stop.
            # Keep sensor outages, invalid samples and planner stops latched.
            self._path_stop=self.guard.stamps.get("depth")==stamp and self.geometry_only
        # On the ROS host the planner starts on the first exposure after arming.
        already_armed=self.guard.state=="FORWARD"
        self.guard.tick(now)
        if (self.avoid and self.guard.state=="FORWARD" and self.manual_command is None
                and (not self.task or already_armed)):
            self.navigator.update(self.raw,K,self.result,self.robot_pose,now)
            if not self.task:
                self.navigator.record_view(self.raw,K,self.result,self.robot_pose,now)
            if self.navigator.phase=="STOP":
                self.guard.stop(self.navigator.reason)
        self.record()

    def record(self):
        result = self.result
        pose = self.robot_pose
        row = dict(frame=self.frame,time_s=round(self.frame*DT,3),travel_m=round(self.travelled,4),
                   robot_room_x_m=round(pose.right,5),robot_room_y_m=round(pose.forward,5),
                   robot_heading_deg=pose.heading_deg,detector=result.state,
                   control=self.guard.state,virtual_vx_mps=self.velocity,forward_m=result.forward_m,
                   right_m=result.right_m,height_m=result.height_m,hit_pixels=int(result.obstacle_mask.sum()),
                   ground_confirmed=result.ground_plane is not None,reason=self.guard.reason or result.reason,
                   filter_cut=int(self.filtered[2].sum()),filter_corrected=int(self.filtered[3].sum()),
                   target_initial_m=self.scene.distance,target_right_m=self.scene.lateral,
                   target_height_m=self.scene.height,target_width_m=self.scene.width,stool=self.scene.stool,
                   depth_masked=self.scene.dropout,far_spikes=self.scene.spikes,stereo_noise=self.scene.stereo_noise,
                   imu_missing=self.imu_missing,gait=self.scene.gait,
                   fault=self.scene.fault,review=result.coverage_problem or "",
                   review_pixels=int(result.review_mask.sum()) if result.review_mask is not None else 0)
        row.update(gauge_year=self.scene.gauge_year if self.scene.gauges else None,
                   gauge_sample=self.scene.gauge_sample if self.scene.gauges else None,
                   gauge_rotations_deg="|".join(map(str,self.scene.gauge_rotations)) if self.scene.gauges else "",
                   gauge_distances_m="|".join(map(str,self.scene.gauge_distances)) if self.scene.gauges else "",
                   gauge_results="|".join(r.state for r in self.gauge_readings) if self.scene.gauges else "")
        field_active=self.scene.contest or (self.scene.objects is not None and
                     visible_in(self.scene,(*CABINETS,*CONES,TABLE,*BARS,*BINS)))
        if field_active:
            for target in self.vision_targets:
                if target.region and target.label in ("偏低","正常","偏高"):
                    self.inspections[target.region] = target.label
        row["camera_targets"] = "|".join(t.description for t in self.vision_targets) if field_active else ""
        speed,turn=self.auto_command
        vx,vy,yaw=self.manual_command or (speed,0.,turn)
        row.update(drive_mode="manual" if self.manual_command is not None else "automatic",
                   virtual_vx_mps=vx,virtual_right_mps=vy,virtual_yaw_deg_s=yaw,
                   avoidance_phase=self.navigator.phase if self.avoid else "",
                   avoidance_side=self.navigator.side if self.avoid else 0,
                   completed_detours=self.navigator.completed if self.avoid else 0)
        row["region_states"] = "|".join(k+"="+v for k,v in sorted(self.inspections.items()))
        row.update(task=self.task or "", goal_m=self.navigator.goal if self.task else "",
                   progress_m=self.navigator.y if self.task else "",
                   cross_track_m=self.navigator.x if self.task else "",
                   arrived=bool(self.task and self.navigator.arrived))
        row["visible_objects"]=""
        lights=(default_lights(self.scene.contest) if self.scene.objects is None
                else self.scene.objects[LIGHTS])
        for i,lamp in enumerate(lights,1):
            prefix=f"light_{i}_"
            row[prefix+"on"]=bool(lamp[VISIBLE])
            row[prefix+"x_m"]=round(float(lamp[X]),4)
            row[prefix+"y_m"]=round(float(lamp[Y]),4)
            row[prefix+"z_m"]=round(float(lamp[Z]),4)
            row[prefix+"power"]=round(float(lamp[POWER]),2)
            row[prefix+"kelvin"]=round(float(lamp[KELVIN]))
        if self.scene.objects is not None:
            props=self.scene.objects
            row["visible_objects"]="|".join(NAMES[i] for i in np.flatnonzero(props[:,VISIBLE]))
            target=next((i for i in (POST,*STOOLS) if props[i,VISIBLE]),POST)
            p=props[target]
            row.update(target_initial_m=float(p[Y]-p[WIDTH]/2),target_right_m=float(p[X]),
                       target_height_m=float(p[HEIGHT]) if p[VISIBLE] else 0.,
                       target_width_m=float(p[WIDTH]),stool=target in STOOLS)
        if self.records and self.records[-1]["frame"]==self.frame:
            self.records[-1] = row
        else:
            self.records.append(row)

    def save_csv(self,path):
        with open(path,"w",newline="",encoding="utf-8-sig") as out:
            writer = csv.DictWriter(out,fieldnames=self.records[0].keys())
            writer.writeheader()
            writer.writerows(self.records)

    def measure(self, u, v):
        z = self.raw[v, u] * .001
        plane = self.result.ground_plane
        if not z or self.raw[v, u]==65535 or plane is None:
            return None
        optical = np.array([DX[v, u]*z, DY[v, u]*z, z])
        r, f, h = camera_rotation(CAL) @ optical + [
            CAL.camera_right_m, CAL.camera_forward_m, CAL.camera_height_m]
        return f, r, plane.height_above(r, f, h)
