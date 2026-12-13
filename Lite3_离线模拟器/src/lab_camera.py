"""Software-rendered room. RGB and optical-axis depth use the same first hit."""
import ctypes as ct
from dataclasses import dataclass
from math import sin, cos, radians
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gauge_board import MATERIALS, board_texture, plate_geometry
from scene_objects import objects, NAMES


LIB = ct.CDLL(str(Path(__file__).with_name("lab_render.dll")))
FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
RGB = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=3, flags="C_CONTIGUOUS")
DRAW = LIB.draw_lite3_lit
DRAW.restype = None
DRAW.argtypes = ([ct.c_int]*2 + [ct.c_float]*4 + [FLOATS] + [ct.c_float]*3 + [FLOATS]
                 + [ct.c_int]*2 + [ct.c_void_p,ct.c_int,ct.c_int,FLOATS,ct.c_void_p,
                                     ct.c_int,ct.c_int,FLOATS,RGB,ct.c_void_p,ct.c_void_p])
with Image.open(Path(__file__).with_name("木地板纹理.jpg")) as material:
    WOOD = np.ascontiguousarray(material.convert("RGB"))
LIB.floor_texture.argtypes = [RGB,ct.c_int,ct.c_int]
LIB.floor_texture.restype = None
LIB.floor_texture(WOOD, WOOD.shape[1], WOOD.shape[0])
with Image.open(MATERIALS/"2026大型组"/"大型四足_地面图.png") as material:
    FIELD = np.ascontiguousarray(material.convert("RGB"))
LIB.field_texture.argtypes = [RGB,ct.c_int,ct.c_int]
LIB.field_texture.restype = None
LIB.field_texture(FIELD,FIELD.shape[1],FIELD.shape[0])


def venue_print():
    """Repeated print on the perimeter boards, outside the official mat."""
    art = Image.new("RGB",(1800,320),"#123657")
    draw = ImageDraw.Draw(art)
    for x, ink in ((0,"#194869"),(360,"#164164"),(1170,"#184974"),(1600,"#166080")):
        draw.polygon([(x-190,320),(x+90,0),(x+440,0),(x+200,320)],fill=ink)
    for i in range(6):
        x = 1430+66*i
        draw.line([(x-110,320),(x+140,0)], fill="#2a81a3",width=9)
    draw.rectangle((0,303,1800,318),fill="#4bbdc7")
    try:
        title = ImageFont.truetype("msyhbd.ttc",84)
        caption = ImageFont.truetype("arialbd.ttf",44)
    except OSError:
        return np.ascontiguousarray(art)
    draw.text((122,113),"中国高校智能机器人创意大赛",anchor="lm",font=title,fill="#ecf6fa")
    draw.text((128,218),"2026    /    QUADRUPED ROBOTICS",anchor="lm",font=caption,fill="#8bdee3")
    return np.ascontiguousarray(art)


VENUE = venue_print()
LIB.venue_texture.argtypes = [RGB,ct.c_int,ct.c_int]
LIB.venue_texture.restype = None
LIB.venue_texture(VENUE,VENUE.shape[1],VENUE.shape[0])


@dataclass(frozen=True)
class RobotPose:
    """Body front-centre on the lab floor. Zero points at the door; right turns are positive."""
    right: float = 0.
    forward: float = 0.
    heading_deg: float = 0.

    def basis(self):
        angle = radians(self.heading_deg)
        c, s = cos(angle), sin(angle)
        return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])

    def to_world(self, points):
        return np.asarray(points) @ self.basis() + [self.right, self.forward, 0.]

    def advance(self, metres):
        x, y, _ = self.to_world((0., metres, 0.))
        return RobotPose(x, y, self.heading_deg)


def render(scene, robot, size, intrinsics, pose, external=False, phase=0., moving=False, owner_map=None,
           motion=None, quality=False):
    w,h = size
    rgb = np.empty((h,w,3),np.uint8)
    depth = None if external else np.empty((h,w),np.uint16)
    labels,owners = plate_geometry(scene)
    board = board_texture(scene.gauge_year,scene.gauge_rotations) if len(labels) else None
    texture = (None,0,0) if board is None else (board.ctypes.data,board.shape[1],board.shape[0])
    props = np.ascontiguousarray(objects(scene),dtype=np.float32)
    if props.shape != (len(NAMES),6):
        raise ValueError("场景物体数据不完整")
    gait = np.asarray(motion if motion is not None else (phase, float(moving), 0., 0., 0.), np.float32)
    if gait.shape != (5,):
        raise ValueError("步态参数不完整")
    DRAW(w,h,*intrinsics,np.ascontiguousarray(pose,dtype=np.float32).ravel(),
         robot.right,robot.forward,radians(robot.heading_deg),
         gait,external,quality,
         *texture,labels.ravel(),owners.ctypes.data,len(labels),scene.contest,props.ravel(),
         rgb,None if depth is None else depth.ctypes.data,None if owner_map is None else owner_map.ctypes.data)
    return rgb,depth


@dataclass
class Orbit:
    yaw: float = .62
    pitch: float = .42
    radius: float = 1.72
    # With no fixed pivot the view follows the robot.
    pivot: object = None
    lighting: bool = False

    @classmethod
    def for_lighting(cls, contest):
        if contest:
            return cls(yaw=0.,pitch=.26,radius=5.1,pivot=(.41,.10,1.65),lighting=True)
        return cls(yaw=0.,pitch=-.20,radius=3.4,pivot=(0.,.58,1.65),lighting=True)

    @property
    def focal(self):
        return 222. if self.lighting else 374.

    def target(self, robot):
        if self.pivot is not None:
            return np.array(self.pivot,dtype=float)
        return np.array([robot.right,robot.forward-.12,.27])

    def pan(self, robot, dx, dy, focal, contest):
        camera=overview_pose(robot,self.yaw,contest,self)
        self.pivot=self.target(robot)-(dx*camera[1]+dy*camera[2])*self.radius/focal

    def zoom(self, steps):
        self.radius=float(np.clip(self.radius*.83**steps,.25,8.))


def overview_pose(robot, yaw, contest=False, orbit=None):
    orbit=orbit or Orbit(yaw=yaw)
    target=orbit.target(robot)
    c=np.cos(orbit.pitch)
    offset=np.array([c*np.sin(orbit.yaw),-c*np.cos(orbit.yaw),np.sin(orbit.pitch)])
    low=np.array([-4.45,-4.95,.025] if contest else [-1.46,-2.96,.025])
    high=np.array([4.45,4.95,5.5] if contest else [1.46,4.36,2.55])
    target=np.clip(target,low+.02,high-.02)
    # Stop the eye before the first wall along its orbit ray.
    limits=np.divide(np.where(offset>0,high-target,low-target),offset,
                     out=np.full(3,np.inf),where=np.abs(offset)>1e-9)
    eye=target+offset*min(orbit.radius,float(limits.min()))
    forward=-offset
    right=np.array([np.cos(orbit.yaw),np.sin(orbit.yaw),0.])
    return np.stack((eye,right,np.cross(forward,right),forward))
