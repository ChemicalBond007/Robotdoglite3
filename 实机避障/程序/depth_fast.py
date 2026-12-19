"""Full-resolution equivalent of the NumPy depth checks for a low-power Jetson.

Compile only the local pixel loops in a private temporary directory. No ROS,
network, package installer or actuator access. Ground fitting and safety
thresholds are shared with the reference implementation.
"""
import ctypes as ct
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from corridor_geometry import (Assessment, EPS_M, LIMIT_MM, MIN_HEIGHT_MM, _rays,
                               _coverage, assess_3d)
from ground_reference import INLIER_M, fit_ground
from depth_evidence import (MAX_BELOW_M, EDGE_BAND_M, GAP, DROP, SPECK, FLOOR_GAP,
                            TILT, _supported, _patch, _edge_review)


def compile_local(directory, cc=None):
    compiler = cc or shutil.which("cc") or shutil.which("gcc") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("没有找到本机 C 编译器，将保留原始算法")
    src = Path(__file__).resolve().with_name("depth_kernels.c")
    outfile = Path(directory)/("depth.dll" if os.name=="nt" else "depth.so")
    args = [compiler,"-x","c","-std=c99","-O3","-fPIC","-shared","-ffp-contract=off",
            "-fno-fast-math",str(src),"-o",str(outfile),"-lm"]
    proc = subprocess.run(args,stdin=subprocess.DEVNULL,capture_output=True,timeout=45)
    if proc.returncode:
        raise RuntimeError("编译失败 "+proc.stderr.decode("utf-8","replace")[:230])
    return outfile


class PixelEngine:
    def __init__(self, binary):
        self.lib = ct.CDLL(str(binary))
        i = ct.c_int
        def array(dtype,ndim):
            return np.ctypeslib.ndpointer(dtype=dtype,ndim=ndim,flags=("C_CONTIGUOUS","ALIGNED"))
        u, f, b = array(np.uint16,2), array(np.float32,2), array(np.bool_,2)
        p = array(np.float32,1)
        self.lib.scan_frame.argtypes = [i,u,f,f,f,p,array(np.bool_,3),f,p]
        self.lib.scan_frame.restype = i
        self.lib.count_gate.argtypes = [i]*5+[f,f,f,p,b,b,f,b,array(np.int32,2)]
        self.lib.count_gate.restype = None
        self.ground_ms = 0.
        self.pixel_ms = 0.

    def __call__(self, raw, k, cal, *, boxes=False):
        if (not isinstance(raw,np.ndarray) or raw.shape!=(k.height,k.width)
                or raw.dtype.kind!="u" or raw.dtype.itemsize!=2 or raw.size>50_000_000):
            raise ValueError("无效的深度帧或内参尺寸")
        mm = np.require(raw,dtype=np.uint16,requirements=["C","A"])
        rays = _rays(k,cal)
        if any(ray.shape!=mm.shape for ray in rays):
            raise ValueError("投影与深度尺寸不一致")
        before=time.monotonic()
        # fit_ground internally chooses exactly this lattice. The lattice
        # now fits inside its sampling bounds, so its second stride is 1.
        sub=np.s_[::max(1,(k.height+55)//56),::max(1,(k.width+95)//96)]
        sample=mm[sub]
        d=sample.astype(np.float32)*np.float32(.001)
        cx,cy,cz=cal.camera_right_m,cal.camera_forward_m,cal.camera_height_m
        plane=fit_ground(cx+d*rays[0][sub],cy+d*rays[1][sub],cz+d*rays[2][sub],
                         (sample!=0)&(sample!=65535))
        middle=time.monotonic()
        self.ground_ms=(middle-before)*1e3
        if plane is None:
            # Keep the original diagnostic mask even when ground is unknown.
            z=mm.astype(np.float32)*np.float32(.001)
            r,f=cx+z*rays[0],cy+z*rays[1]
            corridor=((mm!=0)&(mm!=65535)&(f>0)&(f<=LIMIT_MM/1000+EPS_M)
                      &(np.abs(r)<=cal.half_width_m+EPS_M))
            empty=np.zeros_like(corridor)
            self.pixel_ms=(time.monotonic()-middle)*1e3
            return Assessment("UNKNOWN","ground plane unconfirmed",None,None,None,None,None,
                              corridor,empty,empty,empty,None)
        a,b,c=plane.a,plane.b,plane.c
        half=cal.half_width_m
        norm=math.sqrt(1.+a*a+b*b)
        params=np.array([cx,cy,cz,a,b,c,norm,half,MIN_HEIGHT_MM/1000-EPS_M,
                         LIMIT_MM/1000+EPS_M,half+EPS_M,INLIER_M,MAX_BELOW_M,
                         cz-a*cx-b*cy-c,half+.30,.100-EDGE_BAND_M,
                         plane.height_above(cx,cy,cz),norm+1],np.float32)
        if not np.isfinite(params).all() or half<1.e-6:
            raise ValueError("投影参数无效")
        masks=np.empty((9,k.height,k.width),bool)
        forward=np.empty(mm.shape,np.float32)
        hit=np.empty(3,np.float32)
        index=self.lib.scan_frame(mm.size,mm,*rays,params,masks,forward,hit)
        valid,corridor,ground,obstacles,below,missing,tilt,edge,high=masks
        def count_gate(gate,x0,x1,y0,y1,tested,hmin,hmax,norm):
            cfg=np.array([a,b*gate,c,norm,gate-cy,cx,cz,half,hmin,hmax,hmax-hmin,gate],np.float32)
            hist=np.zeros((2,24),np.int32)
            self.lib.count_gate(k.width,x0,x1,y0,y1,*rays,cfg,valid,corridor,forward,tested,hist)
            return hist[0],hist[1]
        layers=[] if boxes else None
        tested,problem=_coverage(valid,corridor,forward,k,cal,plane,rays,count_gate,layers)
        details=tuple(layers) if layers is not None and len(layers)==3 else None
        mask=tested & ~valid if problem else None
        if problem is None:
            problem,mask=_review(mm,k,index,valid,tested,below,missing,tilt,edge)
        self.pixel_ms=(time.monotonic()-middle)*1e3
        if index>=0:
            row,col=divmod(index,k.width)
            f,r,h=map(float,hit)
            result=Assessment("DANGER","obstacle in straight path",int(round(1000*f)),(col,row),h,r,f,
                              corridor,obstacles,tested,ground,plane,problem,mask,details)
        else:
            result=Assessment("UNKNOWN" if problem else "CLEAR",problem or "observed path clear",
                              None,None,None,None,None,corridor,obstacles,tested,ground,plane,problem,mask,details)
        return result


def _review(mm,k,index,valid,tested,below,missing,tilt,edge):
    if index>=0:
        row,col=divmod(index,k.width)
        rx,ry=max(3,math.ceil(.022*k.fx)),max(3,math.ceil(.022*k.fy))
        x,y=max(0,col-rx),max(0,row-ry)
        crop=np.s_[y:row+ry+1,x:col+rx+1]
        local=mm[crop].astype(np.float32)*np.float32(.001)
        if not _supported(local,valid[crop],row-y,col-x,k):
            mask=np.zeros_like(valid)
            mask[row,col]=True
            return SPECK,mask
    gaps=tested & ~valid
    if _patch(gaps,k,((.008,.070),(.070,.008),(.028,.028)),.90):
        return GAP,gaps
    if _patch(below,k,((.025,.025),(.060,.012)),.80):
        return DROP,below
    if _patch(missing,k,((.035,.035),(.080,.014)),.90):
        return FLOOR_GAP,missing
    if index<0:
        if tilt.any():
            return TILT,tilt
        if edge.any():
            return _edge_review(edge,k)
    return None,None


def compare(ref,fast):
    """Compare all masks, metric hits and decisions for a single exposure."""
    for key in ("state","reason","nearest_mm","pixel","coverage_problem","layer_check"):
        if getattr(ref,key)!=getattr(fast,key):
            return key
    for key in ("height_m","right_m","forward_m"):
        v,w=getattr(ref,key),getattr(fast,key)
        if (v is None)!=(w is None) or (v is not None and abs(v-w)>1.e-6):
            return key
    for key in ("obstacle_mask","coverage_mask","ground_mask","corridor_mask","review_mask"):
        if not np.array_equal(getattr(ref,key),getattr(fast,key)):
            return key
    return None


def load_engine():
    """The system loader holds the Linux shared object after unlinking."""
    if os.name!="posix":
        raise RuntimeError("此入口仅供 Linux 感知主机使用")
    with TemporaryDirectory(prefix="lite3_depth_") as tmp:
        return PixelEngine(compile_local(tmp))


def self_check(engine):
    """Never activate a compiled kernel that disagrees on the host fixtures."""
    from check_corridor import example_calibration, synthetic_scene
    k,cal=example_calibration()
    floor=synthetic_scene(k,cal)
    hit=synthetic_scene(k,cal,[((-.09,.80,0.),(.09,.99,.35))])
    hole=floor.copy()
    hole[123:169,158:161]=0
    for frame in (floor,hit,hole):
        mismatch=compare(assess_3d(frame,k,cal),engine(frame,k,cal))
        if mismatch:
            raise ValueError("加速计算自检不一致 "+mismatch)


def prepare():
    import sys
    # Only affect this Python process. ROS callbacks and geometry share the GIL.
    sys.setswitchinterval(min(.001,sys.getswitchinterval()))
    try:
        engine=load_engine()
        self_check(engine)
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError,AttributeError) as exc:
        print("未启用加速，沿用原算法。",exc,flush=True)
        return assess_3d
    print("全分辨率加速已启用，自检一致。",flush=True)
    return engine
