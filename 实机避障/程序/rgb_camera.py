"""Direct, single-owner D435i capture for gestures. No image transport through ROS."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import math
import threading
import time
import numpy as np

from corridor_geometry import Intrinsics
from hand_motion import TIMEOUT
from horizon_distance import MAX_DEPTH_AGE

def capture_time(frame,rs,wall_ns,now):
    domain=frame.get_frame_timestamp_domain()
    if domain not in (rs.timestamp_domain.system_time,rs.timestamp_domain.global_time):
        raise ValueError('相机时钟尚未与主机对齐 '+str(domain))
    ms=frame.get_timestamp()
    if not math.isfinite(ms) or ms<=0:
        raise ValueError('相机时间戳无效')
    ns=round(ms*1e6)
    age=(wall_ns-ns)*1e-9
    if not -.05<=age<TIMEOUT:
        raise ValueError('相机帧龄异常 %.0fms'%(age*1000))
    return ns,now-max(0.,age)

def depth_data(frame,rs,scale):
    profile=frame.profile.as_video_stream_profile()
    k=profile.get_intrinsics()
    if k.model!=rs.distortion.none and any(abs(x)>1.e-6 for x in k.coeffs):
        raise ValueError('需要已校正的原始深度图')
    camera=Intrinsics(k.width,k.height,k.fx,k.fy,k.ppx,k.ppy)
    raw=np.asanyarray(frame.get_data())
    units=frame.get_units() if hasattr(frame,'get_units') else scale
    if (raw.dtype!=np.uint16 or raw.shape!=(k.height,k.width)
            or not math.isfinite(units) or abs(units-.001)>1e-8):
        raise ValueError('深度尺寸或毫米单位不符')
    return camera,raw.copy()

class CameraFeed:
    """Independent capture and inference. A single latest image and bounded sign history."""
    def __init__(self,detector,classify,depth=True):
        self.detector=detector
        self.classify=classify
        self.depth=depth
        self.quit=threading.Event()
        self.updated=threading.Event()
        self.lock=threading.Lock()
        self.outputs=deque(maxlen=12)
        self.latest=None
        self.error=None
        self.dropped=False
        self.t=0.
        self.sign='unknown'
        self.total=self.processed=0
        self.cost=deque(maxlen=120)
        self.assess=None

    def __enter__(self):
        self.reader=threading.Thread(target=self.read_loop,daemon=True)
        self.worker=threading.Thread(target=self.recognize,daemon=True)
        self.reader.start()
        self.worker.start()
        return self

    def __exit__(self,*_):
        self.quit.set()
        self.updated.set()
        self.reader.join(2.)
        self.worker.join(1.)

    def read_loop(self):
        try:
            import pyrealsense2 as rs
            ctx=rs.context()
            devices=list(ctx.query_devices())
            if len(devices)!=1:
                raise RuntimeError('必须只连接本机一台 D435i，当前设备数 %d'%len(devices))
            device=devices[0]
            if 'D435' not in device.get_info(rs.camera_info.name):
                raise RuntimeError('未确认本机 D435i')
            pipe=rs.pipeline(ctx)
            cfg=rs.config()
            cfg.enable_device(device.get_info(rs.camera_info.serial_number))
            fps=15 if self.depth else 30
            cfg.enable_stream(rs.stream.color,640,480,rs.format.rgb8,fps)
            if self.depth:
                cfg.enable_stream(rs.stream.depth,848,480,rs.format.z16,fps)
            print('相机直读，彩色 640×480', '深度 848×480' if self.depth else '仅彩色',fps,'帧/秒')
            try:
                active=pipe.start(cfg)
            except RuntimeError as exc:
                raise RuntimeError('相机打开失败，请先退出旧预览和窗口 1 的 ROS 相机。'+str(exc))
            try:
                scale=active.get_device().first_depth_sensor().get_depth_scale() if self.depth else None
                self.capture(pipe,rs,scale)
            finally:
                pipe.stop()
        except Exception as exc:
            self.error=str(exc) or type(exc).__name__

    def capture(self,pipe,rs,scale):
        start=time.monotonic()
        previous=None
        while not self.quit.is_set():
            frames=pipe.wait_for_frames(1500 if previous else 5000)
            color=frames.get_color_frame()
            depth=frames.get_depth_frame() if self.depth else None
            if not color or (self.depth and not depth):
                continue
            now=time.monotonic()
            wall=time.time_ns()
            try:
                cs,ct=capture_time(color,rs,wall,now)
                ds,dt=capture_time(depth,rs,wall,now) if self.depth else (cs,ct)
            except ValueError:
                if previous is None and now-start<6:
                    continue
                raise
            if abs(cs-ds)>80000000:
                continue
            if previous:
                if cs<previous[0] or ds<previous[1]:
                    raise ValueError('相机时间倒退')
                if cs==previous[0] or ds==previous[1]:
                    continue
            rgb=np.asanyarray(color.get_data())
            if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
                raise ValueError('彩色格式不符')
            k,raw=depth_data(depth,rs,scale) if self.depth else (None,None)
            if previous and k!=previous[2]:
                raise ValueError('相机内参改变')
            previous=cs,ds,k
            self.latest=(ct,np.ascontiguousarray(rgb[:,::-1]),ds,dt,k,raw)
            self.total+=1
            self.updated.set()

    def recognize(self):
        prior=0.
        try:
            while not self.quit.is_set():
                if not self.updated.wait(.1):
                    continue
                self.updated.clear()
                item=self.latest
                if item is None or item[0]<=prior:
                    continue
                prior=item[0]
                start=time.monotonic()
                sign=self.classify(self.detector,item[1])
                self.cost.append(1000*(time.monotonic()-start))
                self.processed+=1
                with self.lock:
                    if len(self.outputs)==self.outputs.maxlen:
                        self.dropped=True
                    self.outputs.append((prior,sign))
        except Exception as exc:
            self.error='彩色推理异常 '+str(exc)

    def check(self):
        if self.error is not None:
            raise RuntimeError(self.error)
        if not self.reader.is_alive() or not self.worker.is_alive():
            raise RuntimeError('采集或推理进程已退出')

    def fresh(self):
        after=time.monotonic()
        with self.lock:
            self.outputs.clear()
            self.dropped=False
        while time.monotonic()-after<12:
            self.check()
            with self.lock:
                if self.outputs:
                    t,sign=self.outputs.popleft()
                    if after<t and 0<=time.monotonic()-t<TIMEOUT:
                        self.t,self.sign=t,sign
                        return
            time.sleep(.005)
        raise RuntimeError('直读未就绪，收到 %d 组图，完成 %d 次推理'%(self.total,self.processed))

    def drain(self):
        self.check()
        with self.lock:
            if self.dropped:
                raise RuntimeError('彩色手势队列积压')
            batch=list(self.outputs)
            self.outputs.clear()
        for t,sign in batch:
            if not 0<t-self.t<TIMEOUT:
                raise RuntimeError('彩色帧中断或倒退')
            self.t=t
        if not 0<=time.monotonic()-self.t<TIMEOUT:
            raise RuntimeError('彩色手势已过期')
        if batch:
            self.sign=batch[-1][1] if len({sign for _,sign in batch})==1 else 'stop'
        return bool(batch)

    def depth_stream(self,node,cal,on_error):
        if not self.depth or self.assess is None:
            raise RuntimeError('行走需同步深度和实机标定')
        return DirectDepth(self,cal,on_error)

class DirectDepth:
    def __init__(self,feed,cal,on_error):
        self.feed,self.cal,self.on_error=feed,cal,on_error
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.after=time.monotonic()
        self.future=None

    def poll(self):
        try:
            return self.step()
        except Exception as exc:
            self.on_error(str(exc))
            return None

    def step(self):
        result=None
        self.feed.check()
        if self.future is not None:
            if time.monotonic()>=self.expiry:
                raise RuntimeError('直读深度处理超时')
            if not self.future.done():
                return None
            result=self.header,self.expiry,self.raw,self.k,self.future.result()
            self.future=None
        item=self.feed.latest
        if item is not None and item[3]>self.after:
            _,_,ns,self.after,self.k,self.raw=item
            self.expiry=self.after+MAX_DEPTH_AGE
            if time.monotonic()>=self.expiry:
                raise RuntimeError('直读深度帧过期')
            s,n=divmod(ns,10**9)
            self.header=SimpleNamespace(frame_id='d435_depth_optical_frame',stamp=SimpleNamespace(sec=s,nanosec=n))
            self.future=self.pool.submit(self.feed.assess,self.raw,self.k,self.cal)
        return result

    def close(self):
        self.pool.shutdown(wait=False)
