"""Only D435i colour. Keep the camera producer independent of gesture inference."""
from collections import deque
import threading
import time
import math
import numpy as np
from hand_motion import TIMEOUT

class StaleInput(RuntimeError):
    """No usable decision. The controller must discard arming and send zero."""

class CameraFeed:
    def __init__(self,model,classify):
        self.model,self.classify=model,classify
        self.out=deque(maxlen=16)
        self.lock=threading.Lock()
        self.quit=threading.Event()
        self.changed=threading.Event()
        self.latest=self.failure=None
        self.picture=self.view=None
        self.ms=self.fps=0.
        self.t=self.done=0.
        self.sign='none'
        self.dropped=False

    def __enter__(self):
        import pyrealsense2 as rs
        self.rs=rs
        self.pipe=rs.pipeline()
        config=rs.config()
        config.enable_stream(rs.stream.color,640,480,rs.format.rgb8,30)
        try:
            self.pipe.start(config)
        except RuntimeError as err:
            raise RuntimeError('请先关掉窗口 1 相机和旧彩色预览。'+str(err))
        self.reader=threading.Thread(target=self.capture,daemon=True)
        self.worker=threading.Thread(target=self.infer,daemon=True)
        self.reader.start()
        self.worker.start()
        return self

    def __exit__(self,*_):
        self.quit.set()
        self.changed.set()
        self.reader.join(1.6)
        self.worker.join(.6)
        self.pipe.stop()

    def capture(self):
        try:
            last_id=None
            base=None
            while not self.quit.is_set():
                frames=self.pipe.wait_for_frames(1500 if last_id is not None else 5000)
                frame=frames.get_color_frame()
                if not frame:
                    continue
                now=time.monotonic()
                number=frame.get_frame_number()
                if last_id is not None and number<=last_id:
                    raise ValueError('彩色图重复或倒退')
                last_id=number
                ts=frame.get_timestamp()*.001
                if not math.isfinite(ts) or ts<=0:
                    raise ValueError('无效的彩色时间戳')
                domain=frame.get_frame_timestamp_domain()
                if domain==self.rs.timestamp_domain.hardware_clock:
                    if base is None:
                        base=now-ts
                    lag=now-(base+ts)
                else:
                    lag=time.time()-ts
                if not -.05<=lag<TIMEOUT:
                    raise ValueError('彩色图时钟异常或画面已过期')
                rgb=np.asanyarray(frame.get_data())
                if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
                    raise ValueError('彩色图格式异常')
                self.latest=now-max(0.,lag),np.ascontiguousarray(rgb[:,::-1])
                self.changed.set()
        except Exception as exc:
            self.failure=str(exc)

    def infer(self):
        prior=0.
        previous=None
        try:
            while not self.quit.is_set():
                if not self.changed.wait(.1):
                    continue
                self.changed.clear()
                if self.latest is None:
                    continue
                t,rgb=self.latest
                if t<=prior:
                    continue
                prior=t
                start=time.monotonic()
                raw,hands=self.model.read(rgb)
                sign=self.classify(raw,hands)
                done=time.monotonic()
                self.ms=(done-start)*1e3
                if previous is not None:
                    hz=1./max(.001,done-previous)
                    self.fps=.8*self.fps+.2*hz if self.fps else hz
                previous=done
                self.picture=t,rgb,sign,hands,self.ms,self.fps,done
                with self.lock:
                    self.dropped |= len(self.out)==self.out.maxlen
                    self.out.append((t,sign,done))
        except Exception as exc:
            self.failure=str(exc)

    def check(self):
        if self.view is not None:
            self.view.check()
        if self.failure is not None or not self.worker.is_alive() or not self.reader.is_alive():
            raise RuntimeError('彩色识别中断 '+str(self.failure))

    def status(self,phase):
        if self.view is not None:
            self.view.phase=phase

    def fresh(self):
        after=time.monotonic()
        with self.lock:
            self.out.clear()
            self.dropped=False
        while time.monotonic()-after<8:
            self.check()
            with self.lock:
                if self.out:
                    t,sign,done=self.out.popleft()
                    if t>after and t<=done and 0<=time.monotonic()-t<TIMEOUT:
                        self.t,self.sign,self.done=t,sign,done
                        return
            time.sleep(.005)
        raise RuntimeError('彩色识别没有及时返回，单次推理 %.0f ms'%self.ms)

    def healthy(self,trigger=False):
        # Only new commands depend on the exposure time of the classified image.
        # During a bounded move monitor both the 30 Hz camera and the inference
        # heartbeat. At 6 Hz the last classified exposure can be 2 cycles old.
        frame=self.latest
        now=time.monotonic()
        return (frame is not None and 0<=now-frame[0]<TIMEOUT
                and 0<=now-self.done<TIMEOUT
                and (not trigger or 0<=now-self.t<TIMEOUT))

    def drain(self):
        self.check()
        with self.lock:
            if self.dropped:
                raise RuntimeError('手势积压')
            batch=list(self.out)
            self.out.clear()
        gap=False
        for t,_,done in batch:
            if not (0<t-self.t<TIMEOUT and 0<done-self.done<TIMEOUT and 0<=done-t<TIMEOUT):
                gap=True
            self.t,self.done=t,done
        if gap or not self.healthy(trigger=bool(batch)):
            self.sign='unknown'
            raise StaleInput('彩色识别超时')
        if batch:
            self.sign=batch[-1][1] if len({s for t,s,_ in batch})==1 else 'stop'
        return bool(batch)
