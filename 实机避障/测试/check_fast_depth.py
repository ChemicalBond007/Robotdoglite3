"""Offline cross-checks. Use a C compiler from PATH. The temporary library is
loaded in a child so it can be deleted on both Windows and Linux."""
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"程序"))
from depth_fast import PixelEngine,compile_local,compare
from corridor_geometry import assess_3d
from check_cruise import scene,CAL,intrinsics
from check_corridor import example_calibration,synthetic_scene

def equivalence(engine):
    from dataclasses import replace
    from collections import Counter
    stats=Counter()
    def check(raw,k,cal,tag):
        ref=assess_3d(raw,k,cal)
        fast=engine(raw,k,cal)
        why=compare(ref,fast)
        if why:
            print(tag,repr(k),repr(cal),why,ref.state,fast.state,ref.coverage_problem,fast.coverage_problem)
            if why.endswith("_mask"):print(np.sum(getattr(ref,why)!=getattr(fast,why)))
            raise AssertionError(why)
        stats[ref.state,ref.coverage_problem]+=1
    k0,c0=example_calibration()
    for depth in [0,65535,300,800,2000]:
        check(np.full((k0.height,k0.width),depth,np.uint16),k0,c0,'flat')
    empty=synthetic_scene(k0,c0)
    for n in range(10):
        frame=empty.copy()
        if n==0:frame[133,159]=900
        if n==1:frame[123:169,158:161]=0
        if n==2:frame[123:169,158:161]=65535
        if n==3:frame[224:236,139:175]+=240
        if n==4:frame[224:236,139:175]=0
        if n==5:frame=synthetic_scene(k0,c0,[((-.09,.80,0.),(.09,.99,.098))])
        if n==6:frame[125:165,159]=900
        if n==7:frame=frame.astype('>u2')
        if n==8:frame=frame[:,::-1]
        check(frame,k0,c0,n)
    rng=np.random.RandomState(736)
    for i in range(165):
        k=intrinsics((1,2,4)[i%3])
        c=replace(CAL,pitch_down_deg=rng.uniform(11,24),roll_right_down_deg=rng.uniform(-2,2),yaw_right_deg=rng.uniform(-4,4),camera_right_m=rng.uniform(-.065,.065))
        objs=[] if i%5==0 else [(rng.uniform(-.5,.5),rng.uniform(.45,1.65),rng.uniform(.025,.65),.22,rng.choice([.098,.10,.104,.33,.52]))]
        raw,_,r=scene(k,0.,0.,0.,objs,c)
        if i%4:
            raw[rng.random_sample(raw.shape)<rng.choice([.01,.09,.19])]=0
        if i%9==0: raw[raw>0]+=np.uint16(10)
        check(raw,k,c,i)
    print('identical',sum(stats.values()),stats)

def check_stream(engine):
    from types import SimpleNamespace as M
    from unittest.mock import MagicMock, patch
    from horizon_distance import CalibratedDepthStream
    from depth_fast import self_check
    self_check(engine)
    subs={}
    node=MagicMock()
    node.create_subscription.side_effect=lambda _,name,cb,qos: subs.update({name:cb})
    node.get_clock.return_value.now.side_effect=lambda:M(nanoseconds=time.time_ns())
    seen=[];bad=[]
    def stats(depth,k,observation,times):
        seen.append((observation.state,(sum(times[:3])+time.monotonic()-times[3])*1e3))
    def head(ns):
        s,n=divmod(ns,10**9)
        return M(frame_id="camera_depth_optical_frame",stamp=M(sec=s,nanosec=n))
    def frame(raw,k,age=0., mismatch=0):
        time.sleep(.020)
        ns=time.time_ns()-int(age*1e9)
        info=M(header=head(ns+mismatch),width=k.width,height=k.height,p=[k.fx,0.,k.cx,0.,0.,k.fy,k.cy,0.,0.,0.,1.,0.])
        depth=M(header=head(ns),width=k.width,height=k.height,encoding="16UC1",is_bigendian=False,step=2*k.width,data=raw.tobytes())
        subs['/camera/depth/camera_info'](info)
        subs['/camera/depth/image_rect_raw'](depth)
    def finish(stream):
        assert stream.poll() is None
        if stream.future is not None:
            stream.future.result(timeout=3.)
        return stream.poll()

    with patch.dict(sys.modules,{'rclpy.qos':MagicMock(),'sensor_msgs.msg':MagicMock()}):
        stream=CalibratedDepthStream(node,CAL,bad.append,assess=engine,diagnostic=stats)
        k=intrinsics(1)
        clear=scene(k,0,0,0,[])[0]
        near=scene(k,0,0,0,[(0.,.80,.40,.25,.32)])[0]
        frame(clear,k)
        res=finish(stream)
        assert res[-1].state=='CLEAR' and not bad
        frame(near,k,.42)
        assert not finish(stream) and len(bad)==1
        frame(near,k,mismatch=1)
        assert not finish(stream) and len(bad)==1
        frame(clear,k)
        frame(near,k)
        assert finish(stream)[-1].state=="DANGER",bad
        frame(clear,k)
        assert stream.poll() is None
        stream.future.result(timeout=3)
        stream.job_expiry=time.monotonic()-.01
        assert not stream.poll() and bad[-1]=="3D result expired"
        frame(clear,k)
        assert stream.poll() is None
        stream.invalidate("test invalidation")
        assert not finish(stream)
        stream.close()
        assert not node.create_publisher.called
    print("Matched, freshest, stale, one-nanosecond mismatch, in-flight invalidation, expired result, no writer",seen,bad)

def test(binary):
    engine=PixelEngine(binary)
    equivalence(engine)
    check_stream(engine)
    from unittest.mock import patch
    import check_cruise
    with patch.object(check_cruise,"assess_3d",engine):
        check_cruise.main()


if __name__=="__main__":
    if len(sys.argv)>2 and sys.argv[1]=="--local-test-lib":
        test(sys.argv[2])
    else:
        with TemporaryDirectory() as temp:
            binary=compile_local(temp)
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),
                            "--local-test-lib",str(binary)]+sys.argv[1:],check=True)
