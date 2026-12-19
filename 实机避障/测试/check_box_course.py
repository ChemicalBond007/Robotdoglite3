"""Regression tests for the opt-in ground-supported box course, no ROS or device I/O.
Run python -B check_box_course.py. Add --full for two 848x480 complete runs.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'程序'))
from corridor_geometry import assess_3d
from depth_fast import compare
from unittest.mock import patch
from corridor_geometry import _rays,_gate_quality
from cruise_probe import candidate
from check_cruise import CAL,feedback,feed,scene,intrinsics
from functools import lru_cache
import numpy as np

@lru_cache(None)
def missing(k,cal):
    rr,rf,ru=_rays(k,cal)
    d=(1.-cal.camera_forward_m)/rf
    x=cal.camera_right_m+d*rr
    h=cal.camera_height_m+d*ru
    lower=(cal.camera_height_m-.1)*2/3+.1
    area=(h>=lower+.001)&(h<cal.camera_height_m-.001)&(x>-.14)&(x<-.07)
    return area&(np.indices(area.shape).sum(axis=0)%2==0)

def test_control(core):
    k=intrinsics(1)
    clear=scene(k,0.,0.,0.,[])[0]
    arr=clear.copy()
    arr[missing(k,CAL)]=0
    pre=core(arr,k,CAL)
    post=core(arr,k,CAL,boxes=True)
    assert pre.coverage_problem and post.state=='CLEAR', (pre,post)
    assert post.layer_check and post.layer_check[0][1] and post.layer_check[0][2]
    a=(arr,k,post)
    weak=clear.copy()
    weak[100:227,370:440]=0
    b=(weak,k,core(weak,k,CAL,boxes=True))
    assert b[-1].coverage_problem=='insufficient depth coverage of path'
    fb=feedback()
    fb.boxes=True
    for i in range(5):
        assert feed(fb,b if i==4 else a,i*.1,0.,0.,0.)==(0.,0.)
    assert fb.ctl.guard.state=='WAITING' and fb.ctl.guard.clear_frames==0
    for i in range(5,22):
        speed,yaw=feed(fb,a,i*.1,0.,0.,0.)
        if i<=12: assert not speed and not yaw
    assert speed>0 and fb.ctl.guard.state=='FORWARD'
    assert feed(fb,b,2.2,0.,0.,0.)==(0.,0.)
    assert fb.ctl.guard.state=='STOPPED'
    assert feed(fb,a,2.3,0.,0.,0.)==(0.,0.)
    for scenario in ('missing','stale','allweak','default','obstacle'):
        fb=feedback()
        fb.boxes=scenario!='default'
        if scenario=='missing':
            z=np.zeros_like(arr)
            bad=(z,k,core(z,k,CAL,boxes=True))
        elif scenario=='default':
            bad=(arr,k,pre)
        elif scenario=='obstacle':
            z=scene(k,0.,0.,0.,[(.11,.85,.3,.2,.35)])[0]
            z[100:227,370:440]=0
            bad=(z,k,core(z,k,CAL,boxes=True))
            assert bad[-1].forward_m is not None
        else:bad=b
        for i in range(105 if scenario=='allweak' else 2):
            assert feed(fb,bad,i*.1 if scenario!='stale' else .1,0.,0.,0.)==(0.,0.)
        assert fb.ctl.guard.state=='STOPPED',scenario
    print('PASS pre-arm retry vs running stop, never restart, floor and stale data protection')

def test_detours(core,scale):
    import check_cruise
    def with_holes(mm,k,cal):
        mm[missing(k,cal)]=0
        return core(mm,k,cal,boxes=True)
    with patch.object(check_cruise,"assess_3d",with_holes):
        for side in (-1,1):
            objects=[(side*xx,*dims) for xx,*dims in check_cruise.TWO]
            fb,sides,gap,v,w=check_cruise.run_scene(objects,scale=scale)
            assert sides==[-side,side] and fb.nav.completed==2 and v==.1 and fb.nav.phase=='CRUISE'
        fb,sides,gap,v,w=check_cruise.run_scene([(0.,1.60,7.6,.1,.55)],distance=3.,scale=scale)
        assert not sides and v==w==0. and fb.ctl.guard.state=='STOPPED'

from corridor_geometry import _gate_quality
def screenshot():
    log=[]
    for g,data in [(1.,[[97,98,100,99,100,100,98,100],[85,89,99,97,96,96,89,84],[100,90,47,97,100,100,90,66]]),(.75,[[100]*8,[83,86,95,98,98,95,95,93],[100,100,69,91,99,99,68,63.9]]),(.5,[[100]*8,[95,95,97,100,100,99,95,99],[88,93,91,84,98,83,68.5,82]])]:
        seen=np.rint(np.array(data).flatten()*10).astype(int)
        total=np.full(24,1000)
        assert not _gate_quality(total,seen,g)
        assert _gate_quality(total,seen,g,log)
        print('gate',g,'column minimum',seen.reshape(3,8).mean(axis=0).min()/10,log[-1])
    return log

def test_matrix():
    # Screenshot percentages are pooled observations, not individual exposures.
    screenshot()
    total=np.full(24,100)
    for slot,value,ok in [(0,79,False),(8,79,True),(8,59,False),(16,40,True),(16,39,False)]:
        got=total.copy()
        got[slot]=value
        assert _gate_quality(total,got,1.,[]) is ok
        assert not _gate_quality(total,got,1.)
    got=total.copy()
    got[0]=80
    got[8]=80
    got[16]=79
    assert not _gate_quality(total,got,.75,[])
    total[0]=got[0]=0
    assert not _gate_quality(total,got,1.,[])
    assert not _gate_quality(total,got,.50,[])
    got[16]=80
    assert _gate_quality(total,got,.50,[])
    # Three separate worst columns from the second field report (pooled rates).
    for g,j,triple,prior in [(1.,0,(99,71,100),False),(.75,2,(100,73,100),False),
                             (.5,7,(96,91,75),True)]:
        t=np.full(24,100)
        s=t.copy()
        s[j::8]=triple
        memo=[]
        assert _gate_quality(t,s,g,memo)
        assert memo[0][1] is prior and memo[0][2]
        s[j]=79
        assert not _gate_quality(t,s,g,[])
    print('PASS field columns V1 vs V2, low support, no compensation across columns')

def test_geometry(core):
    k=intrinsics(1)
    for pos,side in ((-.12,'右'),(.12,'左')):
        raw=scene(k,0,0,0,[(pos,.88,.30,.22,.37)])[0]
        raw[missing(k,CAL)]=0
        old=core(raw,k,CAL)
        obs=core(raw,k,CAL,boxes=True)
        assert not compare(assess_3d(raw,k,CAL,boxes=True),obs)
        assert old.coverage_problem and obs.state=='DANGER' and not obs.coverage_problem
        assert obs.nearest_mm==old.nearest_mm
        assert np.array_equal(obs.obstacle_mask,old.obstacle_mask)
        assert '候选'+side+'绕' in candidate(raw,k,obs,(CAL,.274,.45))
    blank=scene(k,0,0,0,[])[0]
    for v,rect in ((0,np.s_[110:128,397:413]),(65535,np.s_[310:355,385:465])):
        raw=blank.copy()
        raw[rect]=v
        r=core(raw,k,CAL,boxes=True)
        assert r.state=='UNKNOWN' and r.coverage_problem,(v,r.state,r.coverage_problem)
        assert not compare(assess_3d(raw,k,CAL,boxes=True),r)
    print('PASS upper dense hole, floor loss, visible obstacle, left and right selection')

def main(core):
    test_matrix()
    test_geometry(core)
    test_control(core)
    test_detours(core,1 if '--full' in sys.argv else 4)
    print('PASS static boxes. Tests used synthetic data only.')

if __name__=='__main__':
    main(assess_3d)
