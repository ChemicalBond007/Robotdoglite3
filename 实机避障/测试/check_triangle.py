"""Offline checks of depth, odometry, and the triangle planner. No ROS or motion."""
import csv
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'程序'))
import check_cruise as c
from cruise_probe import candidate
from triangle_detour import TriangleMission, wrapped
from corridor_geometry import assess_3d


def feedback():
    nav=TriangleMission(c.CAL,.45,c.PIVOT)
    fb=c.CruiseFeedback(c.LabControl(nav,0.),("odom","base_link"),())
    fb.boxes=True
    return fb


def confirmed(fb, sides, expected):
    assert sides==expected and fb.nav.completed==len(sides)
    assert fb.nav.phase=="CRUISE" and fb.ctl.guard.state=="FORWARD"
    assert abs(fb.nav.x)<.04 and abs(fb.nav.heading)<1.5
    phases={row[9] for row in fb.ctl.rows}
    assert phases=={"CRUISE","BRAKE","LOOK_OUT","OUT","LOOK_IN","MERGE","RESTORE"},phases
    turns=list(fb.nav.turns)
    assert len(turns)==3*len(sides)
    for i,s in enumerate(sides):
        a,b,d=turns[i*3:i*3+3]
        assert all(t[0]==i+1 and abs(t[5]-wrapped(t[4]-t[3]))<1e-7 for t in (a,b,d))
        assert a[5]*s>0 and b[5]*s<0 and d[5]*s>0
        assert abs(b[6]+a[6])<=1.21 and abs(d[6])<=1.21 and abs(d[7])<=.04
    with TemporaryDirectory() as tmp:
        fb.nav.save_turns(Path(tmp))
        with (Path(tmp)/'turns.csv').open(encoding='utf-8-sig',newline='') as f:
            assert len(list(csv.DictReader(f)))==3*len(sides)


def test():
    def boxes(mm,k,cal):
        return assess_3d(mm,k,cal,boxes=True)
    with patch.object(c,'feedback',feedback),patch.object(c,'assess_3d',boxes):
        for sign in (1,-1):
            obs=c.scene(c.intrinsics(1),0.,0.,0.,[(sign*.12,.93,.30,.24,.33)])
            print(candidate(*obs,(c.CAL,c.PIVOT,.45),True))
            assert ("左" if sign==1 else "右") in candidate(*obs,(c.CAL,c.PIVOT,.45),True)
            objects=[(sign*x,*args) for x,*args in c.TWO]
            f,s,_,v,w=c.run_scene(objects,dt=.125)
            confirmed(f,s,[-sign,sign])
            assert v>0
        for width in (.32,.48):
            f,s,_,v,w=c.run_scene([(0.,1.54,width,.40,.35)],4.35,dt=.14)
            assert len(s)==1 and v>0
            confirmed(f,s,s)
        for blocked in ([(0.,1.60,7.6,.1,.55)],[(0.,.17,.31,.35,.42)]):
            f,s,_,v,w=c.run_scene(blocked,3.,dt=.125)
            assert f.ctl.guard.state=="STOPPED" and not s and not (v or w)
        # Long object extends into the return. It is not safe to fall back
        # to driving the second diagonal when a new angle reveals a wall.
        f,s,_,v,w=c.run_scene([(0.,1.60,.38,2.50,.36)],4.5,dt=.125)
        assert f.ctl.guard.state=="STOPPED" and not f.nav.completed and not (v or w)
        if '--full' in sys.argv:
            f,s,_,v,w=c.run_scene([(.10,1.60,.30,.24,.33)],4.4,scale=1,dt=.14)
            confirmed(f,s,[-1])
            assert v>0
    print('PASS triangle detours, measured turns, blocked exit, no route, near start')


if __name__=='__main__':
    test()
