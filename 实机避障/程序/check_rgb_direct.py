"""Camera and hand-control checks without devices, ROS, network, or motor publishers."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import tempfile
from pathlib import Path
import time
import sys
import numpy as np

from rgb_camera import CameraFeed, capture_time, depth_data
from rgb_direct import TurnHand, survey, main
from check_corridor import example_calibration, synthetic_scene
from corridor_geometry import assess_3d
from lab_mission import LabMission
from lab_run import turn_clear
from check_hand import rejects
from hand_motion import ZERO

rs=NS(timestamp_domain=NS(system_time=1,global_time=2),distortion=NS(none=0))

def frame(data,stamp):
    h,w=data.shape[:2]
    k=NS(width=w,height=h,fx=200.,fy=200.,ppx=159.,ppy=119.,model=0)
    return NS(get_frame_timestamp_domain=lambda:2,get_timestamp=lambda:stamp,get_data=lambda:data,
              profile=NS(as_video_stream_profile=lambda:NS(get_intrinsics=lambda:k)))

class FakePipeline:
    def __init__(self):
        self.rgb=np.zeros((480,640,3),np.uint8)
        self.rgb[:,0,0]=255
        k,cal=example_calibration()
        self.depth=synthetic_scene(k,cal)
    def wait_for_frames(self,timeout):
        time.sleep(.025)
        ts=time.time_ns()/1e6-10
        return NS(get_color_frame=lambda:frame(self.rgb,ts),get_depth_frame=lambda:frame(self.depth,ts-2))

class TestFeed(CameraFeed):
    def read_loop(self):
        self.capture(FakePipeline(),rs,.001)

def run():
    k,cal=example_calibration()
    f=frame(synthetic_scene(k,cal),1000.)
    assert capture_time(f,rs,1010000000,1.)==(1000000000,.99)
    rejects(lambda:capture_time(f,rs,1400000000,1.4))
    rejects(lambda:capture_time(f,rs,700000000,.7))
    rejects(lambda:depth_data(f,rs,.01))
    assert depth_data(f,rs,.001)[0]==k
    f.get_frame_timestamp_domain=lambda:0
    rejects(lambda:capture_time(f,rs,1000000000,1.))
    nav=LabMission(cal,.45,.27,'step')
    box=synthetic_scene(k,cal,[((-.08,.75,0.),(.08,.90,.35))])
    result=assess_3d(box,k,cal)
    assert result.state=='DANGER' and turn_clear(nav,box,k,result)
    # A new nearby return vetoes the turn even outside the forward planner's path.
    box[77:90,157:165]=270
    assert not turn_clear(nav,box,k,result)
    hand=TurnHand(None,False)
    for t,sign in [(0.,'none'),(.4,'none'),(.5,'start'),(1.2,'start'),(1.4,'forward'),(2.,'forward')]:
        hand.sign=sign
        assert hand.advance(t,None)[0]==ZERO
    assert not hand.gate.action
    def classify(_,rgb):
        assert rgb.flags.c_contiguous and rgb[0,-1,0]==255
        return 'none'
    with TestFeed(None,classify) as feed:
        survey(feed,.4)
        feed.assess=assess_3d
        def fail(msg):
            raise AssertionError(msg)
        view=feed.depth_stream(None,cal,fail)
        try:
            deadline=time.monotonic()+1
            while time.monotonic()<deadline:
                out=view.poll()
                if out is not None:
                    assert out[3]==k and out[4].state=='CLEAR'
                    break
                time.sleep(.005)
            else:
                raise AssertionError('no depth')
        finally:
            view.close()
        feed.error='test loss'
        rejects(feed.drain)
    with tempfile.TemporaryDirectory() as folder,patch.object(Path,'home',return_value=Path(folder)),patch('rgb_direct.load_detector') as model:
        for action in ('walk','turn'):
            with patch.object(sys,'argv',['rgb_direct.py',action]):
                rejects(main)
                model.assert_not_called()
    print('PASS: direct frames, age, units, mirrored RGB, depth guard, turn-only interlock, missing config')

if __name__=='__main__':
    run()
