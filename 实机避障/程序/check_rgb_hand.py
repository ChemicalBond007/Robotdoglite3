"""Offline RGB control tests. No camera, ROS or robot."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import math
import numpy as np
from check_lab import sample, example_calibration, synthetic_scene, assess_3d, LabMission, LabControl
from check_hand import rejects
from rgb_hand import LocalHand, Feed, ZERO, classify, image
from rgb_posture import Toggle

def run():
    msg=NS(height=1,width=2,step=8,data=bytes([1,2,3,4,5,6,7,8]),header=NS(frame_id='color'),encoding='bgr8')
    assert image(msg).tolist()==[[[6,5,4],[3,2,1]]]
    p=np.zeros((21,2))
    p[9,1]=-50
    p[4,1]=40
    model=NS(read=lambda rgb:('unknown',[p]))
    assert classify(model,None)=='down'
    for mode,sign in [('sit','down'),('stand','start')]:
        toggle=Toggle(mode)
        assert not toggle.tick(sign,0.)
        for t in (1.,1.7):
            assert not toggle.tick('none',t)
        assert not toggle.tick('start' if mode=='sit' else 'down',1.8)
        assert not toggle.tick(sign,2.)
        assert toggle.tick(sign,3.21)
        assert not toggle.tick(sign,5.)
        rejects(lambda:Toggle(mode).tick('stop',1.))
    k,cal=example_calibration()
    d=synthetic_scene(k,cal)
    clear=d,k,assess_3d(d,k,cal)
    def begin(sign):
        ctl=LabControl(LabMission(cal,.45,.27,'step'),0.,True)
        hand=LocalHand(NS(drain=lambda:True),True)
        hand.started=0.
        for i in range(40):
            t=i/10
            sample(ctl,clear,t)
            hand.feed.sign='none' if t<1.8 else 'start' if t<2.5 else sign
            cmd=hand.poll(t,ctl)
            if cmd!=ZERO:
                return ctl,hand,t,cmd
        raise AssertionError('not armed')
    for sign,direction in [('left',-1),('right',1)]:
        ctl,hand,t,cmd=begin(sign)
        assert math.isclose(cmd[1],-direction*math.radians(15))
        for i in range(1,24):
            a=1.5*i if i<=16 else 24+(i-16)*.86
            sample(ctl,clear,t+.1*i,yaw=direction*a)
            v=hand.poll(t+.1*i,ctl)
            if a<30:
                assert v[1]*direction<0
            else:
                assert v==ZERO
        assert hand.gate.phase=='REST' and hand.poll(t+2.4,ctl)==ZERO
    for sign in ('stop','cancel','none','unknown','left','multi','down'):
        ctl,hand,t,cmd=begin('forward')
        assert cmd==(.10,0.)
        hand.feed.sign=sign
        assert hand.poll(t+.04,ctl)==ZERO
        hand.feed.sign='forward'
        assert hand.poll(t+.1,ctl)==ZERO
    feed=Feed()
    feed.worker=NS(is_alive=lambda:True)
    feed.t=1.
    queue=[(1.1,'stop'),(1.15,'forward')]
    feed.pipe=NS(poll=lambda:bool(queue),recv=lambda:queue.pop(0))
    with patch('time.monotonic',return_value=1.16):
        assert feed.drain() and feed.sign=='stop'
    with patch('time.monotonic',return_value=1.5):
        rejects(feed.drain)

if __name__=='__main__':
    with patch('builtins.print'):
        run()
    print('PASS: RGB mirroring, both 30 degree turns, release, stop, stale input, posture single-shot')
