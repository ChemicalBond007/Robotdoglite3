"""Offscreen testing of the published PyQt view, without a camera, a ROS graph, or a robot."""
import base64
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

def camera_smoke(quick,path):
    """Simulate the real frame loop, waiting prompt, and exit. No ROS import."""
    class Pipeline:
        index=0
        stopped=False
        def start(self,config):
            assert config is cfg
        def wait_for_frames(self,ms):
            time.sleep(1./30.)
            self.index+=1
            stamp=time.time()*1000-6
            frame=NS(get_frame_number=lambda:self.index,get_timestamp=lambda:stamp,
                     get_frame_timestamp_domain=lambda:1,get_data=lambda:raw)
            return NS(get_color_frame=lambda:frame)
        def stop(self):
            self.stopped=True
    pipe=Pipeline()
    cfg=NS(enable_stream=lambda *a:None)
    fake=NS(pipeline=lambda:pipe,config=lambda:cfg,stream=NS(color=1),format=NS(rgb8=1),timestamp_domain=NS(hardware_clock=0))
    raw=np.zeros((480,640,3),np.uint8)
    real=os.environ.get('LITE3_TEST_ASSETS')
    if real:
        import cv2,shutil
        shutil.copyfile(Path(__file__).resolve().parents[1]/'彩色手势'/'lite3_rgb.pyz',path.parent/'lite3_rgb_873927c7.pyz')
        with patch.object(Path,'home',return_value=path.parent):
            model=quick['load_detector']()
        inp=cv2.imread(str(Path(real)/'pointing_up.jpg'))
        h,w=inp.shape[:2]
        scale=min(640/w,480/h)
        w,h=round(w*scale),round(h*scale)
        raw[:h,:w]=cv2.resize(inp,(w,h))[:,:,::-1]
    else:
        model=NS(cv=NS(setNumThreads=lambda n:None),read=lambda rgb:('none',[]))
    class Terminal:
        def isatty(self):
            return True
        def readline(self):
            time.sleep(.8)
            return 'Q\n'
    def check_menu(feed,view):
        answer=quick['choose'](feed,view)
        assert answer is None and not feed.failure
        assert feed.picture and feed.picture[2]==('forward' if real else 'none')
        check_menu.picture=feed.picture
        assert view.phase=='VIEW' and view.process.is_alive()
        assert 'rclpy' not in sys.modules
        return answer
    # Restoring all of sys.modules between spawn calls breaks the multiprocessing cache.
    assert 'pyrealsense2' not in sys.modules
    sys.modules['pyrealsense2']=fake
    try:
        with patch('sys.stdin',Terminal()),\
                patch.dict(quick['main'].__globals__,load_detector=lambda:model,choose=check_menu,\
                           select=NS(select=lambda *a:([1],[],[]))):
            quick['main']()
    finally:
        del sys.modules['pyrealsense2']
    assert pipe.stopped and pipe.index>10
    print('PASS: simulated camera, preview before prompt, inference, Q exit, no ROS')
    return check_menu.picture

def test():
    os.environ['QT_QPA_PLATFORM']='offscreen'
    os.environ['DISPLAY']=':test'
    source=(Path(__file__).resolve().parents[2]/'纯彩色手势_窗口3粘贴.txt').read_text(encoding='utf8')
    raw=base64.b64decode(source.split("b'''")[1].split("'''")[0])
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'check.pyz'
        path.write_bytes(raw)
        sys.path.insert(0,str(path))
        quick=runpy.run_path(str(path))
        real_picture=camera_smoke(quick,path)
        from live_view import Preview,draw,META
        from color_only import CameraFeed,StaleInput
        rgb=np.zeros((480,640,3),np.uint8)
        rgb[:]=[60,78,103]
        points=np.array([(302,395),(235,333),(186,296),(132,252),(89,201),
                         (220,204),(199,142),(187,100),(171,63),(294,190),(290,110),
                         (282,68),(273,22),(360,208),(366,144),(372,101),(381,66),
                         (419,242),(446,195),(459,165),(474,136)])
        with Preview() as view:
            feed=NS(ms=75,fps=11.,picture=None,latest=None)
            view.attach(feed)
            until=time.monotonic()+15.
            while not view.heartbeat.value and time.monotonic()<until:
                view.check()
                time.sleep(.03)
            assert view.heartbeat.value
            t=time.monotonic()
            feed.picture=t,rgb,'stop',[points],75,11.,t+.075
            before=view.heartbeat.value
            time.sleep(.26)
            view.check()
            assert view.heartbeat.value>before
            meta=json.loads(view.buffer[:META].tobytes().split(b'\0')[0])
            assert meta['sign']=='stop' and len(meta['hands'][0])==21
            assert np.array_equal(view.buffer[META:].reshape(rgb.shape),rgb)
            view.phase='WAIT'
            time.sleep(.18)
            assert json.loads(view.buffer[:META].tobytes().split(b'\0')[0])['phase']=='WAIT'
        assert not view.process.is_alive()
        print('PASS: Qt process, transfer, phase and close')
        from PyQt5 import QtCore as C,QtGui as G,QtWidgets as W
        app=W.QApplication([])
        # The Windows offscreen plugin can start with an empty font database.
        if os.name=='nt':
            for name in ('arial.ttf','arialbd.ttf'):
                G.QFontDatabase.addApplicationFont(str(Path(os.environ['WINDIR'])/'Fonts'/name))
            G.QFont.insertSubstitution('Sans Serif','Arial')
        for dt in (0,.5,1.):
            pm=draw(C,G,rgb,meta,meta['t']+dt)
            assert pm.width()==512 and pm.height()==458
            if dt==0 and len(sys.argv)>1:
                assert pm.save(sys.argv[1])
            img=pm.toImage()
            assert any(img.pixelColor(x,y).red()>80 for x in range(6,505,3) for y in range(5,30,2))
            assert any(img.pixelColor(x,y).red()>80 for x in range(6,505,3) for y in range(428,451,2))
        print('PASS: RGB, hand bones, delayed label and stale blanking')
        for phase in ('ARMED RIGHT 0.5s 43%','MOVE LEFT 10/30 deg','TEST MOVE RIGHT 29/30 deg',
                      'TEST WAIT THUMB 0.2s 84%','DONE','WAIT','CHECK MODE','TEST POINT LEFT 1.5s 25%'):
            pm=draw(C,G,rgb,dict(meta,phase=phase),meta['t']+.20)
            assert pm.width()==512
            if phase.endswith('%'):
                assert pm.toImage().pixelColor(15,416).green()>200
                stalled=draw(C,G,rgb,dict(meta,phase=phase),meta['t']+.50)
                assert stalled.toImage().pixelColor(15,416).green()<200
        from one_move import OneMove
        gate=OneMove(direct=True)
        pose=(0.,0.,0.)
        for i in range(4):
            gate.tick('none',i*.17,pose,i*.17)
        for i in range(7):
            gate.tick('forward',1.+i/6,pose,1.+i/6)
        assert gate.display(pose)=='POINT UP 1.0s 50%'
        t,frame,sign,hands,ms,fps,done=real_picture
        meta=dict(t=t,done=done,phase='TEST '+gate.display(pose),sign=sign,ms=ms,fps=fps,hands=hands)
        pm=draw(C,G,frame,meta,done+.02)
        img=pm.toImage()
        assert img.pixelColor(250,415).green()>200 and img.pixelColor(262,415).green()<200
        assert any(img.pixelColor(x,y).red()>230 for x in range(356,500) for y in range(370,399))
        if len(sys.argv)>1:
            assert pm.save(str(Path(sys.argv[1]).with_suffix('.timer.png')))
        print('PASS: visible 1.0 s countdown, 50% progress, stale timer suppression')
        feed=CameraFeed(None,None)
        feed.reader=feed.worker=NS(is_alive=lambda:True)
        feed.t,feed.done=10.,10.17
        feed.latest=10.30,rgb
        with patch('time.monotonic',return_value=10.33):
            assert not feed.drain()
            assert feed.healthy() and not feed.healthy(trigger=True)
        with patch('time.monotonic',return_value=10.48):
            try:
                feed.drain()
            except StaleInput:
                pass
            else:
                raise AssertionError('stale sign')
        feed.out.append((10.35,'forward',10.50))
        feed.latest=10.49,rgb
        with patch('time.monotonic',return_value=10.51):
            try:
                feed.drain()
            except StaleInput:
                pass
            else:
                raise AssertionError('gap')
        feed.out.append((10.51,'none',10.68))
        feed.latest=10.66,rgb
        with patch('time.monotonic',return_value=10.7):
            assert feed.drain() and feed.sign=='none'
        print('PASS: timeout, gap and resumed input')

if __name__=='__main__':
    test()
