"""Use the installed Lite3 colour model and local D435i frames. Defaults to read-only."""
import argparse
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

from rgb_camera import CameraFeed
from rgb_hand import LocalHand, NAMES, load_detector, classify
from lab_setup import CAL_FILE, BODY_FILE, load_settings

def find_config(selected):
    if selected:
        return Path(selected).expanduser().resolve()
    home=Path.home()
    dirs=[home/'lite3_stop20',home/'lite3_cruise',home/'lite3_lab']
    dirs+=list(home.glob('lite3_cruise_*'))+list(home.glob('lite3_stop20_*'))
    valid=[d for d in dirs if not d.is_symlink() and all((d/n).is_file() for n in (CAL_FILE,BODY_FILE))]
    if len(valid)==1:
        return valid[0]
    if valid:
        print('检测到多份标定，请使用 --config 选择本机实测目录。',*valid)
    else:
        print('未找到成对的 lab_calibration.json 与 lab_body.json，本次只检查取图。')
    return None

def survey(feed,seconds=5.):
    from floor_measure import measure,summarize
    feed.fresh()
    start=time.monotonic()
    total,processed=feed.total,feed.processed
    last=0
    levels=[]
    previous=None
    worst=0.
    while time.monotonic()-start<seconds:
        feed.check()
        item=feed.latest
        if item and item[2]!=last:
            last=item[2]
            if item[4] is not None and len(levels)<24:
                level=measure(item[5],item[4])
                if level is not None:
                    levels.append(level)
        if feed.drain():
            if feed.sign!=previous:
                print('只读识别',NAMES[feed.sign])
                previous=feed.sign
            worst=max(worst,time.monotonic()-feed.t)
        time.sleep(.01)
    pairs,outputs=feed.total-total,feed.processed-processed
    if not pairs or not outputs:
        raise ValueError('检查期间没有连续图像')
    print('DIRECT_OK  %.1f 秒 %d 组双流，完成 %d 次识别，推理中位 %.0f ms，结果最大帧龄 %.0f ms'%(
          time.monotonic()-start,pairs,outputs,np.median(list(feed.cost)),worst*1e3))
    print(summarize(levels))

class TurnHand(LocalHand):
    def advance(self,now,ctl):
        if self.sign=='forward':
            self.sign='stop'
        return super().advance(now,ctl)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',nargs='?',default='check',choices=('check','walk','turn','sit','stand','echo'))
    ap.add_argument('--config')
    options=ap.parse_args()
    mode=options.mode
    print('直读取图。没有启动绕障、自动巡航或 ROS 相机。')
    if mode in ('sit','stand','echo'):
        with CameraFeed(load_detector(),classify,False) as feed:
            if mode=='echo':
                from rgb_hand import inspect
                inspect(feed)
                return True
            from rgb_posture import posture
            return posture(mode,feed)
    folder=find_config(options.config)
    if mode!='check' and folder is None:
        raise ValueError('没有确认实机标定，不创建速度发布端。')
    with CameraFeed(load_detector(),classify) as feed:
        if mode=='check':
            print('5 秒只读采集，保持静止，前方留出平地。不需要依次做手势。')
            survey(feed)
        if folder is None:
            print('未进行运动预检，无速度发布。')
            return False
        settings=load_settings(folder)
        print('使用标定目录',folder,'请核对机器狗、安装和姿态。')
        print(settings[0],'转心至前缘 %.3f m，转身半径 %.3f m'%settings[1:])
        from depth_fast import prepare
        from lab_run import run
        feed.assess=prepare()
        args=SimpleNamespace(mode='hand',onboard_rgb=True,walk=False,seconds=8,
                             rgb_feed=feed,start_turn=False,odom_topic='/leg_odom2',
                             turn_only=mode=='turn')
        if args.turn_only:
            print('仅允许原地转向，不接受直行。确认侧后方及整个转身范围净空。')
        if not run(args,settings):
            return False
        if mode=='check':
            print('HAND_CHECK_OK  未发速度。')
            return True
        args.walk=True
        blocking=os.get_blocking(1)
        try:
            link=(TurnHand if args.turn_only else LocalHand)(feed,True)
            return run(args,settings,hands=link)
        finally:
            os.set_blocking(1,blocking)

if __name__=='__main__':
    try:
        sys.exit(0 if main() else 1)
    except (ImportError,KeyboardInterrupt,RuntimeError,ValueError,OSError,EOFError) as exc:
        sys.exit('直读结束。'+str(exc))
