"""Read-only D435i RGB preview. Build with build.py for the perception host."""
import os
import sys
import time
import signal
import platform

labels = {'start':('THUMB UP','竖拇指'), 'stop':('OPEN PALM','张掌'),
          'cancel':('FIST','握拳'), 'forward':('INDEX UP','食指向上'),
          'left':('INDEX LEFT','食指向左'), 'right':('INDEX RIGHT','食指向右'),
          'none':('NO HAND','未举手'), 'unknown':('UNKNOWN','未确认'),
          'multi':('MULTIPLE HANDS','多只手')}

def run(model,rs,np,C,G,W):
    if not os.getenv('DISPLAY'):
        sys.exit('当前窗口无图形转发，请用 ssh -X 登录感知主机。')
    app = W.QApplication([])
    win = W.QLabel('Starting D435i RGB...')
    win.setWindowTitle('Lite3   /   RGB gestures   /   VIEW ONLY')
    win.setFixedSize(640,528)
    win.setAlignment(C.Qt.AlignCenter)
    win.setStyleSheet('background:#0b1624;color:#a6eada;font-size:18px')
    shortcut = W.QShortcut(G.QKeySequence('Esc'),win)
    shortcut.activated.connect(win.close)
    signal.signal(signal.SIGINT,lambda *_:win.close())
    pipe,cfg = rs.pipeline(),rs.config()
    cfg.enable_stream(rs.stream.color,640,480,rs.format.rgb8,30)
    pipe.start(cfg)
    try:
        win.show()
        print('彩色手势只读预览。镜像左右，单手入镜，无需录入。Esc 退出。',flush=True)
        start = last = time.monotonic()
        due = count = 0
        prev = frame_id = None
        fps = 0.
        while win.isVisible():
            app.processEvents()
            if not win.isVisible():
                break
            frames = pipe.poll_for_frames()
            f = frames.get_color_frame() if frames else None
            now = time.monotonic()
            if not f or f.get_frame_number()==frame_id:
                if now-last>1. and prev!='lost':
                    win.setText('No new RGB frames   /   NO MOTION')
                    print('彩色帧中断，已清除显示。',flush=True)
                    prev = 'lost'
                time.sleep(.005)
                continue
            frame_id,last = f.get_frame_number(),now
            rgb = np.ascontiguousarray(np.asanyarray(f.get_data())[:,::-1])
            sign,hands = model.read(rgb)
            count += 1
            end = time.monotonic()
            if end-start>=1.:
                fps = count/(end-start)
                count,start = 0,end
            if sign!=prev:
                print(time.strftime('%H:%M:%S'),labels[sign][1],flush=True)
                prev = sign
            if end<due:
                continue
            due = end+.10
            img = G.QImage(rgb.data,640,480,rgb.strides[0],G.QImage.Format_RGB888)
            canvas = G.QPixmap(640,528)
            canvas.fill(G.QColor('#0b1624'))
            p = G.QPainter(canvas)
            p.drawImage(0,0,img)
            for hand in hands:
                pts = [C.QPoint(round(x),round(y)) for x,y in hand]
                p.setPen(G.QPen(G.QColor('#45fdba'),3))
                for chain in CHAINS:
                    for i,j in zip(chain,chain[1:]):
                        p.drawLine(pts[i],pts[j])
                p.setPen(G.QPen(G.QColor('#ffca53'),5))
                for pt in pts:
                    p.drawPoint(pt)
            p.setFont(G.QFont('Sans Serif',12,G.QFont.Bold))
            p.setPen(G.QColor('#6bf4c9'))
            p.drawText(14,511,labels[sign][0])
            p.setPen(G.QColor('#e4edff'))
            p.drawText(255,511,'RGB   /   %.1f fps   /   NO MOTION'%fps)
            p.end()
            win.setPixmap(canvas)
    finally:
        pipe.stop()

def main():
    print(platform.machine(),sys.version.split()[0],flush=True)
    if sys.argv[1:] not in (['--check'],['--preview']):
        sys.exit('Use --check or --preview')
    os.environ['QT_X11_NO_MITSHM']='1'
    qt = {k:os.getenv(k) for k in ('QT_QPA_PLATFORM_PLUGIN_PATH','QT_QPA_FONTDIR')}
    import numpy as np
    model = Detector()
    blank = np.zeros((480,640,3),dtype=np.uint8)
    if model.read(blank)[0]!='none':
        sys.exit('Blank frame test failed')
    model.pose.run(None,{'input_1':np.zeros((1,224,224,3),dtype=np.float32)})
    print('RGB_MODEL_OK  /  两个模型已运行，尚未打开相机。',flush=True)
    if sys.argv[1:] == ['--check']:
        return
    for k,v in qt.items():
        if v is None:
            os.environ.pop(k,None)
        else:
            os.environ[k]=v
    import pyrealsense2 as rs
    from PyQt5 import QtCore as C,QtGui as G,QtWidgets as W
    run(model,rs,np,C,G,W)

if __name__=='__main__':
    main()
