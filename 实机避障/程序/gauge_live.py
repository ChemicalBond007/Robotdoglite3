import os, time, sys, signal
if not os.environ.get('DISPLAY'):
    sys.exit('此窗口没有图形转发。请用 ssh -X lite3 登录。')
os.environ['QT_X11_NO_MITSHM'] = '1'
import numpy as np
import pyrealsense2 as rs
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from gauge_reader import read_gauges, report

app = W.QApplication([])
win = W.QLabel()
win.setWindowTitle('Lite3  |  D435i RGB v2  |  Esc to close')
win.setFixedSize(640, 532)
win.setAlignment(C.Qt.AlignCenter)
win.setStyleSheet('background:#0b1624;color:#a6eada;font-size:18px')
win.setText('Starting RGB camera ...')
win.show()
app.processEvents()
key = W.QShortcut(G.QKeySequence('Esc'), win)
key.activated.connect(win.close)
signal.signal(signal.SIGINT, lambda *args: app.quit())
style = {'偏低':('LOW','#ffd284'), '正常':('NORMAL','#61f1bd'),
         '偏高':('HIGH','#ff7979'), '无法确认':('UNCERTAIN','#eeeeee')}

def render(rgb, readings, number):
    h,w = rgb.shape[:2]
    image = G.QImage(rgb.data,w,h,rgb.strides[0],G.QImage.Format_RGB888).copy()
    canvas = G.QPixmap(640,532)
    canvas.fill(G.QColor('#0b1624'))
    pen = G.QPainter(canvas)
    pen.drawImage(0,0,image)
    pen.setFont(G.QFont('Sans Serif',11,G.QFont.Bold))
    for i,r in enumerate(readings,1):
        name,colour = style[r.state]
        l,t,x,y = map(int,r.box)
        pen.setPen(G.QPen(G.QColor(colour),3))
        pen.drawRect(l,t,x-l,y-t)
        if r.tip is not None:
            pen.drawLine(*map(int, r.centre + r.tip))
        bx,by = max(0,min(l,494)),max(0,t-25)
        pen.fillRect(bx,by,146,25,G.QColor('#0b1624'))
        pen.drawText(bx+6,by+18,'#%d  %s'%(i,name))
    pen.setPen(G.QColor('#61f1bd'))
    pen.drawText(14,512,'LITE3   /   RGB    #%s'%number)
    pen.setPen(G.QColor('#e1f2ff'))
    label = '    '.join('%d %s'%(i,style[r.state][0]) for i,r in enumerate(readings,1))
    if len(label)>40:
        label = '%d gauges   |   see terminal'%len(readings)
    pen.drawText(224,512,label or 'No gauge detected')
    pen.end()
    win.setPixmap(canvas)

pipe,cfg = rs.pipeline(),rs.config()
cfg.enable_stream(rs.stream.color,640,480,rs.format.rgb8,30)
started = False
last_id = last_result = None
last_print = 0
stale = False
def tick():
    global last_id,last_result,last_print,last_seen,stale
    try:
        frames = pipe.poll_for_frames()
        f = frames.get_color_frame() if frames else None
        now = time.monotonic()
        if not f or f.get_frame_number()==last_id:
            if now-last_seen>2 and not stale:
                print('超过 2 秒无新彩色帧，已清除旧读数。')
                win.setText('No new RGB frames  /  reading cleared')
                stale,last_result = True,None
            return
        last_seen,last_id,stale = now,f.get_frame_number(),False
        rgb = np.asanyarray(f.get_data()).copy()
        readings = read_gauges(rgb)
        render(rgb,readings,last_id)
        result = report(readings)
        if result!=last_result or now-last_print>=1:
            print(time.strftime('%H:%M:%S'),'彩色帧',last_id,'|',result)
            last_result,last_print = result,now
    except Exception as e:
        print('彩色预览中止',type(e).__name__,e)
        win.close()

try:
    pipe.start(cfg)
    started = True
    last_seen = time.monotonic()
    timer = C.QTimer()
    timer.timeout.connect(tick)
    timer.start(150)
    print('彩色读表 v2 已启动。请正对镜头，完整露出表圈。Esc 或关闭窗口退出。')
    app.exec_()
except RuntimeError as e:
    print('无法打开彩色相机。先确认自己启动的 ROS 相机已经停止。',e)
finally:
    if started:
        pipe.stop()
    print('彩色预览已退出')
