"""X11 preview in an isolated Qt process. A slow display can only drop frames."""
import json
import multiprocessing as mp
import os
import threading
import time
import numpy as np
from hand_motion import TIMEOUT

WIDTH,HEIGHT=640,480
META=4096
SIGNS={'start':'THUMB UP','down':'THUMB DOWN','stop':'OPEN PALM','cancel':'FIST',
       'forward':'INDEX UP','left':'INDEX LEFT','right':'INDEX RIGHT',
       'none':'NO HAND','multi':'MULTIPLE HANDS','unknown':'UNKNOWN'}
CHAINS=((0,1,2,3,4),(0,5,6,7,8),(5,9,10,11,12),(9,13,14,15,16),
        (13,17,18,19,20),(0,17))
HINTS={'VIEW':'Terminal: TEST POINT / POINT / GO','CONNECT':'Connecting to the base',
       'CHECK':'Preview only. Check app and terminal',
       'REST':'Move hand out of view to begin','WAIT':'Thumb up first for 0.8 s',
       'POINT':'Point up, left or right for 2 s',
       'ARMED':'Point up, left or right for 0.8 s','MOVE':'Hand can drop. Palm or fist to stop',
       'DONE':'Target reached. Lower hand to reset','STOPPED':'Stopped. Lower hand to reset',
       'EXPIRED':'Timed out. Lower hand to reset','LIMIT':'Time limit. Check position',
       'HOLD':'Signal lost. Lower hand to reset','SIT':'Wait for terminal, then thumb down',
       'STAND':'Wait for terminal, then thumb up'}
TARGETS={'THUMB':'GET READY','UP':'FORWARD 20 cm','LEFT':'LEFT 30 deg','RIGHT':'RIGHT 30 deg'}

def draw(C,G,rgb,meta,now):
    age=now-meta['t']
    lost=age>.75
    slow=now-meta['done']>=TIMEOUT or meta['sign']=='pending'
    phase=meta['phase']
    label='PREVIEW ONLY' if phase=='VIEW' else phase
    countdown=None
    if phase.endswith('%'):
        label,target,seconds,pct=phase.rsplit(' ',3)
        if not slow and not lost:
            countdown=TARGETS[target],seconds[:-1]+' s',int(pct[:-1])
    hint=label[5:] if label.startswith('TEST ') else label
    state=hint.split()[0]
    help_text=HINTS.get(state,'Esc to exit')
    if state=='WAIT' and meta['sign'] in ('left','right','forward'):
        label+='  THUMB FIRST'
        help_text='GO needs thumb up before pointing'
    if state=='POINT' and meta['sign'] in ('stop','cancel'):
        help_text='Ready. Point to start a new timer'
    sign='NO VIDEO' if lost else 'DELAYED' if slow else SIGNS.get(meta['sign'],'UNKNOWN')
    canvas=G.QPixmap(512,458)
    canvas.fill(G.QColor('#0b1823'))
    p=G.QPainter(canvas)
    try:
        p.setRenderHint(G.QPainter.Antialiasing)
        if not lost:
            q=G.QImage(rgb.data,WIDTH,HEIGHT,WIDTH*3,G.QImage.Format_RGB888)
            p.drawImage(C.QRect(0,36,512,384),q)
            if not slow:
                for hand in meta['hands']:
                    pts=[C.QPoint(round(x*.8),36+round(y*.8)) for x,y in hand]
                    if len(pts)!=21:
                        continue
                    for colour,width in (('#0c252c',5),('#4fffc2',2)):
                        p.setPen(G.QPen(G.QColor(colour),width))
                        for chain in CHAINS:
                            for i,j in zip(chain,chain[1:]):
                                p.drawLine(pts[i],pts[j])
                    p.setPen(G.QPen(G.QColor('#ffcb51'),5))
                    for point in pts:
                        p.drawPoint(point)
        else:
            p.setPen(G.QColor('#ffd271'))
            p.drawText(C.QRect(0,36,512,384),C.Qt.AlignCenter,'Waiting for fresh colour frames')
        p.setFont(G.QFont('Sans Serif',11,G.QFont.Bold))
        p.setPen(G.QColor('#ffca6a' if slow else '#5bf8c4'))
        p.drawText(12,24,sign)
        p.setPen(G.QColor('#f5f8fd' if phase=='VIEW' else '#ffc46d'))
        p.drawText(C.QRect(216,0,284,36),C.Qt.AlignRight|C.Qt.AlignVCenter,label)
        if countdown:
            target,seconds,pct=countdown
            p.fillRect(0,354,512,66,G.QColor(4,18,29,225))
            p.setFont(G.QFont('Sans Serif',15,G.QFont.Bold))
            p.setPen(G.QColor('#f1f7ff'))
            p.drawText(C.QRect(14,355,326,57),C.Qt.AlignLeft|C.Qt.AlignVCenter,target)
            p.setFont(G.QFont('Sans Serif',25,G.QFont.Bold))
            p.setPen(G.QColor('#ffd170'))
            p.drawText(C.QRect(334,355,164,57),C.Qt.AlignRight|C.Qt.AlignVCenter,seconds)
            p.fillRect(0,413,512,7,G.QColor('#294558'))
            p.fillRect(0,413,round(512*pct/100),7,G.QColor('#60efc7'))
            help_text='Hold steady. Lower hand to cancel'
        p.setFont(G.QFont('Sans Serif',10))
        p.setPen(G.QColor('#e1eef7'))
        p.drawText(12,444,help_text)
        p.setPen(G.QColor('#a3bdcb'))
        p.drawText(C.QRect(320,420,180,38),C.Qt.AlignVCenter|C.Qt.AlignRight,
                   '%.1f fps   %d ms'%(meta['fps'],meta['ms']))
    finally:
        p.end()
    return canvas

def qt_main(shared,mutex,active,heartbeat):
    os.environ['QT_X11_NO_MITSHM']='1'
    from PyQt5 import QtCore as C,QtGui as G,QtWidgets as W
    app=W.QApplication([])
    win=W.QLabel('Starting colour camera ...')
    win.setWindowTitle('Lite3   |   RGB gestures   |   Esc to exit')
    win.setAlignment(C.Qt.AlignCenter)
    win.setFixedSize(512,458)
    win.setStyleSheet('background:#0b1823;color:#a4f5dc;font-size:16px')
    esc=W.QShortcut(G.QKeySequence('Esc'),win)
    esc.activated.connect(win.close)
    data=np.frombuffer(shared,dtype=np.uint8)
    previous=None
    def refresh():
        nonlocal previous
        heartbeat.value=time.monotonic()
        if not active.value:
            win.close()
            return
        if not mutex.acquire(False):
            return
        try:
            if not data[0]:
                return
            meta=json.loads(data[:META].tobytes().split(b'\0',1)[0])
            key=(meta['t'],meta['phase'],meta['sign'],time.monotonic()-meta['done']>=TIMEOUT,time.monotonic()-meta['t']>.75)
            if key==previous:
                return
            previous=key
            rgb=data[META:].reshape(HEIGHT,WIDTH,3).copy()
        finally:
            mutex.release()
        win.setPixmap(draw(C,G,rgb,meta,time.monotonic()))
    timer=C.QTimer()
    timer.timeout.connect(refresh)
    timer.start(90)
    win.show()
    app.exec_()
    active.value=0

class Preview:
    def __enter__(self):
        if not os.getenv('DISPLAY'):
            raise RuntimeError('窗口 3 没有图形转发。请用 ssh -X lite3 登录。')
        ctx=mp.get_context('spawn')
        self.shared=ctx.RawArray('B',META+WIDTH*HEIGHT*3)
        self.buffer=np.frombuffer(self.shared,dtype=np.uint8)
        self.active=ctx.RawValue('b',1)
        self.heartbeat=ctx.RawValue('d',0.)
        self.mutex=ctx.Lock()
        self.process=ctx.Process(target=qt_main,args=(self.shared,self.mutex,self.active,self.heartbeat),daemon=True)
        self.process.start()
        self.phase='VIEW'
        self.thread=None
        return self

    def attach(self,feed):
        self.feed=feed
        feed.view=self
        self.thread=threading.Thread(target=self.send,daemon=True)
        self.thread.start()

    def send(self):
        last=None
        try:
            while self.active.value:
                sample=self.feed.picture
                raw=self.feed.latest
                if raw and (sample is None or time.monotonic()-sample[6]>=TIMEOUT
                            or sample[6]-sample[0]>=TIMEOUT or time.monotonic()-raw[0]>=TIMEOUT):
                    sample=(*raw,'pending',(),self.feed.ms,self.feed.fps,raw[0])
                if sample and (sample[0],self.phase,sample[2])!=last:
                    t,rgb,sign,hands,ms,fps,done=sample
                    phase=self.phase
                    msg=json.dumps(dict(t=t,done=done,sign=sign,phase=phase,ms=round(ms),fps=fps,
                        hands=[np.rint(points).astype(int).tolist() for points in hands[:2]])).encode('ascii')+b'\0'
                    if len(msg)<META and self.mutex.acquire(False):
                        try:
                            self.buffer[:len(msg)]=np.frombuffer(msg,dtype=np.uint8)
                            self.buffer[META:]=rgb.reshape(-1)
                            last=t,phase,sign
                        finally:
                            self.mutex.release()
                time.sleep(.055)
        except Exception:
            self.active.value=0

    def check(self):
        if not self.active.value or not self.process.is_alive():
            raise RuntimeError('预览已关闭或 X11 连接中断')
        if self.heartbeat.value and time.monotonic()-self.heartbeat.value>2.:
            raise RuntimeError('预览窗口失去响应')

    def __exit__(self,*_):
        self.active.value=0
        if self.thread:
            self.thread.join(.2)
        self.process.join(1.)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(.5)
