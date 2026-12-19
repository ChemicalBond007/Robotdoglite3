import time,signal
from pathlib import Path
from functools import partial
from collections import deque
import numpy as np
from corridor_geometry import Calibration,_rays
from lab_setup import load_settings,CAL_FILE,BODY_FILE
from horizon_distance import CalibratedDepthStream,stamp_ns
from depth_fast import prepare
from cone_detour import cone_axis
from local_detour import LocalDetour

if any(Path(p).exists() for p in (CAL_FILE,BODY_FILE)):
    cal,front,radius=load_settings(Path.cwd())
    mode='LOCAL CONFIG'
else:
    cal,front,radius=Calibration(.4168,-.04,0.,19.49,0.,.69,.44,.06),.274,.45
    mode='PREVIEW ONLY'
turn=LocalDetour(cal,radius,front).turn_margin
print('只读显示，保持禁动。与 coneprobe 同一标定和一米通道。',mode)
print('红色为一米通道或转身范围内高至少 10 cm 的点。橙黄为检查范围内缺深度。青色为较远的高点。')
print('白色十字标最近红点。黑色为检查范围外无效深度。黄色缺口不会判作畅通。Esc 退出。')

def paint(raw,k,result):
    # Render invalid samples separately. No filling, filtering or resizing of sensor input.
    bad=(raw==0)|(raw==65535)
    gray=np.uint8(np.clip(248.-raw.astype(np.float32)*.077,28.,246.))
    rgb=np.repeat(gray[:,:,None],3,axis=2)
    rgb[bad]=0
    rgb[result.coverage_mask & bad]=(255,176,15)
    msg='NO FLOOR'
    tip=''
    hit=None
    plane=result.ground_plane
    if plane is not None:
        rr,rf,ru=_rays(k,cal)
        d=raw.astype(np.float32)*.001
        x=cal.camera_right_m+rr*d
        y=cal.camera_forward_m+rf*d
        h=plane.height_above(x,y,cal.camera_height_m+ru*d)
        high=(~bad)&(h>=.1-1.e-7)&(y>0)
        pivot=high & (x*x+(y+front)**2<turn**2)
        red=result.obstacle_mask|pivot
        far=high & (y>1.) & (y<2.5) & (np.abs(x)<.55)
        rgb[far]=(8,172,204)
        inside=result.corridor_mask & ~bad
        rgb[inside]=rgb[inside]//2+np.array([0,80,73],dtype=np.uint8)
        rgb[red]=(255,25,47)
        n=int(red.sum())
        msg='RED %d px'%n
        if n:
            v,u=np.unravel_index(np.argmin(np.where(red,y,np.inf)),raw.shape)
            sl=np.s_[max(0,v-5):v+6,max(0,u-5):u+6]
            support=int((np.abs(d[sl]-d[v,u])<=.03).sum())
            msg+='   F %.0f   R %+.0f   H %.0f cm   support %d'%(100*y[v,u],100*x[v,u],100*h[v,u],support)
            hit=(int(u),int(v))
            tip='近点像素 (%d,%d)，原始深度 %d mm，11×11 内同深度 %d 点。'%(u,v,raw[v,u],support)
            for off in (-1,0,1):
                rgb[max(v-12,0):v+13,max(u+off,0)]=(255,255,255)
                rgb[max(v+off,0),max(u-12,0):u+13]=(255,255,255)
            rgb[max(v-2,0):v+3,max(u-2,0):u+3]=(255,25,47)
        # Independent display-only peak. A nearer hit is never replaced for control.
        body=(high & (h<=.34)&(np.abs(x)<cal.half_width_m)&(y<2.4))
        hist=np.bincount(np.int32(y[body]*25),minlength=62)
        peak=int(np.argmax(hist))
        if hist[peak]>80:
            fit=cone_axis(raw,k,plane,cal,peak/25.)
            tip+=' 成片高点约 %d cm，%d 像素。'%(peak*4,hist[peak])
            if fit is not None:
                tip+=' 单独拟合锥心前 %.1f 右 %+.1f cm。'%(100*fit[1],100*fit[0])
        if result.layer_check:
            weak=['%dcm/%s'%(gate,','.join(str(i) for i in cols)) for gate,old,ok,cols in result.layer_check if not ok]
            if weak:
                tip+=' 覆盖不足（距离/从左第几列） '+' '.join(weak)
    missing=100*np.count_nonzero(result.coverage_mask & bad)/max(1,int(result.coverage_mask.sum()))
    state=result.coverage_problem or result.state
    return rgb,msg,tip,hit,missing,state

def main():
    import rclpy
    from PyQt5 import QtCore as C,QtGui as G,QtWidgets as W
    engine=prepare()
    app=W.QApplication([])
    win=W.QWidget()
    win.setWindowTitle('Lite3  |  1 m depth  |  read only')
    win.setStyleSheet('background:#0e1b25;color:#edf5f7;font:14px monospace')
    box=W.QVBoxLayout(win)
    title=W.QLabel('Waiting for depth ...')
    image=W.QLabel()
    image.setFixedSize(848,480)
    image.setAlignment(C.Qt.AlignCenter)
    status=W.QLabel('NO MOTION')
    legend=W.QLabel('<b style="color:#ff5269">RED</b> 1 m path / pivot   &nbsp;  <b style="color:#ffc04a">AMBER</b> missing depth   &nbsp; <b style="color:#40d5eb">CYAN</b> 1-2.5 m   &nbsp; ESC exit')
    for w in (title,image,status,legend):
        box.addWidget(w)
    key=W.QShortcut(G.QKeySequence("Esc"),win)
    key.activated.connect(win.close)
    signal.signal(signal.SIGINT,lambda *_:win.close())
    win.show()
    rclpy.init(args=[])
    node=rclpy.create_node("lite3_cone_depth_display_only")
    errors=deque(maxlen=1)
    stream=None
    last=report=0.
    history=deque()
    seen=0
    hits=0
    try:
        stream=CalibratedDepthStream(node,cal,errors.append,assess=partial(engine,boxes=True))
        while win.isVisible() and rclpy.ok():
            app.processEvents()
            rclpy.spin_once(node,timeout_sec=.015)
            item=stream.poll()
            now=time.monotonic()
            if now-last>1.:
                title.setText('WAITING  /  '+(errors[-1] if errors else 'No recent depth'))
                image.clear()
                status.setText('NO CURRENT FRAME')
            if item is None:
                continue
            header,expires,raw,k,result=item
            seen+=1
            if result.forward_m is not None:
                hits+=1
                history.append((now,result.forward_m,result.right_m,result.height_m))
            while history and history[0][0]<1.5:
                history.popleft()
            if now-last<.28 and result.forward_m is None:
                continue
            if now-last<.16:
                continue
            rgb,msg,tip,hit,missing,state=paint(raw,k,result)
            h,w=rgb.shape[:2]
            view=G.QImage(rgb.data,w,h,rgb.strides[0],G.QImage.Format_RGB888).copy()
            if (w,h)!=(848,480):
                view=view.scaled(848,480,C.Qt.KeepAspectRatio)
            image.setPixmap(G.QPixmap.fromImage(view))
            age=(node.get_clock().now().nanoseconds-stamp_ns(header))*.000001
            title.setText('%s  |  %s  |  %.0f ms'%(mode,msg,age))
            text='%s   |  missing %.1f%%   |  hits %d/%d'%(state,missing,hits,seen)
            if history and hit is None:
                _,f,r,_=history[-1]
                text+='  |  last hit F%.0f R%+.0f cm'%(f*100,r*100)
            status.setText(text)
            if now>=report or (hit is not None and now>=report-.8):
                print(msg,'|',text,'|',tip,flush=True)
                report=now+1.3
            last=now
    finally:
        if stream is not None:
            stream.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__=='__main__':
    main()
