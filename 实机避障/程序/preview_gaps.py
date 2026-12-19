import os, sys, signal, time
import math
import numpy as np
from corridor_geometry import Calibration,Intrinsics,_rays,assess_3d
from depth_filter_5m import read_depth_mm,display_gray
from horizon_distance import CalibratedDepthStream,stamp_ns,MAX_DEPTH_AGE
from local_detour import LocalDetour,Pose
from types import SimpleNamespace

cal=Calibration(.4168,-.04,0.,19.49,0.,.69,.44,.06)
front,radius=.274,.45
print("V4 只读快照，禁动。站姿 41.68 cm，俯仰 19.49 度，横滚 0.69 度。")
print("假设镜头在前缘后4 cm、侧偏与偏航为零、外廓44 cm、单侧余量6 cm、转心距前缘27.4 cm、半径45 cm。")
print("红色保留原始障碍，圈内红点阻止转身。黄褐色表示深度待核，未填补。")
print("GAP 为近处可见开口。黄线只量开口，参考宽度56厘米。PLAN 为候选路径。都不代表可走。")
print("左右按机身朝向，可见宽度为单帧估计，不控制底盘，不写标定。按 Esc 或 Ctrl+C 退出。")

def projected_openings(raw,k,plane,gate):
    # A ray counts only if a valid surface was seen beyond the gate and
    # the ray crossed the robot's height band, not the sky above the box.
    rr,rf,ru=_rays(k,cal)
    step=max(1,k.width//360)
    sub=np.s_[::step,::step]
    ray=rf[sub]
    s=(gate-cal.camera_forward_m)/np.maximum(ray,1.e-5)
    x=cal.camera_right_m+s*rr[sub]
    h=plane.height_above(x,gate,cal.camera_height_m+s*ru[sub])
    mask=(s>0)&(h>=.10)&(h<=.42)&(np.abs(x)<1.55)&(ray>0)
    obs=raw[sub]
    through=mask&(obs>0)&(obs<65535)&(cal.camera_forward_m+obs*.001*ray>gate+.08)
    bins=np.rint(x/.025).astype(np.int32)+64
    totals=np.bincount(bins[mask],minlength=129)
    seen=np.bincount(bins[through],minlength=129)
    return np.flatnonzero((seen>=3)&(seen>=totals*.10))-64



def side_windows(nav,gate):
    # A GAP is a visible cross-section only. Keep foreground occupied columns
    # even for a single return. Never bridge a missing ray or a measured hit.
    cell=nav.CELL
    cols=np.arange(-62,63)
    mask=(nav.oy>=gate-.12)&(nav.oy<=gate+.18)
    taken=np.isin(cols,np.rint(nav.ox[mask]/cell).astype(int))
    seen=np.isin(cols,nav.open_cols)
    visible=seen & ~taken
    close=(np.abs(nav.oy-gate)<=.5*cell)&(np.abs(nav.ox)<=cal.half_width_m+cell)
    if not close.any():
        return {}
    xs=nav.ox[close]
    target=float(xs[np.argmin(abs(xs))])
    widths={-1:0.,1:0.}
    spans={}
    edges=np.flatnonzero(np.diff(np.r_[False,visible,False].astype(np.int8)))
    for a,b in edges.reshape(-1,2):
        lo,hi=cols[a]*cell,cols[b-1]*cell
        mid=.5*(lo+hi)
        side=1 if mid>target else -1
        if abs(mid)>1.30 or hi<=lo:
            continue
        # The centre of an opening can be <30 cm off centre when a target
        # only clips the edge of the straight corridor.
        if (mid<0 and side>0) or (mid>0 and side<0):
            continue
        if hi-lo>widths[side]:
            widths[side]=hi-lo
            spans[side]=[(float(lo),gate),(float(hi),gate)]
    # Upper bound between observed obstacles, local to the forward corridor.
    # An image edge or absent measurement alone can never prove NO GAP.
    bounded={}
    for side in (-1,1):
        hits=np.flatnonzero(taken & ((cols*cell-target)*side>0))
        hits=hits[side*cols[hits]*cell>cal.half_width_m]
        if not len(hits):
            bounded[side]=False
            continue
        boundary=hits[0] if side>0 else hits[-1]
        between=np.flatnonzero(taken & ((cols*cell-target)*side>=-1.e-6)
                               & ((cols-cols[boundary])*side<=0))
        bounded[side]=len(between)>=2 and np.max(np.diff(cols[between]))*cell<2*cal.half_width_m
    return {s:(float(widths[s]),spans.get(s),bounded[s]) for s in (-1,1)}

def scene(raw,k):
    # Fit the floor on a smaller image. Keep ALL original pixels for obstacle tests.
    stride=2 if k.width>=640 else 1
    small=raw[::stride,::stride]
    ks=Intrinsics(small.shape[1],small.shape[0],k.fx/stride,k.fy/stride,k.cx/stride,k.cy/stride)
    result=assess_3d(small,ks,cal)
    gray=display_gray(small)
    rgb=np.repeat(gray[:,:,None],3,axis=2)
    inside=result.corridor_mask
    rgb[inside]=rgb[inside]//2+np.array([0,84,82],dtype=np.uint8)
    plane=result.ground_plane
    out=SimpleNamespace(rgb=rgb,status='HOLD',reason='地面未确认，请检查站姿和地面',near='',n=0,
                        close=None,obs=None,gate=None,paths=[],gaps=[],widths=None,missing=None,mode='FLOOR ?')
    if plane is None:
        return out
    missing=result.coverage_mask & ((small==0)|(small==65535))
    out.missing=100.0*missing.sum()/max(1,result.coverage_mask.sum())
    # Fade isolated invalid samples. Never fill depth or change the evidence.
    rgb[missing]=(93,73,39)
    tiles=missing[:small.shape[0]//6*6,:small.shape[1]//6*6]
    if tiles.size:
        q=tiles.reshape(tiles.shape[0]//6,6,tiles.shape[1]//6,6).sum(axis=(1,3))>=22
        hot=q.repeat(6,0).repeat(6,1)&tiles
        rgb[:tiles.shape[0],:tiles.shape[1]][hot]=(190,134,46)
    nav=LocalDetour(cal,radius,front)
    nav.anchor=Pose(0.,0.,0.)
    nav.tried=set()
    nav.limit=3.2
    rr,rf,ru=_rays(k,cal)
    d=raw.astype(np.float32)*.001
    x=rr*d+cal.camera_right_m
    f=rf*d+cal.camera_forward_m
    z=plane.height_above(x,f,cal.camera_height_m+ru*d)
    good=(raw>0)&(raw<65535)&(f>0)&(f<2.8)&(np.abs(x)<2.6)&(z>=.10-1e-7)
    near=good & (x*x+(f+front)**2 < nav.turn_margin**2)
    red=good & (np.abs(x)<=cal.half_width_m)&(f<=1.0)
    v,u=np.nonzero(red|near)
    rgb[v//stride,u//stride]=(255,70,79)
    if near.any():
        out.n=int(near.sum())
        v,u=np.unravel_index(np.argmin(np.where(near,x*x+(f+front)**2,np.inf)),raw.shape)
        out.close=(int(u//stride),int(v//stride))
        out.near="转身区%d像素，最近点前方%.0f厘米、向右%+.0f厘米、离地%.0f厘米，图像(%d,%d)"%(
            out.n,f[v,u]*100,x[v,u]*100,z[v,u]*100,u,v)
    # Preserve every occupied cell. Never plan an entry from a blocked pivot.
    col=np.rint(x[good]/nav.CELL).astype(np.int32)+110
    row=np.rint(f[good]/nav.CELL).astype(np.int32)
    bins=np.bincount(row*221+col,minlength=115*221).reshape(115,221)
    rows,cols=np.nonzero(bins)
    nav.ox=(cols-110)*nav.CELL
    nav.oy=rows*nav.CELL
    out.obs=(nav.ox,nav.oy)
    blocked=out.n>0 or not nav.turn_free(0.,-front)
    if blocked and not out.near:
        out.near="转身边界有障碍栅格"
    outside=red & ~near
    # A distant target needs a supported forward slice. No deletion from the map.
    hist=np.bincount(np.rint(f[outside]/nav.CELL).astype(int),minlength=41)
    bands=np.flatnonzero(hist>=max(5,round(raw.size/24000)))
    out.mode='NEAR HOLD' if blocked else ('DEPTH ?' if result.coverage_problem else 'READ ONLY')
    if not bands.size:
        if blocked:
            out.status='NO TURN'
            out.reason='转身区被占，前方未找到独立成片目标'
        elif red.any():
            out.reason='通道有少量红点，无法确定障碍轮廓'
        elif result.coverage_problem:
            out.reason='1米内未见成片障碍，深度待核，不能确认通行'
        else:
            out.status='NO TARGET'
            out.reason='1米通道未见明显障碍，无需选边'
        return out
    if result.coverage_problem not in (None,"insufficient depth coverage of path",
        "continuous depth gap across path","missing depth on expected floor","isolated near return"):
        out.reason='需复核 '+str(result.coverage_problem)
        return out
    gate=float(bands[0]*nav.CELL)
    out.gate=gate
    nav.front_y=gate
    nav.pass_to=gate+max(.75,radius+.25)
    nav.open_cols=projected_openings(raw,k,plane,gate)
    windows=side_windows(nav,gate)
    if not windows:
        out.reason='未定位到障碍截面'
        return out
    out.widths=tuple(round(100*windows[s][0]) for s in (-1,1))
    need=2*cal.half_width_m
    # Keep V3's long-range and turning checks for PLAN. Short local windows
    # have no route to nav.entry, a velocity interface, or motion permission.
    best={}
    strict=nav.lanes(0.) if nav.open_cols.size>=6 else []
    for cost,negroom,side,lane in strict:
        if blocked:
            break
        width,span,_=windows[side]
        if (side in best or span is None or width+1.e-6<need
                or lane<span[0][0]-1.e-6 or lane>span[1][0]+1.e-6):
            continue
        entry=nav.entry(0.,-front,lane,side)
        if entry is not None:
            pts=entry[3]
            best[side]=(cost,lane,[(0.,-front)]+pts+[(lane,max(nav.pass_to-front,pts[-1][1]))])
        if len(best)==2:
            break
    gaps={s:(-width,0.,span) for s,(width,span,_) in windows.items()
          if span is not None and width+1.e-6>=need}
    use=best or gaps
    if not use:
        if all(w[2] for w in windows.values()):
            out.status='NO GAP'
            out.reason='两侧近处障碍间距小于预览参考宽度'
        else:
            out.status='CHECK VIEW'
            out.reason='可见宽度不足，视野外或缺失部分未判定'
        return out
    ordered=sorted(use,key=lambda s:use[s][0])
    side=ordered[0]
    tie=len(use)==2 and abs(use[-side][0]-use[side][0])<.07
    label='BOTH' if tie else ('LEFT' if side<0 else 'RIGHT')
    how='左右两侧' if tie else ('左侧' if side<0 else '右侧')
    if best:
        out.status=label+' PLAN'
        out.paths=[best[s][2] for s in ordered]
        out.reason=how+'有候选折线，尚未确认回线'
    else:
        out.status=label+' GAP'
        out.gaps=[gaps[s][2] for s in ordered]
        out.reason=how+'可见开口，'+('转身区被占' if blocked else '后续通道或转身未通过')+'，未生成行走路线'
    return out

def analyze(image,info):
    if (not image.header.frame_id or info.header.frame_id!=image.header.frame_id or
        (info.width,info.height)!=(image.width,image.height) or
        stamp_ns(image.header)!=stamp_ns(info.header)):
        raise ValueError("depth/info mismatch")
    return scene(read_depth_mm(image),Intrinsics.from_camera_info(info))

def describe(out,age):
    parts=[out.status]
    if out.widths is not None:
        parts.append("可见宽度 左%d / 右%d 厘米"%out.widths)
    parts.append(out.reason)
    if out.gate is not None:
        parts.append('前方目标约%.0f厘米'%(out.gate*100))
    if out.near:
        parts.append(out.near)
    if out.missing is not None:
        parts.append("检查区深度缺失%.1f%%"%out.missing)
    parts.append(age)
    return ' | '.join(parts)

# The worker only prepares an annotated snapshot. No control output exists.
class Preview(CalibratedDepthStream):
    def sample(self):
        ready=None
        if self.future is not None and self.future.done():
            try:
                out=self.future.result()
                if self.revision==self.job_revision:
                    ready=out,self.job_expiry-MAX_DEPTH_AGE
            except Exception as exc:
                self.invalidate(str(exc))
            finally:
                self.future=None
        if self.future is None and self.pending is not None:
            image,info,expiry=self.pending[:3]
            self.pending=None
            if time.monotonic()<expiry:
                self.job_revision,self.job_expiry=self.revision,expiry
                self.future=self.worker.submit(analyze,image,info)
        return ready

gui=bool(os.environ.get('DISPLAY'))
if gui:
    try:
        from PyQt5 import QtCore as C,QtGui as G,QtWidgets as W
    except ImportError:
        gui=False
if gui:
    app=W.QApplication([])
    w=W.QWidget()
    w.setWindowTitle('Lite3  /  DETOUR V4  /  SNAPSHOTS ONLY')
    w.setStyleSheet("background:#091522;color:#ffcd78;font-size:15px")
    layout=W.QVBoxLayout(w)
    header=W.QLabel("WAITING FOR DEPTH     /     NO MOTION")
    pic=W.QLabel()
    pic.setFixedSize(772,350)
    layout.addWidget(header)
    layout.addWidget(pic)
    key=W.QShortcut(G.QKeySequence("Esc"),w)
    key.activated.connect(w.close)
    w.show()
    signal.signal(signal.SIGINT,lambda *_: w.close())
else:
    print("仅终端输出。图形窗口需要 SSH -X 和 PyQt5。")

def draw(out):
    img=out.rgb
    h,b=img.shape[:2]
    frame=G.QImage(img.data,b,h,img.strides[0],G.QImage.Format_RGB888).copy()
    canvas=G.QPixmap(772,350)
    canvas.fill(G.QColor('#091522'))
    p=G.QPainter(canvas)
    frame=frame.scaled(490,276,C.Qt.KeepAspectRatio)
    ix,iy=(490-frame.width())//2,7+(276-frame.height())//2
    p.drawImage(ix,iy,frame)
    if out.close:
        u,v=out.close
        p.setPen(G.QPen(G.QColor('#ff67ef'),2))
        p.drawEllipse(C.QPoint(ix+int(u*frame.width()/b),iy+int(v*frame.height()/h)),11,11)
    def pt(x,y):
        return C.QPoint(round(634+x*78),round(240-(y+front)*78))
    p.fillRect(499,6,272,277,G.QColor('#102030'))
    p.setClipRect(499,6,272,277)
    p.setPen(G.QPen(G.QColor('#244255'),1))
    for i in range(-3,4):
        p.drawLine(pt(i*.5,-.8),pt(i*.5,3))
    for i in range(-1,6):
        p.drawLine(pt(-2.,.5*i),pt(2.,.5*i))
    pivot=pt(0.,-front)
    p.setPen(G.QPen(G.QColor('#ff67ef' if out.near else '#7291a3'),2))
    p.drawEllipse(pivot,40,40)
    if out.obs is not None:
        p.setPen(G.QPen(G.QColor('#ff6876'),3))
        p.drawPoints(G.QPolygon([pt(x,y) for x,y in zip(*out.obs) if abs(x)<1.8 and y<2.72]))
        if out.near:
            p.setPen(G.QPen(G.QColor('#ff67ef'),2))
            for x,y in zip(*out.obs):
                if x*x+(y+front)**2<.53**2:
                    p.drawEllipse(pt(x,y),6,6)
        for index,route in reversed(list(enumerate(out.paths or out.gaps))):
            color=('#8a9bad' if index and not out.status.startswith('BOTH')
                     else ('#ffc458' if out.gaps else '#55eaff'))
            p.setPen(G.QPen(G.QColor(color),4,C.Qt.DashLine))
            p.drawPolyline(G.QPolygon([pt(*xy) for xy in route]))
            p.drawEllipse(pt(*route[-1]),4,4)
            if out.gaps:
                p.drawEllipse(pt(*route[0]),4,4)
    p.setPen(G.QPen(G.QColor('#ffffff'),3))
    p.drawEllipse(pivot,5,5)
    p.setClipping(False)
    p.setFont(G.QFont("Sans Serif",13,G.QFont.Bold))
    p.setPen(G.QColor('#55eaff' if out.paths else '#ffc458'))
    p.drawText(7,309,out.status)
    p.drawText(250,309,"HOLD  /  NO MOTION")
    p.drawText(534,309,out.mode)
    p.setFont(G.QFont("Sans Serif",9))
    p.setPen(G.QColor('#bfd4e2'))
    gap='--' if out.missing is None else ('%.0f%%'%out.missing)
    width="L  --    R  --" if out.widths is None else "L  %d    R  %d cm"%out.widths
    p.drawText(7,338,"Missing "+gap+"   /   Gold: opening   /   Cyan: candidate")
    p.setPen(G.QColor("#ffcf77"))
    p.setFont(G.QFont("Sans Serif",10,G.QFont.Bold))
    p.drawText(500,338,width)
    p.end()
    pic.setPixmap(canvas)

def replay():
    from lab_capture import frames,read_meta,FORMAT
    from pathlib import Path
    from collections import Counter
    recordings=list(Path('runs').glob('depth_*.l3cap'))
    if not recordings:
        raise SystemExit("找不到深度录制。")
    path=max(recordings,key=lambda p:p.stat().st_mtime)
    print("离线回放，非实时",path)
    counts=Counter()
    with path.open('rb') as f:
        if (read_meta(f) or {}).get('format')!=FORMAT:
            raise SystemExit("文件格式不匹配")
        for i,(_,im,info) in enumerate(frames(f),1):
            out=analyze(im,info)
            counts[out.status]+=1
            print(describe(out,'回放第%d帧'%i))
            if gui:
                header.setText("REPLAY   /   FRAME %d   /   NO MOTION"%i)
                draw(out)
                until=time.monotonic()+.16
                while time.monotonic()<until and w.isVisible():
                    app.processEvents()
                    time.sleep(.01)
                if not w.isVisible():
                    break
    print('回放统计',dict(counts))

def run():
    import rclpy
    rclpy.init(args=[])
    node=rclpy.create_node("lite3_preview_v4")
    reason="等待同步深度和内参"
    t0=None
    last=''
    due=redraw=0.
    shown=None
    label=''
    def lost(why):
        nonlocal reason,t0
        reason,t0=why,None
    stream=Preview(node,cal,lost)
    def banner(s):
        nonlocal label
        if gui and label!=s:
            header.setText(s+'    /    SNAPSHOT ONLY    /    NO MOTION')
            label=s
    try:
        while rclpy.ok() and (not gui or w.isVisible()):
            if gui:
                app.processEvents()
            rclpy.spin_once(node,timeout_sec=.013)
            item=stream.sample()
            now=time.monotonic()
            if item is not None:
                out,t0=item
            age=now-t0 if t0 is not None else 99.
            if age>=1.25:
                shown=None
                if gui and last!='LOST':
                    pic.clear()
                    pic.setText("DEPTH UNAVAILABLE    /    HOLD")
                banner("NO CURRENT IMAGE")
                if last!='LOST' or now>=due:
                    print("HOLD | 无可用快照 |",reason if t0 is None else "数据中断或处理超时")
                    last,due='LOST',now+1.5
                continue
            if item is not None and gui and (now>=redraw or last=='LOST' or shown is None):
                draw(out)
                shown=t0
                redraw=now+.24
            banner("LAST IMAGE  /  DELAYED" if shown is None or time.monotonic()-shown>=MAX_DEPTH_AGE else "RECENT DEPTH")
            if item is None:
                continue
            if now>=due or (out.status!=last and now>=due-.3):
                print(time.strftime('%H:%M:%S'),describe(out,('延迟快照 ' if age>=MAX_DEPTH_AGE else '帧龄 ')+'%.0f ms'%(age*1000)))
                due,last=now+.65,out.status
    except KeyboardInterrupt:
        pass
    finally:
        stream.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if os.getenv("LITE3_REPLAY")=="1":
    replay()
else:
    run()
