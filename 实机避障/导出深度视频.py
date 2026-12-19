"""Local depth recording -> MP4. No ROS client, camera control or motion."""
from pathlib import Path
from functools import lru_cache
import os, re, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / '实机避障' / '程序'))
from lab_capture import FORMAT, read_meta, frames
from depth_filter_5m import read_depth_mm, DepthFilter

def get_file(arg, out):
    if not arg:
        print('可拖入本机 .l3cap 文件。也可以从这只狗取回已录好的文件。')
        print('取回路径  SSH 别名 lite3 → ~/lite3_lab/runs/')
        arg = input('输入文件名（例如 depth_20260617_135945.l3cap）或本机文件路径，空回车取消 > ')
    arg = arg.strip().strip('"')
    if not arg:
        raise SystemExit('已取消')
    path = Path(arg)
    if path.suffix.lower()=='.l3cap' and path.is_file():
        return path.resolve()
    leaf = arg.removeprefix('runs/')
    if not re.fullmatch(r'depth_[0-9]{8}_[0-9]{6}\.l3cap', leaf):
        raise ValueError('请拖入已有的 .l3cap 文件或核对录制文件名。')
    dst = out / leaf
    scp = str(Path(os.environ['SystemRoot'])/'System32/OpenSSH/scp.exe')
    subprocess.run([scp,'lite3:lite3_lab/runs/'+leaf,str(dst)],check=True)
    return dst

def stream(path):
    with path.open('rb') as f:
        head = read_meta(f)
        if not head or head.get('format') != FORMAT:
            raise ValueError('不是项目录制的深度文件。')
        for meta, img, _ in frames(f):
            yield meta['stamp_ns'], read_depth_mm(img)

@lru_cache(None)
def font(n, bold=True):
    return ImageFont.truetype(str(Path(os.environ['SystemRoot'])/'Fonts'/('msyhbd.ttc' if bold else 'msyh.ttc')),n)

INK='#eef6ff'
TEAL='#61ecc8'
PALE='#adc3d9'
stops=[0,500,1000,2000,3000,4000,5000]
colors=np.array([[255,236,163],[255,190,91],[248,116,86],[66,210,188],[46,146,207],[55,87,157],[42,43,91]])
lut=np.stack([np.interp(np.arange(5001),stops,c) for c in colors.T],axis=1).astype('uint8')
lut[0]=[5,10,19]

def render(raw,flt,t,duration,idx,count):
    canvas=Image.new('RGB',(1280,720),'#09131f')
    d=ImageDraw.Draw(canvas)
    def label(x,y,text,n,fill=INK,b=True,anchor='lt'):
        d.text((x,y),text,font=font(n,b),fill=fill,anchor=anchor)
    label(36,28,'LITE3',27,TEAL)
    label(142,24,'深度测距与滤波',32)
    label(1240,34,'D435i     /     深度记录回放',18,PALE,False,'rt')
    h,w=raw.shape
    ratio=min(592/w,386/h)
    size=(round(w*ratio),round(h*ratio))
    for x,data,name,col in [(36,raw,'01    原始深度',INK),(652,flt,'02    滤波后深度',TEAL)]:
        label(x,91,name,21,col)
        d.rectangle((x,127,x+591,512),'#050a13')
        mapped=lut[np.minimum(data,5000)]
        mapped[data==65535]=lut[0]
        view=Image.fromarray(mapped).resize(size,Image.Resampling.NEAREST)
        canvas.paste(view,(x+(592-size[0])//2,127+(386-size[1])//2))
        cx,cy=x+296,320
        half=max(4,round(20*ratio))
        d.rectangle((cx-half,cy-half,cx+half,cy+half),outline='white',width=2)
        patch=data[max(0,h//2-20):h//2+20,max(0,w//2-20):w//2+20]
        valid=patch[(patch>0)&(patch<65535)]
        value='%.2f m'%(np.median(valid)*.001) if valid.size*2>=patch.size else '无有效读数'
        label(x,540,'画面中心',19,PALE,False)
        label(x+102,533,value,32,col)
        label(x+590,541,'有效像素 %.0f%%'%(valid.size*100/patch.size),18,PALE,False,'rt')
    scale=np.linspace(1,5000,594).astype(int)
    canvas.paste(Image.fromarray(lut[scale][None,:,:]).resize((594,10)),(36,600))
    label(36,621,'近',16,PALE,False)
    for n in range(1,6):
        label(36+round(n*118.6),621,str(n)+' m'+('+' if n==5 else ''),16,PALE,False,'mt')
    label(652,601,'黑色为无效深度，5 米及以上使用同一颜色',18,PALE,False)
    label(36,663,'中心区域中位数    /    镜头前方深度',17,PALE,False)
    label(1244,662,'%.1f / %.1f s      %d / %d 帧'%(t,duration,idx,count),18,INK,False,'rt')
    d.rectangle((0,712,1279,719),'#234058')
    d.rectangle((0,712,round(1279*idx/count),719),TEAL)
    return np.asarray(canvas)

def export(path, out):
    sys.path.insert(0,str(HOME/'Lite3_离线模拟器'/'gesture_lib'))
    import cv2
    stamps=[n for n,_ in stream(path)]
    if len(stamps)<2 or min(np.diff(stamps))<=0:
        raise ValueError('至少需要两帧且时间戳必须递增。')
    times=(np.array(stamps)-stamps[0])*1e-9
    step=float(np.median(np.diff(times)))
    duration=times[-1]+step
    if duration>180 or step<=0 or np.max(np.diff(times))>1:
        raise ValueError('记录过长或出现超过一秒的空缺，请使用连续的短录制。')
    dest=out/(path.stem+'.mp4')
    fps=20
    enc=None
    for api,codec in [(cv2.CAP_MSMF,'avc1'),(cv2.CAP_FFMPEG,'mp4v')]:
        enc=cv2.VideoWriter(str(dest),api,cv2.VideoWriter_fourcc(*codec),fps,(1280,720))
        if enc.isOpened():
            break
        enc.release()
    if not enc.isOpened():
        raise RuntimeError('无法启动 MP4 编码器。')
    df=DepthFilter()
    sent=0
    try:
        for i,(stamp,raw) in enumerate(stream(path)):
            if i>=len(stamps) or stamp!=stamps[i]:
                raise RuntimeError('录制文件仍在变化，请录制结束后再导出。')
            _,flt,_,_=df.apply(raw,stamp*1e-9,'capture')
            frame=render(raw,flt,times[i],duration,i+1,len(stamps))
            if i==len(stamps)//2:
                Image.fromarray(frame).save(out/'预览.png')
            end=times[i+1] if i+1<len(stamps) else duration
            bgr=np.ascontiguousarray(frame[:,:,::-1])
            while sent<round(end*fps):
                enc.write(bgr)
                sent+=1
            if i%30==0:
                print('正在导出',i+1,'/',len(stamps),flush=True)
    finally:
        enc.release()
    cap=cv2.VideoCapture(str(dest))
    try:
        ok,first=cap.read()
        if not ok or first.shape[:2]!=(720,1280) or abs(cap.get(cv2.CAP_PROP_FRAME_COUNT)-sent)>1:
            raise RuntimeError('输出视频未通过解码检查，请保留原始记录。')
    finally:
        cap.release()
    print('完成',dest,'%.1f 秒'%duration,codec)
    return dest

if __name__=='__main__':
    try:
        out=HOME/'深度验收视频'/(time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
        out.mkdir(parents=True)
        src=get_file(sys.argv[1] if len(sys.argv)>1 else '',out)
        export(src,out)
    except (Exception,KeyboardInterrupt) as exc:
        print('未完成',exc)
        sys.exit(1)
