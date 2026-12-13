"""Large-group camera targets, using only RGB and optionally registered optical Z."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gauge_reader import component_boxes, read_gauges


@dataclass(frozen=True)
class Target:
    label: str
    box: tuple
    depth: object
    region: str = ""

    @property
    def description(self):
        label = f"{self.region}区表盘{self.label}" if self.region else self.label
        return label if self.depth is None else f"{label} {self.depth:.2f} m"


def normalized(mask):
    y,x = np.where(mask)
    return np.asarray(Image.fromarray(mask[y.min():y.max()+1,x.min():x.max()+1])
                      .resize((26,34),getattr(Image,"Resampling",Image).NEAREST))


@lru_cache(maxsize=1)
def glyphs():
    for name in ("arial.ttf","LiberationSans-Regular.ttf","DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(name,84)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("缺少 Arial 或兼容的无衬线字体")
    letters = {}
    for ch in "ABCD":
        im = Image.new("L",(120,120))
        ImageDraw.Draw(im).text((10,5),ch,font=font,fill=255)
        letters[ch] = normalized(np.asarray(im)>127)
    return letters


def read_field(rgb, depth_mm=None, gauges=None):
    """Depth, if supplied, must cover the same FOV as RGB. Range is optical Z."""
    rgb=np.asarray(rgb)
    h,w=rgb.shape[:2]
    r,g,b=np.moveaxis(rgb.astype(np.int16),-1,0)
    gauges = read_gauges(rgb) if gauges is None else gauges
    out=[]

    def add(label,box,region=""):
        l,t,rr,bb=map(int,box)
        depth=None
        if depth_mm is not None:
            dh,dw=depth_mm.shape
            cx,cy=round(.5*(l+rr)*dw/w),round(.5*(t+bb)*dh/h)
            patch=depth_mm[max(0,cy-1):cy+2,max(0,cx-1):cx+2]
            valid=patch[patch>0]
            if valid.size:
                depth=float(np.median(valid))*.001
        out.append(Target(label,(l,t,rr,bb),depth,region))

    dark=np.maximum.reduce((r,g,b))<85
    light=(np.minimum.reduce((r,g,b))>135)&(np.maximum.reduce((r,g,b))-np.minimum.reduce((r,g,b))<49)
    for l,t,rr,bb,area in component_boxes(dark):
        bw,bh=rr-l+1,bb-t+1
        if not (11<=bh<=h*.30 and .32<=bw/bh<=1.15 and .15<area/(bw*bh)<.80):
            continue
        pad=max(2,round(bh*.17))
        if l<pad or t<pad or rr+pad>=w or bb+pad>=h:
            continue
        border=light[t-pad:bb+pad+1,l-pad:rr+pad+1].copy()
        border[pad:pad+bh,pad:pad+bw]=False
        if border.sum()<.72*(border.size-bw*bh):
            continue
        bitmap=normalized(dark[t:bb+1,l:rr+1])
        scores=sorted((np.mean(bitmap!=ref),ch) for ch,ref in glyphs().items())
        if scores[0][0]<.195 and scores[1][0]-scores[0][0]>.03:
            add(scores[0][1],(l,t,rr,bb))

    letters=list(out)
    pairs=[]
    for i,dial in enumerate(gauges):
        x,y=dial.centre
        size=dial.box[2]-dial.box[0]+1
        for j,letter in enumerate(letters):
            l,t,rr,bb=letter.box
            dx=abs(x-(l+rr)*.5)
            dy=y-(t+bb)*.5
            if dx<.65*size and .55*size<dy<2.3*size:
                pairs.append((dx/size+abs(dy/size-1.2),i,j))
    assigned,used={},set()
    for _,i,j in sorted(pairs):
        if i not in assigned and j not in used:
            assigned[i]=letters[j].label
            used.add(j)
    for i,dial in enumerate(gauges):
        add(dial.state,dial.box,assigned.get(i,""))

    orange=(r>105)&(r>1.55*g)&(g>1.55*b+9)&(g>.29*r)&(g<.72*r)
    pieces=[list(bounds[:4]) for bounds in component_boxes(orange) if bounds[4]>=8]
    cones=[]
    for l,t,rr,bb in sorted(pieces,key=lambda box:box[1]):
        for blob in cones:
            a,top,c,bottom=blob
            if (t-bottom<=max(5,.9*(rr-l+1)) and abs(l+rr-a-c)<.48*max(c-a,rr-l)+3
                    and max(a,l)<=min(c,rr)):
                blob[:]=[min(a,l),top,max(c,rr),max(bottom,bb)]
                break
        else:
            cones.append([l,t,rr,bb])
    for l,t,rr,bb in cones:
        bw,bh=rr-l+1,bb-t+1
        if bh<18 or not 1.18<bh/bw<4.5:
            continue
        mask=orange[t:bb+1,l:rr+1]
        if mask[-max(2,bh//5):].mean()>1.6*mask[:max(2,bh//5)].mean() and mask.mean()>.19:
            add("锥桶",(l,t,rr,bb))

    for label,mask in (("红色长条",(r>85)&(r>2.*g)&(r>1.7*b)&(g<1.25*b+2)),
                       ("绿色长条",(g>65)&(g>1.7*r)&(g>1.6*b))):
        for l,t,rr,bb,area in component_boxes(mask):
            bw,bh=rr-l+1,bb-t+1
            if min(bw,bh)<4 or not .5<=bw/bh<=4. or area<.70*bw*bh:
                continue
            if any(d.box[0]<=.5*(l+rr)<=d.box[2] and d.box[1]<=.5*(t+bb)<=d.box[3] for d in gauges):
                continue
            add(label,(l,t,rr,bb))
    return out
