"""Three-colour dial reader. The recognition input is one RGB image."""
from dataclasses import dataclass

import numpy as np


def rgb_from_message(msg):
    """Read a ROS colour Image including row padding, without cv_bridge."""
    encoding = msg.encoding.lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(encoding)
    if (not channels or min(msg.width, msg.height) < 1 or msg.width*channels > msg.step
            or len(msg.data) != msg.height*msg.step):
        raise ValueError("无法读取彩色帧，请检查 RGB 编码和步长")
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    rgb = rows[:, :msg.width*channels].reshape(msg.height, msg.width, channels)[:, :, :3]
    return rgb[:, :, ::-1] if encoding.startswith("bgr") else rgb


@dataclass(frozen=True)
class Reading:
    box: tuple
    centre: tuple
    tip: object
    state: str


def component_boxes(mask):
    """Label connected horizontal spans; no OpenCV/SciPy runtime required."""
    parent, spans = [], []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous = []
    for y,row in enumerate(mask):
        changes = np.flatnonzero(np.diff(row, prepend=False, append=False))
        current = []
        j = 0
        for left,end in changes.reshape(-1,2):
            left, right = int(left), int(end)-1
            while j < len(previous) and previous[j][1] < left-1:
                j += 1
            i = len(parent)
            parent.append(i)
            k = j
            while k < len(previous) and previous[k][0] <= right+1:
                parent[root(previous[k][2])] = i
                k += 1
            current.append((left,right,i))
            spans.append((left,y,right))
        previous = current
    bounds = {}
    for i,(l,y,r) in enumerate(spans):
        key = root(i)
        if key not in bounds:
            bounds[key] = [l,y,r,y,r-l+1]
        else:
            b = bounds[key]
            b[0],b[2],b[3],b[4] = min(l,b[0]),max(r,b[2]),y,b[4]+r-l+1
    return bounds.values()


ANGLES = np.radians(np.arange(360))
DIRECTIONS = np.stack((np.cos(ANGLES),np.sin(ANGLES)),axis=1)
LABELS = ("无法确认","偏低","正常","偏高")


def read_gauges(rgb):
    """Find light circular faces with coloured scales, then follow the observed dark needle."""
    raw = np.asarray(rgb)
    if raw.ndim != 3 or raw.shape[2] != 3 or raw.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB frame")
    height,width = raw.shape[:2]
    scale = min(1.,800/max(width,height))
    if scale < 1:
        try:
            from PIL import Image
        except ImportError:
            # No package installation is needed on an offline ROS machine.
            scale = 1 / int(np.ceil(1/scale))
            stride = round(1/scale)
            raw = raw[::stride, ::stride]
        else:
            raw = np.asarray(Image.fromarray(raw).resize(
                (max(1,round(width*scale)),max(1,round(height*scale))),getattr(Image,"Resampling",Image).BILINEAR))
    # Compensate for a dim sheet without changing the relative RGB balance.
    # Bound the gain so a dark room isn't amplified without limit.
    ref = np.percentile(raw[::5,::5].mean(axis=2),90)
    gain = min(2.3, 184/max(ref,1.))
    if gain>1.:
        raw = (raw.astype(np.float32)*gain).clip(0,255).astype(np.uint8)
    r,g,b = np.moveaxis(raw.astype(np.int16),-1,0)
    colours = np.zeros(r.shape,np.uint8)
    colours[(r>95)&(g>75)&(g>.54*r)&(r>.88*g)&(np.minimum(r,g)>1.45*b+4)] = 1
    # Printed green turns teal on the D435i. Still reject grey and cyan.
    colours[(g>40)&(g-r>.14*g+6)&(g-b>.04*g+1)] = 2
    colours[(r>86)&(r>1.62*g+7)&(r>1.38*b+6)] = 3
    light = (r+g+b)/3.
    paper = (light>133)&(np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b)<52)
    results = []
    candidates=[]
    for l,t,right,bottom,area in component_boxes(paper | (colours!=0)):
        w,h = right-l+1,bottom-t+1
        if .54<area/(w*h)<.90:
            candidates.append((l,t,right,bottom))
    # At realistic print size the inner field can join the sheet through a
    # one-pixel gap. The dark circular bezel offers an independent boundary.
    # A single high threshold can merge the dark bezel with a shadowed dial.
    for cut in (112,142):
        for l,t,right,bottom,area in component_boxes(light<cut):
            w,h=right-l+1,bottom-t+1
            if min(w,h)>=22 and .65<w/h<1.5 and .055<area/(w*h)<.38:
                ix,iy=round(.063*w),round(.063*h)
                candidates.append((l+ix,t+iy,right-ix,bottom-iy))
    for l,t,right,bottom in candidates:
        w,h=right-l+1,bottom-t+1
        if min(w,h)<20 or not .55<w/h<1.8:
            continue
        if l==0 or t==0 or right==raw.shape[1]-1 or bottom==raw.shape[0]-1:
            continue
        cx,cy = (l+right)/2,(t+bottom)/2
        radii = np.array([w,h])*.5
        rays = DIRECTIONS*radii

        def sample(field, fractions):
            xy = np.rint([cx,cy]+rays[:,None,:]*fractions[None,:,None]).astype(int)
            return field[xy[:,:,1].clip(0,field.shape[0]-1),xy[:,:,0].clip(0,field.shape[1]-1)]

        scale_colours = sample(colours,np.linspace(.67,.98,19))
        counts = np.bincount(scale_colours.ravel(),minlength=4)
        if min(counts[1:]) < 45:
            continue
        # Require coloured arcs on the rim, not just three isolated patches.
        if (scale_colours!=0).any(axis=1).sum()<110:
            continue
        threshold = np.percentile(light[t:bottom+1,l:right+1],75)*.63
        # The rim's bounding box and projected spindle can differ by a few pixels.
        # Fit a continuous dark shaft from a small neighbourhood of the face centre.
        origin = np.array([cx,cy])
        best = -1.
        for dx,dy in ((0,0),(0,-.04),(0,.04),(-.04,0),(.04,0),
                      (-.04,.04),(.04,.04),(-.04,-.04),(.04,-.04)):
            cx,cy = origin + radii*[dx,dy]
            inner = sample(light,np.linspace(.18,.66,25))
            support = np.mean(inner < threshold,axis=1)
            strength = support.max() - .02*(dx!=0 or dy!=0)
            if strength>best:
                best,scores,centre = strength,support,(cx,cy)
        cx,cy = centre
        scale_colours = sample(colours,np.linspace(.67,.98,19))
        peak = int(np.argmax(scores))
        delta = (np.arange(360)-peak+180)%360-180
        # Average the contiguous high-support directions near the best ray.
        near = (np.abs(delta)<=12)&(scores>max(.54,scores[peak]-.22))
        tip,state = None,LABELS[0]
        if near.any() and scores[peak]>=.76 and scores[np.abs(delta)>24].max()<scores[peak]-.17:
            angle = (peak+round(np.average(delta[near],weights=scores[near])))%360
            arc = scale_colours[(angle+np.arange(-6,7))%360]
            votes = np.bincount(arc.ravel(),minlength=4)
            winner = 1+int(np.argmax(votes[1:]))
            if (votes[winner]>=.06*arc.size and (arc==winner).any(axis=1).sum()>=5
                    and votes[winner]>=3*(votes[1:].sum()-votes[winner])):
                state = LABELS[winner]
            tip = tuple(np.rint((np.array([cx,cy])+.76*rays[angle])/scale).astype(int))
        box = tuple(round(v/scale) for v in (l,t,right,bottom))
        candidate=Reading(box,(round(cx/scale),round(cy/scale)),tip,state)
        duplicate=next((j for j,item in enumerate(results)
                        if abs(item.centre[0]-candidate.centre[0])<w*.20/scale and
                           abs(item.centre[1]-candidate.centre[1])<h*.20/scale),None)
        if duplicate is None:
            results.append(candidate)
        elif results[duplicate].state==LABELS[0] and state!=LABELS[0]:
            results[duplicate]=candidate
    # Image-order numbering only; it deliberately does not claim printed ID recognition.
    results.sort(key=lambda item:item.centre[1])
    ordered = []
    while results:
        top = results[0]
        limit = top.centre[1]+.55*(top.box[3]-top.box[1])
        row = [item for item in results if item.centre[1]<=limit]
        ordered.extend(sorted(row,key=lambda item:item.centre[0]))
        results = results[len(row):]
    return ordered


def report(readings):
    if not readings:
        return "未检出表盘"
    details = "   ".join(f"{i}号 {r.state}" for i,r in enumerate(readings,1))
    normal = "、".join(f"{i}号" for i,r in enumerate(readings,1) if r.state=="正常")
    summary = f"绿区正常 {normal}" if normal else "未确认到绿区表盘"
    return f"检出 {len(readings)} 块表盘 | {details} | {summary}"


def main():
    import argparse
    import sys
    import time
    parser = argparse.ArgumentParser(description="从 RGB 图像识别三色指针表")
    parser.add_argument("--image",help="读取本地图片；省略时订阅 ROS 2 彩色相机")
    parser.add_argument("--topic",default="/camera/color/image_raw")
    parser.add_argument("--field",action="store_true",help="同时识别区域字母、锥桶和红绿长条")
    parser.add_argument("--once",action="store_true",help="读取一帧并输出判断后退出，最多等待 10 秒")
    args = parser.parse_args()
    def describe(rgb):
        if args.field:
            from field_vision import read_field
            return "；".join(t.description for t in read_field(rgb)) or "未检出赛场目标"
        return report(read_gauges(rgb))
    if args.image:
        from PIL import Image
        with Image.open(args.image) as image:
            print(describe(np.asarray(image.convert("RGB"))),flush=True)
        return

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image as RosImage
    rclpy.init()
    node = rclpy.create_node("lite3_gauge_reader")
    previous = None
    last_print = 0.
    started = last_frame = time.monotonic()
    received = False
    stalled = False

    def on_frame(msg):
        nonlocal previous,last_print,last_frame,received,stalled
        last_frame = time.monotonic()
        stalled = False
        try:
            rgb = rgb_from_message(msg)
        except (ValueError, TypeError, BufferError) as exc:
            if previous!="invalid":
                print(exc,file=sys.stderr,flush=True)
            previous="invalid"
            return
        result = describe(rgb)
        received = True
        if result != previous or last_frame-last_print >= 3.:
            print(result,flush=True)
            previous = result
            last_print = last_frame
    try:
        node.create_subscription(RosImage,args.topic,on_frame,qos_profile_sensor_data)
        print(f"正在等待彩色相机 {args.topic}，按 Ctrl+C 退出",file=sys.stderr,flush=True)
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.25)
            if args.once and received:
                break
            now=time.monotonic()
            if args.once and now-started>=10.:
                parser.exit(2,"10 秒内未收到可读取的彩色图像，请检查相机和话题。\n")
            if not stalled and now-last_frame>=4.:
                print("当前无彩色图像，之前的判断已失效，请检查相机和话题。",file=sys.stderr,flush=True)
                stalled=True
                previous=None
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=="__main__":
    main()
