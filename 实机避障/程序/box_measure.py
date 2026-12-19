"""Estimate remaining camera extrinsics from a centred vertical rectangular face."""
import math
from dataclasses import replace

import numpy as np

from corridor_geometry import Calibration, _rays, camera_rotation
from floor_measure import capture


def box_estimate(depth,k,level,distance):
    # Levelled but not yet aligned to the body. Fit forward = m * right + b.
    rr,rf,ru=_rays(k,level)
    sub=np.s_[::3,::3]
    d=depth[sub]*.001
    r,f,h=rr[sub]*d,rf[sub]*d,level.camera_height_m+ru[sub]*d
    use=(d>0)&(np.abs(r)<.48)&(np.abs(f-distance)<.22)&(h>.07)&(h<.285)
    x,y,z=r[use],f[use],h[use]
    if len(x)<300:
        return None
    keep=np.ones(len(x),bool)
    for tol in (.025,.012,.009,.009):
        if keep.sum()<max(300,.60*len(x)) or np.ptp(x[keep])<.20:
            return None
        m,b=np.polyfit(x[keep],y[keep],1)
        keep=np.abs(y-m*x-b)<tol
    theta=math.atan(m)
    if abs(theta)>math.radians(15) or keep.sum()<300:
        return None
    c,s=math.cos(theta),math.sin(theta)
    lat=x[keep]*c+y[keep]*s
    edges=[]
    for low in (.08,.14,.20):
        row=lat[(z[keep]>=low)&(z[keep]<low+.06)]
        if len(row)<40:
            return None
        edges.append(np.percentile(row,[.5,99.5]))
    if np.max(np.ptp(edges,axis=0))>.025:
        return None
    left,right=np.median(edges,axis=0)
    if not .235<right-left<.56 or left>-.05 or right<.05:
        return None
    return (100*(distance-b*c),-50*(right+left),math.degrees(theta),100*(right-left))


def report(values,k,level):
    if len(values)<10:
        return "未稳定看到完整箱面。核对距离、左右居中、竖直和两侧边缘，清空旁边的物体。"
    lo,mid,hi=np.percentile(values,[10,50,90],axis=0)
    if np.any(hi-lo>[1.,1.5,1.5,2.]):
        return "箱面测量不稳定，保持静止后重测。"
    front,right,yaw,width=mid
    cal=replace(level,camera_forward_m=front/100,camera_right_m=right/100,yaw_right_deg=yaw)
    p=np.array([-right/100,.20-front/100,.10-level.camera_height_m])@camera_rotation(cal)
    seen=(p[2]>0 and 0<=k.cx+k.fx*p[0]/p[2]<k.width and 0<=k.cy+k.fy*p[1]/p[2]<k.height)
    return ("第 2 项  镜头相对前缘 %+.2f 厘米\n第 3 项  镜头相对中线 %+.2f 厘米\n"
            "第 5 项  偏航角 %+.2f 度\n识别到的箱面宽度 %.1f 厘米，请和实际宽度核对。\n"
            "前缘 20 cm 处正中高 10 cm 的点%s，视野仅为几何估算。\n"
            "箱面距离、居中或垂直有误会直接影响估计值，未写配置，不发速度。"%(
                front,right,yaw,width,"在视野内" if seen else "超出视野"))


def measure_box(height_cm,pitch,roll,distance_cm):
    # Placeholder width is not used to select points or drive the chassis.
    level=Calibration(height_cm/100,0.,0.,pitch,0.,roll,1.,0.)
    print("只适用于垂直居中箱面，前缘到箱面 %.1f 厘米，当前姿态高度 %.2f 厘米，俯仰 %.2f°，横滚 %.2f°" %
          (distance_cm,height_cm,pitch,roll))
    values,k=capture(lambda d,k:box_estimate(d,k,level,distance_cm/100),"箱面")
    print(report(values,k,level))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("height_cm","pitch","roll","distance_cm"):
        parser.add_argument(key,type=float)
    measure_box(**vars(parser.parse_args()))
