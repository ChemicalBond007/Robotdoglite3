"""Estimate height and two tilt angles from a static level floor. No writes or velocity."""
import math
import time

import numpy as np

from corridor_geometry import Intrinsics
from depth_filter_5m import SOURCE, read_depth_mm
from horizon_distance import CAMERA_INFO, stamp_ns


def measure(depth,k):
    """Plane n.x = height in optical (right, down, forward) coordinates."""
    stride=max(2,k.width//100)
    v,u=np.mgrid[int(k.height*.48):k.height:stride,0:k.width:stride]
    z=depth[v,u]*.001
    ok=(z>.16)&(z<2.5)
    pts=np.column_stack((((u[ok]-k.cx)/k.fx)*z[ok],((v[ok]-k.cy)/k.fy)*z[ok],z[ok]))
    if len(pts)<180:
        return None
    a,b,c=pts[np.random.RandomState(2026).randint(len(pts),size=(3,140))]
    normals=np.cross(b-a,c-a)
    norms=np.linalg.norm(normals,axis=1)
    normals/=np.maximum(norms,1e-9)[:,None]
    normals[normals[:,1]<0]*=-1
    dist=(normals*a).sum(axis=1)
    use=(norms>.025)&(normals[:,1]>.79)&(dist>.10)&(dist<.9)
    if not use.any():
        return None
    err=np.abs(pts@normals[use].T-dist[use])
    mask=err[:,(err<.015).sum(axis=0).argmax()]<.015
    for threshold in (.015,.010,.007,.007):
        support=pts[mask]
        if len(support)<max(140,.30*len(pts)):
            return None
        center=support.mean(axis=0)
        n=np.linalg.eigh(np.cov(support.T))[1][:,0]
        if n[1]<0:
            n=-n
        height=center@n
        residual=pts@n-height
        mask=np.abs(residual)<threshold
    if not (.10<height<.90 and n[1]>.79) or (residual>.04).mean()>.04:
        return None
    support=pts[mask]
    if len(support)<max(140,.30*len(pts)):
        return None
    low,high=np.percentile(support,[10,90],axis=0)
    if low[0]>-.10 or high[0]<.10 or low[2]>1.4 or high[2]-low[2]<.35:
        return None
    if np.linalg.eigvalsh(np.cov(support[:,[0,2]].T))[0]<.007:
        return None
    return (100*height,math.degrees(math.asin(n[2])),math.degrees(math.atan2(n[0],n[1])))


def summarize(values):
    if len(values)<10:
        return "地面有效帧不足，清空前方约两米的平地，保持静止后重新测量。"
    lo,mid,hi=np.percentile(values,[10,50,90],axis=0)
    if np.any(hi-lo>[1.0,1.0,1.0]):
        return "地面拟合不稳定，请保持姿态不动，确认平地无遮挡后重测。"
    return ("当前姿态估计值，需与实际安装核对\n"
            "第 1 项  镜头离地高度 %.2f 厘米\n"
            "第 4 项  俯仰角      %+.2f 度\n"
            "第 6 项  横滚角      %+.2f 度\n"
            "以上结果仅对当前姿态有效。平地无法确定偏航、前后或左右偏移。"%tuple(mid))


def capture(estimator, label):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo,Image
    rclpy.init(args=[])
    node=rclpy.create_node("lite3_floor_estimate_only")
    pending=[{},{}]
    values=[]
    last=0
    intrinsics=None
    def receive(i,msg):
        nonlocal last,intrinsics
        ts=stamp_ns(msg.header)
        if ts-last<110_000_000:
            return
        if ts not in pending[1-i]:
            pending[i][ts]=msg
            if len(pending[i])>8:
                del pending[i][min(pending[i])]
            return
        other=pending[1-i].pop(ts)
        image,info=(other,msg) if i else (msg,other)
        if (not image.header.frame_id or image.header.frame_id!=info.header.frame_id
                or (image.width,image.height)!=(info.width,info.height)
                or not -50_000_000<=node.get_clock().now().nanoseconds-ts<350_000_000):
            return
        k=Intrinsics.from_camera_info(info)
        if intrinsics is not None and intrinsics!=k:
            raise ValueError("内参改变")
        last,intrinsics=ts,k
        result=estimator(read_depth_mm(image),k)
        if result is not None:
            values.append(result)
    try:
        print("只读测"+label+"，保持静止，约 5 秒。")
        node.create_subscription(Image,SOURCE,lambda m:receive(0,m),qos_profile_sensor_data)
        node.create_subscription(CameraInfo,CAMERA_INFO,lambda m:receive(1,m),qos_profile_sensor_data)
        end=time.monotonic()+5.
        while rclpy.ok() and time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.05)
        print("有效"+label+"帧",len(values),"深度分辨率", (intrinsics.width,intrinsics.height) if intrinsics else "无同步帧")
        return values,intrinsics
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    print(summarize(capture(measure,"地面")[0]))


if __name__=="__main__":
    main()
