"""Hardware-free depth trials and a read-only .l3cap comparison for the simulator.

Only the trial generator knows where obstacles are. Recognition uses the ROS
depth/CameraInfo adapter and the same geometry and guard as the robot.
"""
import argparse
import csv
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import zlib

import numpy as np
from PIL import Image

from sim_world import (CAL, K, Scene, RobotPose, camera_messages, camera_rotation,
                       near_stool_layout, render, stereo_observation, virtual_camera)
from scene_objects import from_layout, LIGHTS, STOOLS, VISIBLE, X, Y, POWER
from gauge_board import STATIONS
from sensor_trials import corrupt
from corridor_geometry import Calibration, Intrinsics, _rays
from depth_filter_5m import read_depth_mm, display_gray
from horizon_distance import inspect_pair, make_preview
from lab_capture import FORMAT, frames, read_meta
from walk_until_1m import DetourGuard
from local_detour import LocalDetour, Pose
from sim_views import REASONS


HERE = Path(__file__).resolve().parent
SIM_ROOT = HERE.parent
SYNTHETIC_WIDE = Intrinsics(848, 480, 450., 450., 423.5, 239.5)
LABEL = {"CLEAR":"畅通", "BLOCK":"有障碍", "CHECK":"需复核", "NONE":"未标注"}
ACTION = {"CLEAR":"畅通", "BLOCK":"检出", "CHECK":"复核"}


@dataclass
class Trial:
    group: str
    name: str
    expected: str
    note: str
    raw: np.ndarray
    rgb: object = None
    k: Intrinsics = K
    cal: Calibration = CAL
    stamp: int = 0
    source: str = "synthetic"
    select_side: bool = False


def exposure(sc, k=K, mount=CAL, robot=RobotPose()):
    """Render a separate physical camera. The estimate is passed later, independently."""
    origin = robot.to_world((mount.camera_right_m, mount.camera_forward_m, mount.camera_height_m))
    axes = np.vstack((origin, camera_rotation(mount).T @ robot.basis()))
    rgb, raw = render(sc, robot, (k.width,k.height), (k.fx,k.fy,k.cx,k.cy), axes)
    return raw, rgb


def series():
    clear = Scene(height=0.)
    base, base_rgb = exposure(clear)
    for title,sc,want,note in (
        ("空地", clear, "CLEAR", "平整木地板，通道内无物体"),
        ("通道外近物", Scene(.81,.48,.34,.11), "CLEAR", "中心向右 48 cm，宽 11 cm，位于通道外"),
        ("8 cm 矮块", Scene(.85,0.,.08,.18), "CLEAR", "只检查既定 10 cm 阈值，不代表可安全跨越"),
        ("12 cm 箱体", Scene(.88,0.,.12,.16), "BLOCK", "前缘在 88 cm 处"),
        ("12 mm 细杆", Scene(.87,0.,.32,.012), "BLOCK", "窄目标不按图像面积删除"),
        ("1 m 外箱体", Scene(1.2,0.,.34,.18), "CLEAR", "在一米范围外，保留可见背景"),
    ):
        yield Trial("基本几何",title,want,note,*exposure(sc))
    line = base.copy()
    line[147:190,192] = 950
    yield Trial("基本几何","单像素细线","BLOCK","沿竖直方向连续 43 行，模拟极细轮廓",line)

    # Keep the geometry identical and change only the visible light sources.
    for sc,expected,tag in ((Scene(.8,-.50,.55,.26),"CLEAR","侧柱投影"),
                            (Scene(.90,0.,.34,.24),"BLOCK","箱体投影")):
        sc.objects = from_layout(sc)
        original,rgb0 = exposure(sc)
        for i in range(6):
            sc.objects[LIGHTS,VISIBLE] = 0
            sc.objects[LIGHTS.start, VISIBLE] = 1
            sc.objects[LIGHTS.start, X] = -1.2+.48*i
            sc.objects[LIGHTS.start, Y] = .2+.3*i
            sc.objects[LIGHTS.start, POWER] = 1.3
            raw,rgb = exposure(sc)
            if not np.array_equal(original,raw) or np.array_equal(rgb0,rgb):
                raise RuntimeError("可见光对照未做到只改变 RGB")
            yield Trial("光照",tag,expected,"同一场景移动光源，逐像素核对理想深度不变。未模拟红外材质。",raw,rgb)

    for fault,want,note in (
        ("深度窄缺口","CHECK","4 像素宽的连续缺测带，落在分块边界"),
        ("孤立近点","CHECK","远背景突然返回一个 799 mm 近点，不能据此选路"),
        ("地面无回波","CHECK","局部深度失效。可见光阴影与双目缺测分开测"),
        ("地面异常低","CHECK","延长一块地面回波，模拟落差或严重匹配错误"),
        ("深度饱和","CHECK","65535 哨兵值不能作有效远距离"),
        ("散落缺测","CLEAR","每帧随机约 3% 深度缺失，固定种子"),
    ):
        for i in range(12 if fault=="散落缺测" else 1):
            yield Trial("故障注入",fault,want,note,corrupt(base.copy(),fault,i),base_rgb)
    masked,photo = exposure(Scene(.87,0.,.32,.012))
    yield Trial("故障注入","细杆被缺口盖住","CHECK","物体仍在，深度被窄缺口遮住，禁止放行",
                corrupt(masked,"深度窄缺口"),photo)
    for title,region,scale,desc in (
        ("近地盲区",np.s_[266:284,154:211],0,"缺测位于原先的三道竖直门下方"),
        ("近地低回波",np.s_[266:284,154:211],1.3,"地面投影处多出约 12 cm 的落差"),
        ("中央遮挡",np.s_[:,96:288],0,"中央一半图像完全没有深度"),
        ("全帧丢失",np.s_[:,:],0,"没有任何有效深度"),
    ):
        raw=base.copy()
        raw[region] = np.rint(raw[region]*scale).astype(np.uint16)
        yield Trial("故障注入",title,"CHECK",desc,raw,base_rgb)
    yield Trial("故障注入","整墙无地面","CHECK","一整块有读数的竖直面，没有可验证的地面",
                np.full_like(base,2000))
    for n in (1,2,3):
        for seed in range(10):
            rng=np.random.default_rng(3200+n*59+seed)
            u,v = int(rng.integers(158,224)),int(rng.integers(148,173))
            raw=base.copy()
            raw[v:v+n,u:u+n]=int(rng.integers(500,925))
            yield Trial("故障注入","散斑 %d×%d"%(n,n),"CHECK","不同位置与距离的假近点，保留原始危险信号",raw,base_rgb)
    for i in range(16):
        raw,rgb=virtual_camera(replace(clear,spikes=True),0.,i)
        yield Trial("测深误差","远距脉冲","CLEAR","深度超过 3.15 m 的零星像素再加 380 mm",raw,rgb)
        raw=base.copy()
        random=np.random.default_rng(553+i)
        far=raw>3150
        raw[far]=np.clip(raw[far].astype(float)+random.normal(0.,220,far.sum()),1700,9000).astype(np.uint16)
        yield Trial("测深误差","远距双向抖动","CLEAR","远处测量增减，但仍位于危险距离之外",raw,base_rgb)
        yield Trial("测深误差","双目误差与步态","CLEAR","空场，叠加视差扰动、量化、遮挡与姿态起伏",
                    *virtual_camera(replace(clear,gait=True,stereo_noise=True),i*.01,i,current_pose=RobotPose()))
    for h,f in ((.08,.85),(.10,.85),(.10,.99),(.10,1.),(.12,.99),(.33,.99),(.35,1.01)):
        for i in range(16):
            sc=Scene(f,0.,h,.16,gait=True)
            want="BLOCK" if h>=.10 and f<=1. else "CLEAR"
            yield Trial("步态边界","%d cm 高 · %d cm 远"%(round(h*100),round(f*100)),want,
                        "固定机身位置，16 个相位。俯仰 ±3°、横滚 ±1.5°、光心高度 ±1.2 cm",
                        *virtual_camera(sc,i*.01,i,current_pose=RobotPose()))
    for tilt in (-4.,3.,6.,7.9,8.5,11.):
        yield Trial("姿态","俯仰 %+.1f°"%tilt,"CLEAR" if abs(tilt)<8. else "CHECK",
                    "真实渲染姿态与名义估计分开，地面拟合允许斜率上限为 8°",
                    *exposure(clear,mount=replace(CAL,pitch_down_deg=tilt)))
    for tag,sc,expected in (("空地",clear,"CLEAR"),("箱体",Scene(.86,0.,.34,.18),"BLOCK"),
                            ("细杆",Scene(.87,0.,.32,.012),"BLOCK")):
        k=SYNTHETIC_WIDE
        raw,rgb=exposure(sc,k)
        yield Trial("宽幅相机","848×480 · "+tag,expected,
                    "使用日志中的分辨率和假设的焦距 450 px，仅用于检验几何兼容性",raw,rgb,k)
        for i in range(8):
            yield Trial("宽幅相机","双目遮挡 · "+tag,expected,
                        "额外加入视差抖动与深度边缘空洞。检出但覆盖不足时按复核计",
                        stereo_observation(raw,i,k),rgb,k)
    for f,mount,label,want in ((.86,replace(CAL,yaw_right_deg=-3.),"偏航 −3°","BLOCK"),
                               (.99,replace(CAL,camera_forward_m=-.12),"后移 2 cm","BLOCK"),
                               (1.01,replace(CAL,camera_forward_m=-.08),"前移 2 cm","CLEAR")):
        sc=near_stool_layout(True)
        sc.objects[STOOLS[-1],X]=2.15-f-.27
        raw,rgb=exposure(sc,K,mount,RobotPose(*STATIONS["近凳起点"]))
        for cal,key in ((CAL,"未修正"),(mount,"参数对齐")):
            yield Trial("外参对照",label+" · "+key,want,
                        "同一深度帧换用两套外参。凳面前缘约 %.2f m，选择方向只代表候选"%f,
                        raw,rgb,K,cal,select_side=True)
    # Deliberate non-identifiability control: identical frames, different truths.
    yield Trial("观测极限","透明目标只回背景","BLOCK",
                "用完全相同的空地深度模拟透射。深度单独无法区分这两个世界，需独立传感器",
                base.copy())
    yield Trial("观测极限","假目标成片返回","CLEAR",
                "用与实物相同的 12 cm 箱体深度模拟持续错误匹配。单帧无法识别来源",
                exposure(Scene(.88,0.,.12,.16))[0])


    # Independent sweeps: positions, ground-relative poses, lighting and
    # disparity seeds are not used for hyperparameter selection.
    rng=np.random.default_rng(20263201)
    for tag,want in (("空地与侧物","CLEAR"),("正前障碍","BLOCK"),("细柱","BLOCK"),("矮块","CLEAR")):
        for i in range(32):
            f=float(rng.uniform(.68,.97))
            x=float(rng.uniform(-.16,.16))
            height=float(rng.uniform(.135,.44))
            w=float(rng.uniform(.07,.23))
            if tag=="空地与侧物":
                x=float(rng.choice((-1,1))*rng.uniform(.44,.70))
            if tag=="细柱":
                w=float(rng.uniform(.009,.024))
            if tag=="矮块":
                height=float(rng.uniform(.04,.075))
            mount=replace(CAL,camera_height_m=.40+float(rng.uniform(-.014,.014)),
                          pitch_down_deg=float(rng.uniform(-3.2,3.2)),
                          roll_right_down_deg=float(rng.uniform(-2.,2.)))
            sc=Scene(f,x,height,w)
            sc.objects=from_layout(sc)
            sc.objects[LIGHTS,POWER]=rng.uniform(.12,1.4,3)
            raw,rgb=exposure(sc,K,mount)
            if i%2:
                raw=stereo_observation(raw,7510+i)
            if i%4>=2:
                raw=corrupt(raw,"散落缺测",9250+i)
            yield Trial("随机复测",tag,want,
                        "固定种子 20263201，随机摆位、姿态与布光。各半叠加双目误差或 3% 零散缺测",
                        raw,rgb)


def recorded(file, cfg, front):
    """Stream the original synchronized depth, never replay any command channel."""
    with file.open("rb") as fh:
        header=read_meta(fh)
        if not header or header.get("format") != FORMAT:
            raise ValueError("文件不是 Lite3 的 .l3cap 录制")
        cal=(Calibration.from_json(cfg) if cfg else
             Calibration(**header["calibration"]) if header.get("calibration") else None)
        key=None
        last=0
        for meta, image, info in frames(fh):
            k=Intrinsics.from_camera_info(info)
            if key is None:
                key=(k,image.header.frame_id)
            if key != (k,image.header.frame_id) or not image.header.frame_id:
                raise ValueError("录制的内参或相机坐标系不一致，请分段采集")
            stamp=meta["stamp_ns"]
            if not isinstance(stamp,int) or stamp<=last:
                raise ValueError("帧时间戳重复或倒退")
            last=stamp
            raw=read_depth_mm(image)
            want="NONE" if front is None or cal is None else "BLOCK" if 0<front<=1 else "CLEAR"
            desc=("原始深度与同帧内参。未标注场景，不计算误停或漏检" if front is None else
                  "用户标注空地，机器与背景应保持静止" if not front else
                  "用户标注正前方纸箱，前缘距机身 %.3f 米。请核对实物与参考位置"%front)
            yield Trial("录像回放","原始录制",want,desc,raw,None,k,cal,stamp,"recording")
        if key is None:
            raise ValueError("录制中没有完整深度帧")
        if front is not None and cal is not None:
            # Independent ideal reference; no hidden scene information feeds the detector.
            sc=Scene(front,0.,.3,.3) if front else Scene(height=0.)
            k=key[0]
            yield Trial("同参数模拟","理想参照",want,
                        "虚拟木地板与标称几何，使用录制里的分辨率、内参和安装值。材质、背景与现场可能不同",
                        *exposure(sc,k,cal),k,cal,source="reference")


def probe(raw, k, cal, target):
    """Compare the centre patch of a known front face. Do not gate on measured range."""
    rr,rf,ru=_rays(k,cal)
    dist=np.divide(target-cal.camera_forward_m,rf,out=np.zeros_like(rf),where=rf>0)
    r=cal.camera_right_m+dist*rr
    h=cal.camera_height_m+dist*ru
    roi=(dist>0)&(np.abs(r)<.060)&(h>.100)&(h<.200)
    use=roi&(raw>0)&(raw<65535)
    count=int(roi.sum())
    seen=int(use.sum())
    ratio=round(seen/count,5) if count else None
    if seen<16 or seen<.50*count:
        return ratio,None,None
    measured=cal.camera_forward_m+rf[use]*(raw[use].astype(float)*.001)
    med=float(np.median(measured))
    return ratio,round(med,5),round(1000*(med-target),2)


def evaluate(trials, target=None, baseline=None):
    rows, pictures, counts = [], {}, Counter()
    previous=None
    for i,t in enumerate(trials):
        key=t.group+" / "+t.name
        n=counts[key]
        counts[key]+=1
        raw,k=t.raw,t.k
        good=(raw>0)&(raw<65535)
        fraction=float(good.mean())
        old=None
        if baseline is not None and n<len(baseline.get(key,())):
            sha,code=baseline[key][n]
            digest=hashlib.sha256(raw.astype("<u2",copy=False).tobytes())
            digest.update(repr((asdict(k),asdict(t.cal))).encode())
            if digest.hexdigest()[:24]==sha:
                old=code
        a=None
        side=""
        tilt=coverage=intercept=None
        detected=0
        if t.cal is not None:
            image,info=camera_messages(raw,i,k)
            _,_,a=inspect_pair(image,info,t.cal)
            # Same acceptance condition as an armed detour; not a velocity request.
            ok=DetourGuard(0.).accepts(a)
            action="CHECK" if not ok else "BLOCK" if a.state=="DANGER" else "CLEAR"
            problem=a.coverage_problem or a.reason
            reason=REASONS.get(problem,problem)
            detected=int(a.obstacle_mask.sum())
            if t.select_side and ok and a.state=="DANGER":
                nav=LocalDetour(t.cal,.45,.27)
                nav.update(raw,k,a,Pose(0.,0.,0.),0.)
                side={-1:"左",1:"右",0:"无"}[nav.side]
            if a.ground_plane is not None:
                p=a.ground_plane
                tilt=round(math.degrees(math.atan(math.hypot(p.a,p.b))),3)
                intercept=round(p.c*1000,1)
            if a.coverage_mask.any():
                coverage=round(float(good[a.coverage_mask].mean()),5)
        else:
            action="NONE"
            reason="无安装标定，仅统计原始图像"
        elapsed=change=roi=median=error=None
        if t.source=="recording":
            if previous is not None:
                stamp,prev=previous
                elapsed=round((t.stamp-stamp)/1e6,2)
                both=good&(prev>0)&(prev<65535)
                if both.any():
                    change=round(float(np.percentile(np.abs(raw[both].astype(np.int32)-prev[both]),95)),1)
            previous=(t.stamp,raw)
        if target and t.cal:
            roi,median,error=probe(raw,k,t.cal,target)
        row=dict(index=i+1,group=t.group,case=t.name,sample=n+1,source=t.source,
                 truth=t.expected,prior=old,action=action,signal=a.state if a else "",
                 reason=reason,side=side,frame_ns=t.stamp or None,interval_ms=elapsed,
                 width=k.width,height=k.height,fx=k.fx,fy=k.fy,cx=k.cx,cy=k.cy,
                 valid_ratio=round(fraction,5),gate_valid_ratio=coverage,plane_deg=tilt,
                 plane_intercept_mm=intercept,hit_pixels=detected,
                 hit_forward_m=round(a.forward_m,5) if a and a.forward_m is not None else None,
                 hit_height_m=round(a.height_m,5) if a and a.height_m is not None else None,
                 abs_change_p95_mm=change,probe_ratio=roi,probe_m=median,probe_error_mm=error,
                 display="gray" if t.rgb is None else "rgb",note=t.note)
        rows.append(row)
        # Only keep sample previews, not entire recordings, in memory.
        slot=(key,action)
        if slot not in pictures:
            thumb=make_preview(raw,a) if a else display_gray(raw)
            view=Image.fromarray(thumb).convert("RGB")
            view.thumbnail((424,318))
            photo=Image.fromarray(t.rgb) if t.rgb is not None else Image.fromarray(display_gray(raw)).convert("RGB")
            photo.thumbnail((424,318))
            pictures[slot]=(row,photo,view)
    return rows,pictures


def run(folder, capture=None, cfg=None, target=None):
    from trial_report import write_report, summary
    baseline=info=survey=None
    if capture and capture.is_dir():
        if target is not None:
            raise ValueError("整组录像从固定采集顺序读取距离，无需另填目标距离")
        from camera_survey import compare
        rows,pictures,survey=compare(capture,cfg)
    elif capture:
        if target is not None and not (target==0 or .40<=target<=2.50):
            raise ValueError("参考距离请填 0（空地）或 0.40 至 2.50 米")
        with capture.open("rb") as stream:
            header=read_meta(stream)
            if not header or header.get("format")!=FORMAT:
                raise ValueError("不是 Lite3 录制文件")
            cal=(Calibration.from_json(cfg) if cfg else
                 Calibration(**header["calibration"]) if header.get("calibration") else None)
        info=dict(title=capture.name,source="用户指定的标定文件" if cfg else "录制时的内嵌参数",
                  cal=cal,target=target)
        trials=recorded(capture,cfg,target)
    else:
        if cfg is not None or target is not None:
            raise ValueError("指定标定或参考距离时请提供录制文件")
        reference=HERE/"trial_reference.json"
        if reference.is_file():
            baseline=json.loads(reference.read_text(encoding="utf8"))["cases"]
        trials=series()
    if survey is None:
        rows,pictures=evaluate(trials,target,baseline)
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/"逐帧结果.csv").open("x",encoding="utf-8-sig",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(folder,rows,pictures,info,survey)
    main_rows=[r for r in rows if r["source"]!="reference" and r["group"]!="99 cm 偏移试算"]
    print("处理",len(main_rows),"帧，不含参照和试算，单帧判定",dict(Counter(r["action"] for r in main_rows)))
    if not capture:
        totals=summary(rows)
        print("应拦截却判畅通",totals["miss"],"帧，应畅通却被拦截",totals["extra"],"帧")
    print("报告",folder/"相机实验.html")
    return rows


def main():
    parser=argparse.ArgumentParser(description="Lite3 离线压力测试，或对照一段静止深度录像。不会连接实机。")
    parser.add_argument("capture",nargs="?",type=Path)
    parser.add_argument("--config",type=Path,help="录制当时的 lab_calibration.json")
    parser.add_argument("--target-m",type=float,help="正前纸箱距机身前缘的米数，0 为空地，省略为未知场景")
    parser.add_argument("--out",type=Path,help="新建结果目录，不覆盖已有报告")
    parser.add_argument("--prompt",action="store_true",help="拖放后提示输入标签")
    args=parser.parse_args()
    try:
        if args.capture and args.prompt:
            print("只读取本地录像，不发送任何指令。")
            grouped=args.capture.is_dir()
            head_path=args.capture/"empty.l3cap" if grouped else args.capture
            with head_path.open("rb") as file:
                head=read_meta(file)
                if not head or head.get("format")!=FORMAT:
                    raise ValueError("文件不是 .l3cap 录制")
            if not args.config and not head.get("calibration"):
                answer=input("未内嵌安装标定。拖入录制时的 lab_calibration.json，直接回车仅分析深度质量 > ").strip().strip('"')
                if answer:
                    args.config=Path(answer)
            if not grouped and (args.config or head.get("calibration")):
                print("整段静止、平地、无其他障碍时才填写标签。纸箱正面朝向机器，置于中线，宽高各约 30 cm。")
                answer=input("输入空地 0 或纸箱距机身前缘的厘米数（如 90）。其他场景直接回车 > ").strip()
                if answer:
                    args.target_m=float(answer)/100.
        label="录像对照" if args.capture else "相机实验"
        root=args.capture.resolve().parent if args.capture else SIM_ROOT/"实验结果"
        output=args.out or root/(label+datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
        print("正在离线计算…",flush=True)
        run(output,args.capture,args.config,args.target_m)
        if args.prompt and sys.platform=="win32":
            import os
            os.startfile(str((output/"相机实验.html").resolve()))
    except (OSError,ValueError,TypeError,EOFError,KeyError,zlib.error,RuntimeError) as exc:
        parser.exit(1,"实验未完成，{}\n".format(exc))


if __name__=="__main__":
    main()
