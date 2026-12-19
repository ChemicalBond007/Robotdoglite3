"""Draw measured camera output and a separate, scaled virtual world view."""
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from sim_world import CAL, K, sensor_pose
from lab_camera import render, overview_pose
from corridor_cloud import cloud_records
from depth_filter_5m import display_gray, comparison_image
from horizon_distance import make_preview
from depth_evidence import GAP, DROP, SPECK, FLOOR_GAP, LOW_EDGE, TILT
from scene_objects import LIGHTS, VISIBLE, X, Y, Z


W, H = 1144, 504
WORLD_RECT = (12, 43, 560, 454)
CAM_RECT = (584, 43, 1132, 454)
CAM_MODES = ("彩色相机", "表盘识别", "赛场视觉", "三维通道避障", "原始深度", "5 米滤波", "滤波修正标记", "三维点云", "任务地图")


@lru_cache(maxsize=16)
def font(size, bold=False):
    for file in (("msyhbd.ttc" if bold else "msyh.ttc"), "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            pass
    return ImageFont.load_default()


def world_view(sim, points=False, yaw=.62, orbit=None, focus_id=0, pick_frame=None, interactive=False,
               presentation=None, size=(528,396)):
    robot, gait = presentation or (sim.robot_pose, sim.motion)
    pose = overview_pose(robot, yaw,sim.scene.contest,orbit)
    w, h = size
    focus = (orbit.focal if orbit is not None else 374.)*w/528
    centre = np.array([(w-1)/2, (h-1)/2])
    def project(world):
        optical = (world-pose[0]) @ pose[1:].T
        return centre + focus*optical[..., :2]/np.maximum(optical[..., 2:3], .001), optical[...,2]

    if points:
        image = Image.new("RGB", (w,h), "#17262d")
        draw = ImageDraw.Draw(image)
        records = cloud_records(sim.raw, K, sim.result)
        sensor = sensor_pose(sim.scene, sim.travelled, robot)
        optical = np.column_stack((records["x"], records["y"], records["z"]))
        world = optical @ sensor[1:] + sensor[0]
        xy, distance = project(world)
        visible = ((distance>.05) & (xy[:,0]>=0) & (xy[:,0]<w) & (xy[:,1]>=0) & (xy[:,1]<h))
        for color, ink in ((0xA1AAB2,"#9bb1af"),(0x37C5A9,"#58cdb4"),(0xFF4454,"#ff626f")):
            coords = xy[visible & (records["rgb"]==color)].astype(int)
            draw.point([tuple(p) for p in coords.tolist()],fill=ink)
    else:
        scale = 1. if interactive else 1.5
        render_size = (round(w*scale),round(h*scale))
        film = tuple((d-1)/2 for d in render_size)
        ids=np.zeros(render_size[::-1],np.uint8) if pick_frame is not None else None
        rgb,_ = render(sim.scene, robot, render_size, (focus*scale,focus*scale,*film), pose,
                       external=True,motion=gait,quality=not interactive,owner_map=ids)
        if ids is not None:
            pick_frame["ids"]=ids
            if focus_id:
                mask=ids==focus_id
                pad=np.pad(mask,1)
                edge=mask & ~(pad[:-2,1:-1]&pad[2:,1:-1]&pad[1:-1,:-2]&pad[1:-1,2:])
                rgb[edge]=(95,238,194)
        image = Image.fromarray(rgb)
        if render_size!=size:
            image=image.resize(size,Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        if focus_id in LIGHTS and sim.scene.objects is not None:
            lamp = sim.scene.objects[focus_id]
            if lamp[VISIBLE]:
                pt, distance = project(lamp[X:Z+1])
                foot, below = project(np.array([lamp[X],lamp[Y],.012]))
                if distance > .05 and below > .05 and -w < foot[0] < 2*w and -h < foot[1] < 2*h:
                    for part in np.arange(.04,1.,.05):
                        a = pt+(foot-pt)*part
                        b = pt+(foot-pt)*(part+.023)
                        draw.line((*a,*b),fill="#ffdc85",width=1)
                    x,y = foot
                    draw.ellipse((x-6,y-3,x+6,y+3),outline="#ffdc85",width=2)
        if orbit is not None and orbit.lighting and sim.scene.objects is not None:
            # Fixed-size handles make distant panels easy to drag even when edge-on.
            for key in LIGHTS:
                lamp=sim.scene.objects[key]
                if not lamp[VISIBLE]:
                    continue
                (x,y),depth=project(lamp[X:Z+1])
                if depth<=.05 or not (0<=x<w and 0<=y<h):
                    continue
                x,y=round(x),max(12,round(y)-18)
                active=key==focus_id
                ink="#ffdc85" if active else "#d0f4ff"
                draw.line((x,y+9,x,y+18),fill=ink,width=2)
                draw.ellipse((x-10,y-10,x+10,y+10),fill=ink if active else "#142b36",outline=ink)
                draw.text((x,y),str(key-LIGHTS.start+1),font=font(13,True),anchor="mm",
                          fill="#142b36" if active else ink)
                if ids is not None:
                    radius=round(12*scale)
                    x,y=round(x*scale),round(y*scale)
                    l,r=max(0,x-radius),min(ids.shape[1],x+radius+1)
                    t,b=max(0,y-radius),min(ids.shape[0],y+radius+1)
                    ys,xs=np.ogrid[t:b,l:r]
                    ids[t:b,l:r][(xs-x)**2+(ys-y)**2<=radius**2]=key
    gate,depth = project(robot.to_world((CAL.half_width_m, 1., .01)))
    if depth > .05 and 0 <= gate[0] < w and 30 <= gate[1] < h:
        x,y = map(int,gate)
        left=x+8 if x+72<w else x-72
        draw.line((x,y,x+(10 if left>x else -10),y-11),fill="#afefdb",width=2)
        draw.rounded_rectangle((left,y-30,left+64,y-10),radius=4,fill="#233a39")
        draw.text((left+5,y-30),"1.00 m",font=font(13,True),fill="#cbf7e8")
    if sim.result.pixel is not None:
        u,v = sim.result.pixel
        z = sim.raw[v,u]*.001
        optical = np.array([(u-K.cx)/K.fx, (v-K.cy)/K.fy, 1.])*z
        sensor = sensor_pose(sim.scene, sim.travelled, sim.robot_pose)
        xy, distance = project(optical @ sensor[1:] + sensor[0])
        if distance > .05 and 0 <= xy[0] < w and 0 <= xy[1] < h:
            x,y = xy
            draw.ellipse((x-4,y-4,x+4,y+4),fill="#fd485b",outline="white",width=1)
    return image


STATE = {"CLEAR":("畅通","#73dfb1"),"DANGER":("危险","#ff7983"),"UNKNOWN":("未知","#ffd280")}
REASONS = {"ground plane unconfirmed":"未确认地面",
           GAP:"通道内有连续深度缺口", DROP:"回波明显低于预计地面",
           SPECK:"孤立近点，无法确认轮廓", FLOOR_GAP:"预计地面有成片缺测",
           LOW_EDGE:"高度贴近 10 厘米，需复核",
           TILT:"按地面校正后通道内可能有障碍",
           "insufficient depth coverage of path":"通道有效深度不足",
           "observed path clear":"已观测通道内没有达到阈值的点",
           "obstacle in straight path":"前方 1 米内有障碍",
           "1 m gate outside depth field of view":"一米通道超出相机视野",
           "near path gate outside depth field of view":"近处通道超出相机视野",
           "no visible samples on path gate":"通道内缺少深度样本",
           "gate behind or across camera plane":"相机角度无法覆盖通道"}


def stop_text(sim):
    if sim.can_retreat:
        if sim.result.coverage_problem:
            return REASONS.get(sim.result.coverage_problem,"前方需复核")
        if sim.result.state=="DANGER":
            return "前方有障碍"
        if sim.result.state=="CLEAR":
            return "等待手动调整"
        return "未确认地面"
    reason=sim.guard.reason
    if reason.startswith("三维通道"):
        # Keep the original reason even after the operator clears a fault.
        problem=reason.partition("：")[2]
        if problem.startswith("F "):
            return "前方 " + problem.split()[1] + " 米有障碍"
        return REASONS.get(problem,reason)
    if reason=="两侧均无可用通道":
        return getattr(sim.navigator,"blocked_by","两侧均无可用通道")
    if "imu" in reason:
        return "IMU 数据中断" if "中断" in reason else "未收到有效的 IMU 数据"
    return reason


def route_text(sim):
    nav=sim.navigator
    if sim.can_retreat:
        return "前进受限"
    if sim.guard.state=="STOPPED":
        return "到点停车" if nav and nav.arrived else "已锁停"
    if sim.guard.state=="WAITING":
        return "起点预览" if not sim.frame else "等待传感器就绪"
    if getattr(nav,"start_hit",None) is not None:
        return "静止复核障碍"
    if not nav:
        return "遇障停车"
    if nav.settle_pose is not None:
        return "等待机身停稳"
    side={-1:"左",1:"右"}.get(nav.side)
    if side and nav.phase in ("LOOK_OUT","OUT","BEND","OUTER","FACE_ROUTE","PASS"):
        return f"{nav.descriptions[nav.phase]}  ·  目标{side}偏 {abs(nav.lane):.2f} m"
    return nav.descriptions[nav.phase]


def camera_view(sim, mode, cloud_yaw=.62):
    if mode=="任务地图":
        img=Image.new("RGB",(548,411),"#13242d")
        draw=ImageDraw.Draw(img)
        if not sim.navigator:
            draw.text((274,205),"请选择「自动绕障」或短程任务查看地图",font=font(18),fill="#d5e7e5",anchor="mm")
            return img
        nav=sim.navigator
        data=nav.map_rgb(preview=(sim.raw,K,sim.result))
        img.paste(Image.fromarray(data).resize((482,402),Image.Resampling.NEAREST),(33,4))
        for y in range(5):
            draw.text((4,356-80*y),f"{y}m",font=font(12),fill="#c7d8d9",anchor="lm")
        legend=[("未知","#9db3bd"),("地面","#85abb5"),("障碍","#f88b4f"),
                ("规划","#64b7ff"),("轨迹","#40e8c2")]
        if nav.goal is not None:
            legend.append(("目标","#fdd56a"))
        for i,(label,ink) in enumerate(legend):
            draw.text((round(27+494*(i+.5)/len(legend)),391),label,fill=ink,font=font(14,True),anchor="mm")
        if sim.guard.state=="STOPPED" and not nav.arrived:
            draw.rounded_rectangle((46,17,501,51),radius=6,fill="#391f29")
            draw.text((274,34),stop_text(sim)[:27],font=font(15,True),fill="#ffabb1",anchor="mm")
        return img
    if mode == "赛场视觉":
        image=Image.fromarray(sim.rgb).copy()
        draw=ImageDraw.Draw(image)
        for target in sim.vision_targets:
            l,t,r,b=target.box
            ink={"绿色长条":"#53f5ac","红色长条":"#ff7c75","锥桶":"#ffbd54"}.get(target.label,"#61ebed")
            draw.rectangle(target.box,outline=ink,width=2)
            label=target.description
            if target.label in "ABCD":
                label=target.label
            x=min(l,max(0,image.width-round(font(15).getlength(label))-6))
            y=max(0,t-19)
            draw.rectangle((x,y,x+int(font(15).getlength(label))+5,y+18),fill="#15292e")
            draw.text((x+2,y+1),label,font=font(15),fill=ink,anchor="lt")
        return image
    if mode == "表盘识别":
        image = Image.fromarray(sim.rgb).copy()
        draw = ImageDraw.Draw(image)
        inks = {"偏低":"#ffd743","正常":"#46e5a6","偏高":"#ff685d","无法确认":"#c0ccd3"}
        for i,item in enumerate(sim.gauge_readings,1):
            ink = inks[item.state]
            draw.rectangle(item.box,outline=ink,width=1)
            if item.tip:
                draw.line([item.centre,item.tip],fill="#13cfe8",width=1)
            x,y = item.box[:2]
            label = f"{i} {item.state}"
            fs = 17 if sim.rgb.shape[1]>K.width else 11
            y = max(0,y-fs-3)
            draw.rectangle((x,y,x+int(font(fs).getlength(label))+4,y+fs+2),fill="#182729")
            draw.text((x+2,y+1),label,font=font(fs),fill=ink,anchor="lt")
        return image
    if mode == "彩色相机":
        return Image.fromarray(sim.rgb)
    if mode == "三维通道避障":
        return Image.fromarray(make_preview(sim.raw,sim.result))
    if mode == "原始深度":
        return Image.fromarray(sim.filtered[0]).convert("RGB")
    if mode == "5 米滤波":
        return Image.fromarray(display_gray(sim.filtered[1])).convert("RGB")
    if mode == "滤波修正标记":
        # Show the annotated half produced by the deployed filter preview.
        sampled = [values[::2, ::2] for values in sim.filtered]
        annotated = comparison_image(*sampled)[:, :sampled[0].shape[1]]
        return Image.fromarray(annotated)
    if mode == "三维点云":
        return world_view(sim,points=True,yaw=cloud_yaw)
    raise ValueError(f"未知的显示功能 {mode}")


def pick_pixel(x,y,mode):
    l,t,r,b = CAM_RECT
    if mode == "三维点云" or not (l <= x < r and t <= y < b):
        return None
    step = 2 if mode in ("三维通道避障","滤波修正标记") else 1
    u = int((x-l)/(r-l)*((K.width+step-1)//step))*step
    v = int((y-t)/(b-t)*((K.height+step-1)//step))*step
    return u,v


def view_caption(sim,mode,selected):
    if mode=="任务地图":
        if not sim.navigator:
            return "地图由深度观测和里程计生成"
        nav=sim.navigator
        goal=f" / {nav.goal:.2f}" if nav.goal is not None else ""
        return f"前进 {nav.y:.2f}{goal} m    横偏 {nav.x:+.2f} m    航向 {nav.heading:+.1f}°    每格 1 m"
    if mode=="赛场视觉":
        memo="  ".join(f"{k} {v}" for k,v in sorted(sim.inspections.items())) or "待巡检"
        abnormal="、".join(k for k,v in sorted(sim.inspections.items()) if v in ("偏低","偏高"))
        return f"巡检记录   {memo}"+(f"    ·    红条送 {abnormal} 区" if abnormal else "")
    if mode == "表盘识别":
        readings = sim.gauge_readings
        if not readings:
            return "未检出表盘 · 选择「表盘巡检台」场景，或调整机器狗的朝向和距离"
        normal = "、".join(str(i) for i,reading in enumerate(readings,1) if reading.state=="正常")
        extra = "编号按当前画面顺序"
        if selected is not None:
            u,v = selected
            mm = sim.raw[v,u]
            extra = f"选点深度 {mm*.001:.2f} m" if mm else "选点深度缺测"
        return f"检出 {len(readings)} 块    正常（绿区）：{normal or '无'}    ·    {extra}"
    if mode in ("原始深度","5 米滤波","滤波修正标记"):
        if selected is not None:
            u,v = selected
            raw = sim.raw[v,u]
            gray,filtered,removed,corrected = sim.filtered
            change = "缺测" if raw in (0,65535) else "截除" if removed[v,u] else "修正" if corrected[v,u] else "保留"
            return f"选点   原始 {raw} mm   ·   灰度 {gray[v,u]}   ·   滤后 {filtered[v,u]} mm   ·   {change}"
        if mode == "滤波修正标记":
            return f"粉色  截除 {sim.filtered[2].sum()} 像素     青色  修正 {sim.filtered[3].sum()} 像素"
        return "点击像素可读原始深度、灰度和滤后深度。显示量程 0–5 m。"
    if selected is not None and mode != "三维点云":
        point = sim.measure(*selected)
        if point is None:
            return "选点无有效三维测量"
        forward,right,height = point
        return f"选点   前向 {forward:.2f} m   ·   右向 {right:+.2f} m   ·   离地 {height:.2f} m"
    if mode == "三维点云":
        return "在此处左右拖动可旋转点云。青色为通道内点，红色为障碍点。"
    if mode == "三维通道避障":
        if sim.result.coverage_problem or sim.result.state=="UNKNOWN":
            problem=sim.result.coverage_problem or sim.result.reason
            label=REASONS.get(problem,problem)
            marked=sim.result.review_mask
            return label+("    ·    橙色标出待复核区域" if marked is not None and marked.any() else "    ·    暂不能确认通行")
        if sim.result.pixel is not None:
            return (f"触发点   前向 {sim.result.forward_m:.2f} m   ·   "
                    f"右向 {sim.result.right_m:+.2f} m   ·   离地 {sim.result.height_m:.2f} m")
        return "青色为通道内点，红色为危险点。停车阈值为前方 1 m、离地 10 cm。"
    return "点击画面中的物体可读取前向距离、横向偏移和离地高度。"


def dashboard_image(sim,mode,selected=None,yaw=.62,cloud_yaw=.62,orbit=None,focus_id=0,pick_frame=None,
                    interactive=False,presentation=None,camera_cache=None):
    out = Image.new("RGB",(W,H),"#0d1925")
    draw = ImageDraw.Draw(out)
    muted = "#adc4d4"
    def text(x,y,value,size=16,ink="#e7f1ed",bold=False):
        draw.text((x,y),value,font=font(size,bold),fill=ink,anchor="lt")
    l,t,r,b = WORLD_RECT
    draw.rectangle((r+8,0,r+16,H),fill="#09111b")
    text(l,12,"01  /  WORLD",15,"#5de5b2",True)
    text(l+116,10,"大型组赛场" if sim.scene.contest else "实验室视角",18,bold=True)
    if orbit is not None and orbit.lighting:
        text(r-191,16,"左键拖灯 · 再点「布光」返回",14,muted)
    out.paste(world_view(sim,yaw=yaw,orbit=orbit,focus_id=focus_id,pick_frame=pick_frame,
                         interactive=interactive,presentation=presentation,size=(r-l,b-t)),(l,t))
    robot = presentation[0] if presentation else sim.robot_pose
    text(l,472,f"机器狗   X {robot.right:+.2f} m    Y {robot.forward:+.2f} m    朝向 {robot.heading_deg:+.0f}°",15,muted)
    l,t,r,b = CAM_RECT
    text(l,12,"02  /  VIEW",15,"#74cfff",True)
    text(l+99,10,mode,18,bold=True)
    if mode=="任务地图" and sim.navigator:
        status=route_text(sim)
        ink="#ffd280" if sim.can_retreat else "#ff7983" if status=="已锁停" else "#73dfb1"
        draw.text((r,15),status,font=font(16,True),fill=ink,anchor="rt")
    if mode=="三维通道避障":
        state,color = STATE[sim.result.state]
        if sim.result.coverage_problem:
            state,color="需复核","#ffd280"
        if sim.can_retreat:
            state,color="前进受限 · "+stop_text(sim),"#ffd280"
        elif sim.guard.state=="STOPPED" and not (sim.navigator and sim.navigator.arrived):
            state,color="锁停 · "+stop_text(sim)[:21],"#ff7983"
        elif sim.navigator and sim.navigator.side:
            state=route_text(sim)+"  ·  "+state
        draw.text((r,15),state[:21],font=font(15,True),fill=color,anchor="rt")
    if camera_cache is None:
        camera_cache = {}
    if (camera_cache.get("rgb") is not sim.rgb or camera_cache.get("mode")!=mode or
            camera_cache.get("yaw")!=cloud_yaw or
            (mode=="任务地图" and camera_cache.get("nav") is not sim.navigator)):
        view = camera_view(sim,mode,cloud_yaw)
        sampling = Image.Resampling.BILINEAR if mode in ("彩色相机","表盘识别","赛场视觉") else Image.Resampling.NEAREST
        camera_cache.update(rgb=sim.rgb,mode=mode,yaw=cloud_yaw,nav=sim.navigator,image=view.resize((r-l,b-t),sampling))
    out.paste(camera_cache["image"],(l,t))
    if mode not in ("三维点云","任务地图") and selected is not None:
        u,v = selected
        x,y = l+(u+.5)*(r-l)/K.width,t+(v+.5)*(b-t)/K.height
        draw.ellipse((x-5,y-5,x+5,y+5),outline="#ffdf7d",width=2)
    text(l,472,view_caption(sim,mode,selected),15,muted)
    return out
