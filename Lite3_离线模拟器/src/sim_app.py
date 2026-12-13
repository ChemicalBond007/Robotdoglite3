"""Interactive local simulator. No ROS installation or robot connection needed."""
from dataclasses import replace
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import time
import math
import subprocess

from PIL import Image, ImageTk
from sim_world import DT, Experiment, PRESETS, RobotPose, near_stool_layout
from sim_views import CAM_MODES, CAM_RECT, H, W, WORLD_RECT, dashboard_image, pick_pixel, route_text, stop_text
from gauge_reader import report
from gauge_board import STATIONS
from lab_camera import Orbit, overview_pose
from playback import Playback
from lab_mission import TASKS
from scene_objects import (from_layout,DOG,STOOL,STOOLS,DIALS,CONES,TABLE,BARS,
                           VISIBLE,X,Y,Z,WIDTH,HEIGHT,LIGHTS,default_lights,light_bounds)
from object_panel import ObjectPanel
import numpy as np
from random import Random


BG="#edf2f0"
LAYOUTS={("六表巡检" if n=="表盘巡检台" else "赛场标准布置" if n=="大型组赛场" else n):n for n in PRESETS}
DRIVE_KEYS=set("wasdqe")
LAB_MODES={v[0]:k for k,v in TASKS.items()}


class SimulatorWindow:
    def __init__(self,root):
        self.root=root
        root.title("Lite3 · 视觉模拟器")
        root.configure(bg=BG)
        root.geometry(f"{min(1360,root.winfo_screenwidth()-30)}x{min(855,root.winfo_screenheight()-65)}")
        root.minsize(890,635)
        style=ttk.Style(root)
        style.theme_use("clam")
        style.configure(".",font=("Microsoft YaHei UI",10),background=BG,foreground="#1e373a")
        style.configure("Treeview",rowheight=23,fieldbackground="#ffffff",background="#ffffff")
        style.map("Treeview",background=[("selected","#d4ece4")],foreground=[("selected","#154b40")])
        style.configure("Strong.TLabel",font=("Microsoft YaHei UI",11,"bold"))
        style.configure("Hint.TLabel",foreground="#456568",font=("Microsoft YaHei UI",9))
        style.configure("Drive.TButton",foreground="white",background="#176e5b",padding=(9,4))
        style.map("Drive.TButton",background=[("active","#135c4d")])
        sc=replace(PRESETS["单障绕行"])
        sc.objects=from_layout(sc)
        self.lighting={True:default_lights(True)}
        self.sim=Experiment(sc,avoid=True)
        self.playback=Playback(self.sim)
        self.camera_cache={}
        self.orbit=Orbit()
        self.cloud_yaw=.62
        self.pick_frame={}
        self.selected=None
        self.pressed=set()
        self.pending_keys=set()
        self.pointer=None
        self.mouse_turn=0.
        self.playing=False
        self.dirty=True
        self.voice=None
        self.last_report=None
        self.last_paint=0.
        self.animating=False
        self.display_scale=1.
        self.offset=(0,0)
        self.cam_mode=tk.StringVar(value="三维通道避障")
        self.environment=tk.StringVar(value="实验室")
        self.layout=tk.StringVar(value="单障绕行")
        self.drive_mode=tk.StringVar(value="自动绕障")
        self.station=tk.StringVar(value="默认起点")
        root.columnconfigure(0,weight=1)
        root.rowconfigure(1,weight=1)
        bar=ttk.Frame(root,padding=(12,8))
        bar.grid(row=0,column=0,sticky="ew")
        ttk.Label(bar,text="Lite3",font=("Segoe UI",15,"bold")).pack(side="left",padx=(1,12))
        self.combo(bar,"场景",self.environment,("实验室","大型组赛场"),10,self.switch_environment)
        self.combo(bar,"载入布置",self.layout,("近凳绕行",*LAYOUTS),12,self.load_layout)
        self.station_box=self.combo(bar,"机位",self.station,("默认起点",),13,self.goto_station)
        ttk.Button(bar,text="布光",width=5,command=self.lighting_view).pack(side="left",padx=2)
        tools=ttk.Menubutton(bar,text="赛场巡检")
        menu=tk.Menu(tools,tearoff=0)
        menu.add_command(label="重新抽签（重置巡检记录）",command=self.shuffle_field)
        menu.add_command(label="播报已识别的区域和表盘",command=self.speak)
        tools.configure(menu=menu)
        tools.pack(side="left",padx=2)
        right=ttk.Frame(bar)
        right.pack(side="right")
        self.combo(right,"右侧画面",self.cam_mode,CAM_MODES,13,self.change_view)

        self.canvas=tk.Canvas(root,bg="#132529",highlightthickness=0,takefocus=True,height=380)
        self.canvas.grid(row=1,column=0,sticky="nsew",padx=12)
        self.canvas.bind("<Configure>",self.repaint)
        self.canvas.bind("<Button-1>",self.click)
        for button in (2,3):
            self.canvas.bind(f"<ButtonPress-{button}>",lambda e,b=button:self.begin_drag(e,b))
            self.canvas.bind(f"<ButtonRelease-{button}>",self.end_drag)
            self.canvas.bind(f"<B{button}-Motion>",self.drag)
        self.canvas.bind("<B1-Motion>",self.drag)
        self.canvas.bind("<ButtonRelease-1>",self.end_drag)
        self.canvas.bind("<MouseWheel>",self.wheel)
        hints=ttk.Frame(root,padding=(13,3))
        hints.grid(row=2,column=0,sticky="ew")
        ttk.Label(hints,text="WASD 移动   Q / E 或右键拖动转向",style="Hint.TLabel").pack(side="left")
        ttk.Label(hints,text="中键环绕   Shift + 中键平移   滚轮缩放   F 聚焦   Home 跟随",style="Hint.TLabel").pack(side="right")

        self.panel=ObjectPanel(root,self)
        self.panel.frame.grid(row=3,column=0,sticky="ew",padx=13,pady=(2,3))
        foot=ttk.Frame(root,padding=(12,5,12,8))
        foot.grid(row=4,column=0,sticky="ew")
        self.combo(foot,"行走",self.drive_mode,("自动绕障","遇障停车",*LAB_MODES),10,self.change_drive_mode)
        self.go=ttk.Button(foot,text="开始",style="Drive.TButton",command=self.toggle)
        self.go.pack(side="left")
        self.single=ttk.Button(foot,text="单步 0.1 秒",command=self.single_step)
        self.single.pack(side="left",padx=5)
        ttk.Button(foot,text="回到起点",command=self.reset).pack(side="left")
        self.status=ttk.Label(foot,text="",style="Strong.TLabel")
        self.status.pack(side="left",padx=12)
        ttk.Button(foot,text="导出记录",command=self.export_csv).pack(side="right")
        root.bind("<KeyPress>",self.key_down)
        root.bind("<KeyRelease>",self.key_up)
        root.bind("<FocusOut>",self.focus_out)
        self.panel.select(STOOL)
        self.canvas.focus_set()
        self.callback=root.after(20,self.tick)
        root.protocol("WM_DELETE_WINDOW",self.close)

    def combo(self,parent,label,var,options,width,action):
        ttk.Label(parent,text=label).pack(side="left",padx=(5,2))
        box=ttk.Combobox(parent,textvariable=var,values=options,state="readonly",width=width)
        box.pack(side="left",padx=(1,4))
        box.bind("<<ComboboxSelected>>",action)
        return box

    @property
    def bounds(self):
        return ((-4.15,4.15),(-4.55,4.55)) if self.sim.scene.contest else ((-1.22,1.22),(-2.65,4.02))

    def repaint(self,*_):
        self.dirty=True

    def stop_input(self):
        self.playback.freeze()
        self.pressed.clear()
        self.pending_keys.clear()
        self.mouse_turn=0.
        self.pointer=None

    def refresh_objects(self):
        self.playback.freeze()
        sc=self.sim.scene
        visible_dials=np.flatnonzero(sc.objects[list(DIALS),VISIBLE])
        sc.gauges=bool(len(visible_dials))
        sc.gauge_sample=int(visible_dials[0])+1 if len(visible_dials)==1 else 0
        sc.gauge_distances=tuple(float(sc.objects[k,Y])+.10 for k in DIALS)
        self.sim.refresh_board(geometry_changed=True)
        if self.sim.guard.state=="STOPPED":
            self.playing=False
        self.panel.sync_list()
        self.repaint()

    def toggle_object(self,key):
        p=self.sim.scene.objects[key]
        p[VISIBLE]=not p[VISIBLE]
        if key in LIGHTS:
            self.refresh_lighting()
            self.panel.sync_list()
        else:
            self.refresh_objects()
            self.layout.set("自定义")
        self.panel.build_fields()

    def refresh_lighting(self):
        # Redisplay the same exposure. A lighting edit must not move the robot,
        # feed duplicate measurements to the planner or reset its route.
        self.playback.freeze()
        self.sim.refresh_board()
        self.panel.update_values()
        self.repaint()

    def reset_light(self):
        scene=self.sim.scene
        key=self.panel.key
        scene.objects[key]=default_lights(scene.contest)[key-LIGHTS.start]
        self.refresh_lighting()
        self.panel.sync_list()
        self.panel.build_fields()

    def lighting_view(self):
        self.stop_input()
        self.playing=False
        if self.orbit.lighting:
            self.orbit=Orbit()
            self.panel.select(DOG)
        else:
            self.orbit=Orbit.for_lighting(self.sim.scene.contest)
            self.panel.select(LIGHTS.start)
        self.canvas.focus_set()
        self.repaint()

    def property_value(self,field):
        sc=self.sim.scene
        key=self.panel.key
        if key==DOG:
            p=self.sim.robot_pose
            return {X:p.right,Y:p.forward,"heading":p.heading_deg}[field]
        if field=="angle": return sc.gauge_rotations[key-DIALS.start]
        if field=="distance": return float(sc.objects[key,Y])+.10
        return float(sc.objects[key,field])

    def set_property(self,field,value):
        sc=self.sim.scene
        key=self.panel.key
        if key==DOG:
            pose=self.sim.robot_pose
            self.place_robot(RobotPose(value if field==X else pose.right,value if field==Y else pose.forward,
                                      value if field=="heading" else pose.heading_deg))
            return
        if key in LIGHTS:
            sc.objects[key,field]=value
            self.refresh_lighting()
            return
        if field=="angle":
            rotations=list(sc.gauge_rotations)
            rotations[key-DIALS.start]=round(value)%360
            sc.gauge_rotations=tuple(rotations)
        else:
            if field=="distance":
                field,value=Y,value-.10
            if key==TABLE and field in (X,Y):
                # Objects resting on the tabletop move with their support.
                table=sc.objects[TABLE]
                for k in BARS:
                    bar=sc.objects[k]
                    if (abs(bar[Z]-.5)<.002 and abs(bar[X]-table[X])<=.4 and abs(bar[Y]-table[Y])<=.3):
                        bar[field]+=value-table[field]
            sc.objects[key,field]=value
        self.layout.set("自定义")
        self.refresh_objects()
        self.panel.update_values()

    def change_year(self,value):
        self.sim.scene.gauge_year=int(value)
        self.refresh_objects()

    def show_dials(self,only_selected):
        for key in DIALS:
            self.sim.scene.objects[key,VISIBLE]=not only_selected or key==self.panel.key
        self.layout.set("自定义")
        self.refresh_objects()
        self.panel.build_fields()

    def change_face(self,index,value):
        sc=self.sim.scene
        faces=list(sc.contest_dials)
        faces[index]=int(value)-1
        sc.contest_dials=tuple(faces)
        self.sim.inspections.clear()
        self.refresh_objects()

    def sensor_edit(self):
        for field,var in self.panel.sensors.items():
            setattr(self.sim if field=="imu_missing" else self.sim.scene,field,var.get())
        self.refresh_objects()

    def change_view(self,*_):
        self.selected=None
        self.last_report=None
        self.canvas.focus_set()
        self.repaint()

    def switch_environment(self,*_):
        self.stop_input()
        self.playing=False
        scene=self.sim.scene
        self.lighting[scene.contest]=scene.objects[LIGHTS].copy()
        scene.contest=self.environment.get()=="大型组赛场"
        scene.objects[LIGHTS]=self.lighting[scene.contest]
        self.panel.sync_list()
        self.station_box.configure(values=("默认起点",*STATIONS) if scene.contest else ("默认起点",))
        self.station.set("默认起点")
        self.goto_station()
        self.orbit=Orbit()
        self.panel.build_fields()

    def load_layout(self,*_):
        self.stop_input()
        sim=self.sim
        original=sim.scene
        near=self.layout.get()=="近凳绕行"
        if near:
            preset=near_stool_layout(original.contest)
        else:
            preset=replace(PRESETS[LAYOUTS[self.layout.get()]])
            preset.objects=from_layout(preset)
        if self.layout.get()=="空地":
            preset.objects[2:LIGHTS.start,VISIBLE]=0
        preset.objects[LIGHTS]=original.objects[LIGHTS]
        preset.contest=original.contest
        sim.scene=preset
        if near:
            self.cam_mode.set("任务地图" if sim.task else "三维通道避障")
        elif preset.gauges:
            self.cam_mode.set("表盘识别")
        elif self.layout.get()=="赛场标准布置":
            self.cam_mode.set("赛场视觉")
        elif self.cam_mode.get() in ("表盘识别","赛场视觉"):
            self.cam_mode.set("三维通道避障")
        for field,var in self.panel.sensors.items():
            var.set(getattr(preset,field,False))
        self.reset()
        self.panel.sync_list()
        first=next((i for i in range(2,LIGHTS.start) if preset.objects[i,VISIBLE]),DOG)
        self.panel.select(STOOLS[-1] if near else first)
        self.canvas.focus_set()

    def place_robot(self,pose):
        self.playing=False
        self.stop_input()
        self.selected=None
        self.sim.start_pose=pose
        self.sim.reposition()
        self.panel.update_values()
        self.repaint()

    def goto_station(self,*_):
        name=self.station.get()
        coords=(STATIONS["出发区"] if self.sim.scene.contest else (0.,0.,0.)) if name=="默认起点" else STATIONS[name]
        self.place_robot(RobotPose(*coords))
        self.orbit=Orbit()
        self.canvas.focus_set()

    def shuffle_field(self):
        rng=Random()
        sc=self.sim.scene
        dials=[2,3,*rng.sample((0,1,4,5),2)]
        rng.shuffle(dials)
        sc.contest_dials=tuple(dials)
        sc.contest_letters=tuple(rng.sample(range(4),4))
        sc.gauge_rotations=tuple(rng.randrange(24)*15 for _ in range(6))
        for i,(lo,hi) in zip(CONES,((.5,1.4),(-1.25,-.15))):
            sc.objects[i,[X,Y]]=(rng.uniform(lo,hi),rng.uniform(-2.68,-1.88))
        self.sim.inspections.clear()
        self.refresh_objects()
        self.panel.build_fields()

    def reset(self):
        self.stop_input()
        self.playing=False
        self.selected=None
        self.sim.reset()
        self.sim.imu_missing=self.panel.sensors["imu_missing"].get()
        self.sim.record()
        self.panel.update_values()
        self.canvas.focus_set()
        self.repaint()

    def toggle(self):
        if self.sim.guard.state!="STOPPED":
            self.stop_input()
            self.playing=not self.playing
            if self.playing:
                self.sim.step(advance=False)
                self.playing=self.sim.guard.state!="STOPPED"
            self.canvas.focus_set()
            self.repaint()

    def change_drive_mode(self,*_):
        self.stop_input()
        self.playing=False
        task=LAB_MODES.get(self.drive_mode.get())
        self.sim.set_avoid(self.drive_mode.get()=="自动绕障",task)
        if task or (not self.sim.avoid and self.cam_mode.get()=="任务地图"):
            self.cam_mode.set("任务地图" if task else "三维通道避障")
            self.selected=None
        self.canvas.focus_set()
        self.repaint()

    def single_step(self):
        if not self.playing and self.sim.guard.state!="STOPPED":
            self.playback.freeze()
            self.sim.step()
            self.repaint()

    def canvas_point(self,event):
        return ((event.x-self.offset[0])/self.display_scale,(event.y-self.offset[1])/self.display_scale)

    def viewport(self,event):
        x,y=self.canvas_point(event)
        for name,(l,t,r,b) in (("world",WORLD_RECT),("camera",CAM_RECT)):
            if l<=x<r and t<=y<b: return name
        return ""

    def click(self,event):
        self.canvas.focus_set()
        x,y=self.canvas_point(event)
        view=self.viewport(event)
        if view=="world" and "ids" in self.pick_frame:
            l,t,r,b=WORLD_RECT
            ids=self.pick_frame["ids"]
            u=int((x-l)*ids.shape[1]/(r-l))
            v=int((y-t)*ids.shape[0]/(b-t))
            self.panel.select(int(ids[v,u]))
            if self.panel.key in LIGHTS:
                self.stop_input()
                self.playing=False
                self.pointer=("light",event.x,event.y)
        elif view=="camera":
            if self.cam_mode.get()=="任务地图":
                return
            if self.cam_mode.get()=="三维点云":
                self.pointer=("cloud",event.x,event.y)
            else:
                uv=pick_pixel(x,y,self.cam_mode.get())
                if uv is not None:
                    self.selected=uv
                    if self.cam_mode.get()=="表盘识别":
                        number=self.sim.gauge_at_pixel(*uv)
                        if number:
                            self.panel.select(DIALS.start+number-1)
                    self.repaint()

    def begin_drag(self,event,button):
        view=self.viewport(event)
        if not view: return
        self.canvas.focus_set()
        if button==3:
            kind="steer"
            if self.playing:
                self.playback.freeze()
            self.playing=False
        elif view=="world":
            kind="pan" if event.state&1 else "orbit"
        else:
            return
        self.pointer=(kind,event.x,event.y)
        return "break"

    def drag(self,event):
        if self.pointer is None: return
        kind,x,y=self.pointer
        dx=(event.x-x)/self.display_scale
        dy=(event.y-y)/self.display_scale
        self.pointer=(kind,event.x,event.y)
        if kind=="steer":
            self.mouse_turn+=dx*.30
        elif kind=="light":
            self.move_light(dx,dy)
        elif kind=="cloud":
            self.cloud_yaw+=dx*.009
        elif kind=="orbit":
            self.orbit.yaw-=dx*.009
            self.orbit.pitch=float(np.clip(self.orbit.pitch+dy*.008,-1.36,1.48))
        elif kind=="pan":
            self.orbit.pan(self.sim.robot_pose,dx,dy,self.orbit.focal*(WORLD_RECT[2]-WORLD_RECT[0])/528,self.sim.scene.contest)
        self.repaint()

    def move_light(self,dx,dy):
        if self.panel.key not in LIGHTS:
            return
        scene=self.sim.scene
        light=scene.objects[self.panel.key]
        eye,right,down,forward=overview_pose(self.sim.robot_pose,self.orbit.yaw,scene.contest,self.orbit)
        ray=light[X:Z+1]-eye
        focal=self.orbit.focal*(WORLD_RECT[2]-WORLD_RECT[0])/528
        depth=ray @ forward
        if depth<=0:
            return
        # Reproject at the original lamp height. Near the horizon the ray and
        # horizontal plane are almost parallel, so use the camera's floor axes.
        new_ray=ray+(dx*right+dy*down)*(depth/focal)
        if abs(ray[2])>.12*depth and abs(new_ray[2])>.08*depth and ray[2]*new_ray[2]>0:
            xy=eye[:2]+new_ray[:2]*(ray[2]/new_ray[2])
        else:
            horizontal=np.array([-right[1],right[0]])
            xy=light[X:Y+1]+(dx*right[:2]+dy*horizontal)*(depth/focal)
        bounds=light_bounds(scene.contest)
        for field,value,limits in zip((X,Y),xy,bounds):
            light[field]=np.clip(value,*limits)
        self.panel.update_values()

    def end_drag(self,_):
        if self.pointer:
            if self.pointer[0]=="light":
                self.refresh_lighting()
            self.pointer=None
            self.repaint()

    def wheel(self,event):
        if self.viewport(event)=="world":
            self.orbit.zoom(event.delta/120)
            self.repaint()
            return "break"

    def focus_selection(self):
        key=self.panel.key
        if key==DOG or not key:
            self.orbit=Orbit()
        elif key in LIGHTS:
            item=self.sim.scene.objects[key]
            self.orbit=Orbit(yaw=math.atan2(-item[X],item[Y]),pitch=-.5,radius=1.2,
                             pivot=item[X:Z+1].copy())
        else:
            item=self.sim.scene.objects[key]
            centre=item[Z] if key in DIALS else item[Z]+item[HEIGHT]/2
            self.orbit.pivot=np.array([item[X],item[Y],centre])
            self.orbit.radius=float(np.clip(max(item[WIDTH],item[HEIGHT])*3.5,.65,3.))
        self.repaint()

    def drive_focus(self):
        # The Tcl combobox popup has no matching Python widget object.
        focused=self.root.tk.call("focus")
        return str(focused) in (str(self.canvas),str(self.panel.tree),str(self.root))

    def key_down(self,event):
        if not self.drive_focus(): return
        if event.state & (4|8|0x20000): return
        key=event.keysym.lower()
        if key in DRIVE_KEYS:
            if self.playing:
                self.playback.freeze()
            if key not in self.pressed:
                self.pending_keys.add(key)
            self.pressed.add(key)
            self.playing=False
            return "break"
        if key=="f":
            self.focus_selection()
        elif key=="home":
            self.orbit=Orbit()
            self.repaint()
        elif key=="escape":
            self.stop_input()
            self.playing=False
            self.repaint()
        else:
            return
        return "break"

    def key_up(self,event):
        key=event.keysym.lower()
        if key in self.pressed:
            self.pressed.remove(key)
            self.repaint()

    def focus_out(self,_):
        def check():
            if not self.drive_focus():
                self.stop_input()
        self.root.after_idle(check)

    def paint(self):
        sim=self.sim
        self.panel.update_range()
        mode=self.cam_mode.get()
        active=bool(self.playing or self.pressed or self.pointer or self.animating)
        presentation=self.playback.sample(time.monotonic())
        img=dashboard_image(sim,mode,self.selected,cloud_yaw=self.cloud_yaw,orbit=self.orbit,
                            focus_id=self.panel.key,pick_frame=self.pick_frame,interactive=active,
                            presentation=presentation,camera_cache=self.camera_cache)
        cw,ch=self.canvas.winfo_width(),self.canvas.winfo_height()
        s=max(.01,min(cw/W,ch/H))
        size=(max(1,round(W*s)),max(1,round(H*s)))
        self.display_scale=s
        self.offset=((cw-size[0])//2,(ch-size[1])//2)
        if size!=img.size:
            img=img.resize(size,Image.Resampling.BILINEAR)
        if getattr(self,"frame_size",None)==size:
            self.photo.paste(img)
            self.canvas.coords("frame",*self.offset)
        else:
            self.photo=ImageTk.PhotoImage(img)
            self.frame_size=size
            self.canvas.delete("frame")
            self.canvas.create_image(*self.offset,image=self.photo,anchor="nw",tags="frame")
        state,color={"CLEAR":("通道畅通","#126d5b"),"DANGER":("前方危险","#af3842"),
                     "UNKNOWN":("深度未确认","#8a611d")}[sim.result.state]
        if sim.imu_missing: state,color="IMU 中断","#8a611d"
        locked=sim.guard.state=="STOPPED"
        arrived=bool(sim.task and sim.navigator.arrived)
        motion="自动直行" if self.playing else "手动驾驶" if active and (self.pressed or self.mouse_turn) else "暂停"
        if locked:
            state=stop_text(sim)
            color="#126d5b" if arrived else "#af3842"
            motion="已完成" if arrived else "锁停"
        elif sim.navigator and (self.playing or sim.navigator.phase!="CRUISE"):
            motion=route_text(sim)
            if sim.result.state=="DANGER" and sim.avoid and sim.task!="step":
                state,color="直行受阻","#8a611d"
        self.status.configure(text=f"{motion}   ·   {state}   ·   {sim.travelled:.2f} m",foreground=color)
        self.go.configure(text="已到达" if arrived else "已锁停" if locked else "暂停" if self.playing else "开始",
                          state="disabled" if locked else "normal")
        self.single.configure(state="disabled" if self.playing or locked else "normal")
        if mode in ("表盘识别","赛场视觉"):
            result=(report(sim.gauge_readings) if mode=="表盘识别" else
                    "；".join(t.description for t in sim.vision_targets) or "未检出赛场目标")
            if result!=self.last_report:
                self.last_report=result
                print(result,flush=True)
        self.dirty=False

    def tick(self):
        if self.voice and self.voice.poll() is not None:
            if self.voice.returncode:
                messagebox.showinfo("巡检播报","本机中文语音不可用。结果已显示在画面中。",parent=self.root)
            self.voice=None
        now=time.monotonic()
        commands=self.pressed|self.pending_keys
        self.playback.sync_pose()
        if self.playback.commit(now):
            if self.sim.guard.state=="STOPPED": self.playing=False
            if self.panel.key==DOG: self.panel.update_values()
            self.repaint()
        running=bool(commands or self.mouse_turn or self.playing)
        if running and self.playback.pending is None and now>=self.playback.next_capture:
            command=None
            if commands or self.mouse_turn:
                x=int("d" in commands)-int("a" in commands)
                y=int("w" in commands)-int("s" in commands)
                turn=int("e" in commands)-int("q" in commands)
                length=max(1.,math.hypot(x,y))
                mouse_delta=max(-12.,min(12.,self.mouse_turn))
                command=(.45*DT*x/length,.45*DT*y/length,turn*75*DT+mouse_delta)
                self.mouse_turn-=mouse_delta
                self.pending_keys.clear()
            self.playback.submit(now,command)
        previously_active=self.animating
        self.animating=self.playback.animating(now,running)
        if self.animating or previously_active:
            self.repaint()
        if self.dirty and now-self.last_paint>=1/40:
            self.last_paint=now
            self.paint()
        self.callback=self.root.after(3 if running or self.animating else 15,self.tick)

    def speak(self):
        if self.voice and self.voice.poll() is None:
            return
        results=self.sim.inspections
        sentence="。".join(f"{k}区域仪表盘{v}，状态{'正常' if v=='正常' else '异常'}"
                          for k,v in sorted(results.items())) or "尚未识别出配对的区域字母和表盘"
        # Pass text through stdin, never interpolate visual output into shell code.
        code=("[Console]::InputEncoding=[Text.Encoding]::UTF8;"
              "Add-Type -AssemblyName System.Speech;"
              "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
              "$v=$s.GetInstalledVoices()|Where-Object {$_.Enabled -and $_.VoiceInfo.Culture.Name -like 'zh-*'}|Select-Object -First 1;"
              "if(-not $v){exit 2};$s.SelectVoice($v.VoiceInfo.Name);$s.Speak([Console]::In.ReadToEnd());$s.Dispose()")
        try:
            self.voice=subprocess.Popen(["powershell.exe","-NoProfile","-NonInteractive","-Command",code],
                        stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
            self.voice.stdin.write(sentence.encode("utf-8"))
            self.voice.stdin.close()
        except OSError as err:
            messagebox.showerror("播报失败",str(err),parent=self.root)

    def export_csv(self):
        path = filedialog.asksaveasfilename(parent=self.root,title="保存本次逐帧记录",
                                            defaultextension=".csv",filetypes=[("CSV","*.csv")],
                                            initialfile="Lite3_避障实验.csv")
        if path:
            try:
                self.sim.save_csv(path)
            except OSError as exc:
                messagebox.showerror("保存失败",str(exc),parent=self.root)

    def close(self):
        if self.voice and self.voice.poll() is None: self.voice.terminate()
        self.root.after_cancel(self.callback)
        self.playback.close()
        self.root.destroy()




if __name__=="__main__":
    root=tk.Tk()
    SimulatorWindow(root)
    root.mainloop()
