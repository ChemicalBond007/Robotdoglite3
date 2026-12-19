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
from scene_objects import (from_layout,DOG,STOOL,STOOLS,DIALS,CONES,TABLE,BARS,
                           VISIBLE,X,Y,Z,WIDTH,HEIGHT,LIGHTS,default_lights,light_bounds)
from object_panel import ObjectPanel
from sim_terminal import Console, theme, BG, MONO, GREEN, GOLD, RED
import numpy as np
from random import Random


LAYOUTS={("六表巡检" if n=="表盘巡检台" else "赛场标准布置" if n=="大型组赛场" else n):n for n in PRESETS}
DRIVE_KEYS=set("wasdqe")


class SimulatorWindow:
    def __init__(self,root):
        self.root=root
        root.title("Lite3  /  离线模拟终端")
        theme(root)
        root.geometry(f"{min(1320,root.winfo_screenwidth()-34)}x{min(894,root.winfo_screenheight()-88)}")
        root.minsize(950,605)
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
        self.wait_w_release=False
        self.mouse_turn=0.
        self.pointer=None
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
        ttk.Label(bar,text=">_ LITE3",foreground=GREEN,font=(MONO,-20,"bold")).pack(side="left",padx=(0,10))
        self.combo(bar,"场景",self.environment,("实验室","大型组赛场"),9,self.switch_environment)
        self.combo(bar,"布置",self.layout,("近凳绕行",*LAYOUTS),11,self.load_layout)
        self.station_box=self.combo(bar,"机位",self.station,("默认起点",),10,self.goto_station)
        ttk.Button(bar,text="布光",width=4,command=self.lighting_view).pack(side="left",padx=2)
        ttk.Button(bar,text="抽签",width=4,command=self.shuffle_field).pack(side="left",padx=2)
        right=ttk.Frame(bar)
        right.pack(side="right")
        self.combo(right,"视图",self.cam_mode,CAM_MODES,12,self.change_view)

        self.canvas=tk.Canvas(root,bg=BG,highlightthickness=0,takefocus=True,height=380)
        self.canvas.grid(row=1,column=0,sticky="nsew",padx=12)
        self.canvas.bind("<Configure>",self.repaint)
        self.canvas.bind("<Button-1>",self.click)
        for button in (2,3):
            self.canvas.bind(f"<ButtonPress-{button}>",self.begin_drag)
            self.canvas.bind(f"<ButtonRelease-{button}>",self.end_drag)
            self.canvas.bind(f"<B{button}-Motion>",self.drag)
        self.canvas.bind("<B1-Motion>",self.drag)
        self.canvas.bind("<ButtonRelease-1>",self.end_drag)
        self.canvas.bind("<MouseWheel>",self.wheel)
        self.panel=ObjectPanel(root,self)
        self.console=Console(root,self)
        self.console.frame.grid(row=3,column=0,sticky="ew",padx=12,pady=(0,10))
        self.editing=False
        foot=ttk.Frame(root,padding=(12,7,12,7))
        foot.grid(row=2,column=0,sticky="ew")
        ttk.Label(foot,text="SIM",font=(MONO,-15,"bold"),foreground=GREEN).pack(side="left",padx=(3,10))
        self.lab_status=ttk.Label(foot,text="",style="Hint.TLabel")
        self.lab_status.pack(side="left")
        self.edit_button=ttk.Button(foot,text="场景编辑",command=lambda:self.show_editor(not self.editing))
        self.edit_button.pack(side="right",padx=(5,0))
        ttk.Button(foot,text="导出记录",command=self.export_csv).pack(side="right")
        self.status=ttk.Label(foot,text="",style="Strong.TLabel")
        self.status.pack(side="left",padx=12,fill="x",expand=True)
        root.bind("<KeyPress>",self.key_down)
        root.bind("<KeyRelease>",self.key_up)
        root.bind("<FocusOut>",self.focus_out)
        self.panel.select(STOOL)
        self.console.entry.focus_set()
        self.callback=root.after(20,self.tick)
        root.protocol("WM_DELETE_WINDOW",self.close)

    def show_editor(self,enabled):
        if enabled==self.editing:
            return
        self.editing=enabled
        if enabled:
            self.console.halt()
            if self.console.cam:
                self.console.camera(False)
            self.console.frame.grid_remove()
            self.panel.frame.grid(row=3,column=0,sticky="ew",padx=12,pady=(0,10))
        else:
            self.panel.frame.grid_remove()
            self.console.frame.grid()
        self.edit_button.configure(text="返回终端" if enabled else "场景编辑")
        (self.canvas if enabled else self.console.entry).focus_set()
        self.repaint()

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
        self.console.cancel_motion()
        self.clear_manual()
        self.pointer=None

    def clear_manual(self):
        self.pressed.clear()
        self.pending_keys.clear()
        self.mouse_turn=0.
        if self.pointer and self.pointer[0]=="steer":
            self.pointer=None

    @property
    def manual(self):
        return bool(self.pressed or self.pending_keys or self.mouse_turn)

    def take_control(self):
        c=self.console
        if (c.lab.pending or c.lab.capture or c.lab.monitor
                or (self.sim.guard.state=="STOPPED" and not self.sim.can_retreat)
                or (c.cam and c.gate.current=="stop")):
            return False
        if self.playing or c.move:
            c.halt()
        return True

    def manual_frame(self):
        # A tap shorter than one camera exposure still yields a single step.
        keys=self.pressed|self.pending_keys
        x=int("d" in keys)-int("a" in keys)
        y=int("w" in keys)-int("s" in keys)
        turn=int("e" in keys)-int("q" in keys)
        length=max(1.,math.hypot(x,y))
        mouse_delta=max(-12.,min(12.,self.mouse_turn))
        self.mouse_turn-=mouse_delta
        self.pending_keys.clear()
        return (.45*DT*x/length,.45*DT*y/length,turn*75*DT+mouse_delta)

    def refresh_objects(self):
        self.console.halt()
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
            self.show_editor(False)
            self.orbit=Orbit()
            self.panel.select(DOG)
        else:
            self.show_editor(True)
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
        self.console.write("SIM",f"{self.layout.get()}  /  已回到起点",GREEN)
        self.console.entry.focus_set()
        self.repaint()

    def start(self):
        if self.playing or self.sim.guard.state=="STOPPED":
            return
        self.stop_input()
        self.sim.step(advance=False)
        self.playing=self.sim.guard.state!="STOPPED"
        self.repaint()

    def select_mode(self,name,task=None):
        self.stop_input()
        self.playing=False
        self.drive_mode.set(name)
        self.sim.set_avoid(name=="自动绕障",task)
        if task or self.cam_mode.get()=="任务地图":
            self.cam_mode.set("任务地图" if task else "三维通道避障")
            self.selected=None
        self.repaint()

    def single_step(self):
        if not self.playing and not self.console.move and self.sim.guard.state!="STOPPED":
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
            if self.panel.key:
                self.show_editor(True)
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
                            self.show_editor(True)
                            self.panel.select(DIALS.start+number-1)
                    self.repaint()

    def begin_drag(self,event):
        view=self.viewport(event)
        if not view: return
        if event.num==3:
            if not self.take_control(): return "break"
            kind="steer"
        elif view=="world":
            kind="pan" if event.state&1 else "orbit"
        else:
            return
        self.canvas.focus_set()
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

    def scene_focus(self):
        # The Tcl combobox popup has no matching Python widget object.
        focused=self.root.tk.call("focus")
        return str(focused) in (str(self.canvas),str(self.panel.tree),str(self.root))

    def key_down(self,event):
        key=event.keysym.lower()
        busy=self.manual or self.playing or self.console.move or self.console.lab.pending or self.console.lab.capture or self.console.lab.monitor
        if key=="escape" or (key=="c" and event.state&4 and (busy or not self.console.entry.selection_present())):
            self.show_editor(False)
            self.console.interrupt(key=="escape")
            self.console.entry.focus_set()
            return "break"
        if not self.scene_focus() or event.state & (4|8|0x20000): return
        if key=="slash":
            self.show_editor(False)
            self.console.entry.focus_set()
            return "break"
        if key in DRIVE_KEYS:
            if key=="w" and (self.sim.can_retreat or self.wait_w_release):
                self.wait_w_release=True
                return "break"
            if self.take_control() and key not in self.pressed:
                self.pending_keys.add(key)
                self.pressed.add(key)
            return "break"
        if key=="f":
            self.focus_selection()
        elif key=="home":
            self.orbit=Orbit()
            self.repaint()
        else:
            return
        return "break"

    def key_up(self,event):
        key=event.keysym.lower()
        if key=="w":
            self.wait_w_release=False
        if key in self.pressed:
            self.pressed.remove(key)
            self.repaint()

    def focus_out(self,_):
        def check():
            if not self.scene_focus():
                self.wait_w_release=False
                if self.manual or (self.pointer and self.pointer[0]=="steer"):
                    self.playback.freeze()
                    self.clear_manual()
                    self.repaint()
                self.pointer=None
            if not self.root.tk.call("focus") and self.console.cam:
                self.console.camera(False)
        self.root.after_idle(check)

    def paint(self):
        sim=self.sim
        self.panel.update_range()
        mode=self.cam_mode.get()
        active=bool(self.playing or self.manual or self.console.move or self.pointer or self.animating)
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
        self.console.observe()
        state,color={"CLEAR":("通道畅通",GREEN),"DANGER":("前方危险",RED),
                     "UNKNOWN":("深度未确认",GOLD)}[sim.result.state]
        if sim.imu_missing: state,color="IMU 中断",GOLD
        locked=sim.guard.state=="STOPPED"
        arrived=bool(sim.task and sim.navigator.arrived)
        motion="自动直行" if self.playing else "手动驾驶" if self.manual else "暂停"
        if sim.can_retreat:
            motion="前进受限"
            state,color="可后退、横移或转向",GOLD
        elif locked:
            state=stop_text(sim)
            color=GREEN if arrived else RED
            motion="已完成" if arrived else "锁停"
        elif self.console.move:
            motion="短动作"
        elif sim.navigator and self.playing:
            motion=route_text(sim)
            if sim.result.state=="DANGER" and sim.avoid and sim.task!="step":
                state,color="直行受阻",GOLD
        self.status.configure(text=f"{motion}   ·   {state}   ·   {sim.travelled:.2f} m",foreground=color)
        self.lab_status.configure(text=f"机载相机  {'运行中' if self.console.lab.camera else '待启动'}     /     {self.drive_mode.get()}")
        if mode in ("表盘识别","赛场视觉"):
            result=(report(sim.gauge_readings) if mode=="表盘识别" else
                    "；".join(t.description for t in sim.vision_targets) or "未检出赛场目标")
            if result!=self.last_report:
                self.last_report=result
                if not self.playing and not self.console.move:
                    self.console.write("VIEW",result)
                print(result,flush=True)
        self.dirty=False

    def tick(self):
        if self.voice and self.voice.poll() is not None:
            if self.voice.returncode:
                self.console.write("TTS","本机中文语音不可用，结果已显示在画面中",GOLD)
            self.voice=None
        now=time.monotonic()
        self.console.update_camera(now)
        self.console.lab.poll(now)
        self.playback.sync_pose()
        if self.playback.commit(now):
            self.console.committed()
            if self.sim.guard.state=="STOPPED":
                self.playing=False
                if self.sim.can_retreat:
                    # Do not revive a held forward key after a turn clears the view.
                    if "w" in self.pressed:
                        self.wait_w_release=True
                    self.pressed.discard("w")
                    self.pending_keys.discard("w")
                else:
                    self.clear_manual()
            if self.panel.key==DOG: self.panel.update_values()
            self.repaint()
        running=bool(self.playing or self.manual or self.console.move)
        if running and self.playback.pending is None and now>=self.playback.next_capture:
            command=None
            if self.manual:
                command=self.manual_frame()
            elif self.console.move:
                command=self.console.motion_frame()
                if command is None:
                    running=False
                    self.repaint()
            if running:
                self.playback.submit(now,command)
        previously_active=self.animating
        self.animating=self.playback.animating(now,running)
        if self.animating or previously_active:
            self.repaint()
        if self.dirty and now-self.last_paint>=1/40:
            self.last_paint=now
            self.paint()
        self.callback=self.root.after(3 if running or self.animating else 15,self.tick)

    def speak(self,sentence=None):
        if self.voice and self.voice.poll() is None:
            return
        results=self.sim.inspections
        sentence=sentence or "。".join(f"{k}区域仪表盘{v}，状态{'正常' if v=='正常' else '异常'}"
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
        self.console.lab.close()
        if self.console.cam:
            self.console.camera(False)
        if self.console.retiring:
            self.console.retiring.worker.join(timeout=1.)
        if self.voice and self.voice.poll() is None: self.voice.terminate()
        self.root.after_cancel(self.callback)
        self.playback.close()
        self.root.destroy()




if __name__=="__main__":
    root=tk.Tk()
    SimulatorWindow(root)
    root.mainloop()
