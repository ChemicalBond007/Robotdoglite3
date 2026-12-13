"""A fixed-height object list and a shared property inspector."""
import math
import tkinter as tk
from tkinter import ttk
from sensor_trials import FAULTS

from scene_objects import (NAMES, DOG, POST, STOOLS, DIALS, BARS, CABINETS,
                           VISIBLE, X, Y, Z, WIDTH, HEIGHT, LIGHTS, POWER, KELVIN,
                           light_bounds)


class ObjectPanel:
    def __init__(self,parent,app):
        self.app=app
        self.key=0
        self.values={}
        self.frame=ttk.Frame(parent)
        self.frame.columnconfigure(1,weight=1)
        left=ttk.Frame(self.frame)
        left.grid(row=0,column=0,sticky="nsw",padx=(0,16))
        self.tree=ttk.Treeview(left,columns=("name","state"),show="headings",
                               selectmode="browse",height=5,takefocus=True)
        self.tree.heading("name",text="物体")
        self.tree.heading("state",text="状态")
        self.tree.column("name",width=146,stretch=False)
        self.tree.column("state",width=66,anchor="center",stretch=False)
        scroll=ttk.Scrollbar(left,command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left",fill="y")
        scroll.pack(side="left",fill="y")
        self.tree.tag_configure("off",foreground="#687c7d")
        for i in (DOG, *LIGHTS, *range(POST,LIGHTS.start)):
            self.tree.insert("","end",iid=str(i),values=(NAMES[i],""))
        self.tree.bind("<<TreeviewSelect>>",self.tree_selected)
        self.tree.bind("<Button-1>",self.tree_click)
        self.tree.bind("<space>",self.toggle_key)
        self.tree.bind("<MouseWheel>",self.scroll)
        book=ttk.Notebook(self.frame)
        book.grid(row=0,column=1,sticky="nsew")
        panel=ttk.Frame(book,padding=(10,4))
        book.add(panel,text="物体属性")
        self.title=ttk.Label(panel,text="",style="Strong.TLabel")
        self.title.pack(anchor="w")
        self.fields=ttk.Frame(panel)
        self.fields.pack(fill="x",anchor="w")
        self.hint=ttk.Label(panel,text="",style="Hint.TLabel")
        self.hint.pack(side="bottom",anchor="w")
        sensors=ttk.Frame(book,padding=8)
        book.add(sensors,text="传感器")
        self.sensors={}
        sensor_options=(
            ("stereo_noise","双目测深误差","模拟远处测距抖动和物体边缘的深度空洞，检查通道覆盖是否充足。"),
            ("gait","步态起伏","行走时相机会轻微升降和倾斜，用来观察地面识别是否稳定。"),
            ("dropout","遮挡深度","遮住深度图中间一半，模拟前方看不清，自动行走应锁停。"),
            ("spikes","远距噪点","给 3.15 米以外的少量像素增加突变，可切换到「滤波修正标记」观察。"),
            ("imu_missing","中断 IMU","模拟惯性传感器掉线。行走中超时会锁停，恢复后需回到起点。"))
        fault=tk.StringVar(value=app.sim.scene.fault)
        self.sensors["fault"]=fault
        self.fault_box=ttk.Combobox(sensors,values=tuple(FAULTS),textvariable=fault,state="readonly",width=17)
        self.fault_box.grid(row=1,column=2,sticky="w",padx=5,pady=3)
        self.fault_box.bind("<<ComboboxSelected>>",lambda _:app.sensor_edit())
        hint=ttk.Label(sensors,text=FAULTS[fault.get()],style="Hint.TLabel",wraplength=580)
        fault.trace_add("write",lambda *_:hint.configure(text=FAULTS.get(fault.get(),"")))
        hint.grid(row=2,column=0,columnspan=3,sticky="w",padx=5,pady=(5,0))
        for i,(field,title,tip) in enumerate(sensor_options):
            v=tk.BooleanVar()
            self.sensors[field]=v
            button=ttk.Checkbutton(sensors,text=title,variable=v,command=app.sensor_edit)
            button.grid(row=i//3,column=i%3,sticky="w",padx=5,pady=3)
            button.bind("<Enter>",lambda _,text=tip:hint.configure(text=text))
            button.bind("<Leave>",lambda _:hint.configure(text=FAULTS[fault.get()]))
        self.book=book
        self.sync_list()

    def sync_list(self):
        props=self.app.sim.scene.objects
        for i,name in enumerate(NAMES[1:],1):
            on=bool(props[i,VISIBLE])
            states=("关闭","开启") if i in LIGHTS else ("隐藏","显示")
            self.tree.item(str(i),values=(name,states[on]),tags=() if on else ("off",))

    def tree_selected(self,_=None):
        rows=self.tree.selection()
        if rows and int(rows[0])!=self.key:
            self.select(int(rows[0]))

    def tree_click(self,event):
        row=self.tree.identify_row(event.y)
        if row and self.tree.identify_column(event.x)=="#2":
            self.tree.focus_set()
            self.select(int(row))
            self.app.toggle_object(self.key)
            return "break"
        if row:
            self.book.select(0)

    def toggle_key(self,_):
        if self.key:
            self.app.toggle_object(self.key)
        return "break"

    def scroll(self,event):
        self.tree.yview_scroll(-1 if event.delta>0 else 1,"units")
        return "break"

    def select(self,key):
        self.key=key
        self.book.select(0)
        if key:
            self.tree.selection_set(str(key))
            self.tree.focus(str(key))
            self.tree.see(str(key))
        else:
            self.tree.selection_remove(*self.tree.selection())
        self.build_fields()
        self.app.repaint()

    def build_fields(self):
        self.values={}
        for child in self.fields.winfo_children():
            child.destroy()
        key=self.key
        sc=self.app.sim.scene
        self.title.configure(text=NAMES[key] if key else "选择一个物体")
        self.hint.configure(text="")
        self.dial_distance=False
        if not key:
            self.hint.configure(text="点击左侧画面中的物体，或在物体栏中选择。")
            return
        pose=self.app.sim.robot_pose
        props=sc.objects[key]
        bx,by=self.app.bounds if key==DOG else ((-4.4,4.4),(-4.9,4.9))
        if key in LIGHTS:
            bx,by,bz=light_bounds(sc.contest)
        for index,title,limits,value in ((X,"X / m",bx,pose.right if key==DOG else props[X]),
                                         (Y,"Y / m",by,pose.forward if key==DOG else props[Y])):
            if key in DIALS and index==Y: continue
            self.number(index,title,*limits,.05,value)
        if key==DOG:
            self.number("heading","朝向 / °",-180,180,5,pose.heading_deg)
            self.hint.configure(text="坐标输入用于摆位。点击画面后可用 WASD 驾驶。")
        elif key in LIGHTS:
            self.number(Z,"高度 / m",*bz,.05,props[Z])
            self.number(POWER,"亮度 / 倍",0,2.5,.05,props[POWER])
            self.number(KELVIN,"色温 / K",3000,7000,100,props[KELVIN])
            ttk.Button(self.fields,text="恢复本灯",command=self.app.reset_light).grid(row=1,column=2,sticky="w")
            hint="在左图拖动灯具可平移，按 F 聚焦。点击列表状态可开关灯光。"
            if not props[VISIBLE]:
                hint="当前灯光已关闭。点击列表中的“关闭”重新打开。"
            self.hint.configure(text=hint)
            return
        elif key==POST or key in STOOLS:
            if self.app.layout.get()=="近凳绕行":
                start="近凳起点" if sc.contest else "默认起点"
                self.hint.configure(text=f"选择机位「{start}」，用「绕障 3.2 m」查看绕行和回线。")
            self.number(WIDTH,"宽度 / m",.02,1.0,.01,props[WIDTH])
            self.number(HEIGHT,"高度 / m",.02,1.2,.01,props[HEIGHT])
        elif key in DIALS:
            self.number(Z,"中心高度 / m",.11,2.,.05,props[Z])
            self.number("angle","旋转 / °",0,359,15,sc.gauge_rotations[key-DIALS.start])
            self.number("distance","前向距离 / m",.15,5.,.05,props[Y]+.1)
            self.choice("素材",("2025","2026"),str(sc.gauge_year),self.app.change_year)
            cell=ttk.Frame(self.fields)
            cell.grid(row=1,column=2,sticky="w")
            ttk.Button(cell,text="仅此表",command=lambda:self.app.show_dials(True)).pack(side="left")
            ttk.Button(cell,text="六块全显",command=lambda:self.app.show_dials(False)).pack(side="left")
            self.dial_distance=bool(props[VISIBLE])
            self.update_range()
        elif key in BARS:
            self.number(Z,"底部高度 / m",0,2,.05,props[Z])
        elif key in CABINETS:
            i=(key-CABINETS.start)*2
            for offset,name in enumerate(("正面表盘","背面表盘")):
                self.choice(name,tuple(str(j) for j in range(1,7)),str(sc.contest_dials[i+offset]+1),
                            lambda v,face=i+offset:self.app.change_face(face,v))
        if not props[VISIBLE]:
            self.hint.configure(text="当前已隐藏；点击列表中的“隐藏”即可显示。")

    def cell(self,title):
        index=len(self.fields.winfo_children())
        cell=ttk.Frame(self.fields)
        cell.grid(row=index//3,column=index%3,sticky="w",padx=(0,12),pady=2)
        ttk.Label(cell,text=title,width=12).pack(side="left")
        return cell

    def number(self,field,title,lo,hi,step,value):
        var=tk.StringVar(value=f"{value:.2f}" if step<1 else str(round(value)))
        box=ttk.Spinbox(self.cell(title),from_=lo,to=hi,increment=step,width=7,textvariable=var,
                        format="%.2f" if step<1 else "%.0f")
        box.pack(side="left")
        def commit(*_):
            if not box.winfo_exists() or self.values.get(field)!=(var,box):
                return
            try:
                val=float(var.get())
                if not math.isfinite(val): raise ValueError
            except ValueError:
                val=self.app.property_value(field)
            val=min(hi,max(lo,val))
            var.set(f"{val:.2f}" if step<1 else str(round(val)))
            if abs(self.app.property_value(field)-val)>.0001:
                self.app.set_property(field,val)
        box.configure(command=commit)
        box.bind("<Return>",lambda e:(commit(),self.app.canvas.focus_set(),"break")[-1])
        box.bind("<FocusOut>",commit)
        self.values[field]=(var,box)

    def choice(self,title,values,value,callback):
        v=tk.StringVar(value=value)
        box=ttk.Combobox(self.cell(title),textvariable=v,values=values,state="readonly",width=6)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>",lambda e:callback(v.get()))

    def update_range(self):
        if getattr(self,"dial_distance",False):
            sim=self.app.sim
            from sim_world import sensor_pose
            eye=sensor_pose(sim.scene,sim.travelled,sim.robot_pose)[0]
            centre=sim.scene.objects[self.key,[X,Y,Z]]
            distance=math.dist(eye,centre)
            self.hint.configure(text=f"相机到表心 {distance:.2f} m   ·   横向 A4"+
                                ("   ·   低于预选赛 1 m 要求" if distance<1 else ""))

    def update_values(self):
        for field,(var,box) in self.values.items():
            if str(self.app.root.tk.call("focus"))!=str(box):
                value=self.app.property_value(field)
                as_integer=field in ("angle","heading") or self.key in LIGHTS and field==KELVIN
                var.set(str(round(value)) if as_integer else f"{value:.2f}")
