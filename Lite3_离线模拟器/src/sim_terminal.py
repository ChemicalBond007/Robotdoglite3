"""Lite3 offline command line and local hand-input dock."""
import time
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk
from gesture_input import HoldGate, NAMES, SIGNS, Webcam
from gauge_reader import report
from sim_views import stop_text
from sim_lab import LabTerminal, RETREAT_HINT

BG, PAPER, PANEL, EDGE = "#09111b", "#0d1925", "#122334", "#263d50"
FG, DIM, GREEN, CYAN, GOLD, RED = "#dceaf3","#95adbf","#5de5b2","#74cfff","#ffca73","#ff828c"
UI, MONO = "Microsoft YaHei UI", "Consolas"
ALIASES = {"开始":"start","继续":"start","停止":"stop","暂停":"stop","巡检":"scan","读表":"scan",
           "左转":"left","右转":"right","前进":"forward","后退":"back","取消":"cancel","复位":"reset",
           "状态":"status","帮助":"help","清屏":"clear","单步":"step","?":"help",
           "开启手势":"cam on","关闭手势":"cam off","六表":"gauges"}
MOVES = {"imu-step":(0.,.01,0.,5), "left":(0.,0.,-5.,6), "right":(0.,0.,5.,6),
         "forward":(0.,.04,0.,5), "back":(0.,-.01,0.,5)}
ACTIONS = {key: action for key, _, action in SIGNS}
ACTIONS["back"]="后退 5 cm"


def theme(root):
    root.configure(bg=BG)
    root.option_add("*TCombobox*Listbox.background",PANEL)
    root.option_add("*TCombobox*Listbox.foreground",FG)
    root.option_add("*TCombobox*Listbox.selectBackground","#24535e")
    root.option_add("*TCombobox*Listbox.selectForeground","white")
    root.option_add("*TCombobox*Listbox.font","{Microsoft YaHei UI} -14")
    s=ttk.Style(root)
    s.theme_use("clam")
    s.configure(".",font=(UI,-14),background=BG,foreground=FG,fieldbackground=PAPER,
                lightcolor=EDGE,darkcolor=EDGE,bordercolor=EDGE,arrowcolor=CYAN,
                selectbackground="#205767",selectforeground="white",focuscolor=EDGE)
    s.configure("TLabel",foreground=DIM)
    s.configure("Strong.TLabel",font=(UI,-14,"bold"),foreground=FG)
    s.configure("Hint.TLabel",foreground=DIM,font=(UI,-13))
    for button in ("TButton","TMenubutton"):
        s.configure(button,background=PANEL,padding=(7,4),width=-3,relief="flat")
        s.map(button,background=[("pressed","#1b4657"),("active","#214258")],
              foreground=[("disabled","#62788a"),("active","white")])
    for name in ("TCombobox","TSpinbox"):
        s.configure(name,padding=4,background=PANEL,insertcolor=GREEN)
        s.map(name,fieldbackground=[("readonly",PAPER)],foreground=[("readonly",FG)],
              background=[("active",EDGE)],bordercolor=[("focus",CYAN)],
              selectbackground=[("!focus",PAPER)],selectforeground=[("!focus",FG)])
    s.configure("Treeview",rowheight=23,background=PAPER)
    s.configure("Treeview.Heading",background=PANEL)
    s.map("Treeview",background=[("selected","#15433e")],foreground=[("selected",GREEN)])
    s.configure("TNotebook.Tab",background=PANEL,padding=(9,3))
    s.map("TNotebook.Tab",background=[("selected",EDGE)],foreground=[("selected",GREEN)])
    s.map("TCheckbutton",background=[("active",PANEL)])
    s.configure("TScrollbar",background=EDGE,troughcolor=PAPER)
    s.map("TScrollbar",background=[("active","#375269")])


class Console:
    def __init__(self, root, app):
        self.app=app
        self.lab=LabTerminal(self)
        self.cam=None
        self.retiring=None
        self.move=None
        self.moving_by_hand=False
        self.history=[]
        self.index=0
        self.last_state=None
        self.last_sample=None
        self.gate=HoldGate()
        self.frame=dock=tk.Frame(root,bg=BG)
        dock.columnconfigure(0,weight=1)
        dock.rowconfigure(0,weight=1)
        terminal=tk.Frame(dock,bg=PAPER,highlightbackground=EDGE,highlightthickness=1)
        terminal.grid(row=0,column=0,sticky="nsew")
        head=tk.Frame(terminal,bg=PANEL)
        head.pack(fill="x")
        self.label(head,">_   离线终端",GREEN,True).pack(side="left",padx=9,pady=3)
        self.label(head,"↑ ↓  历史     Ctrl+C  中断     Esc  暂停",DIM).pack(side="right",padx=8)
        body=tk.Frame(terminal,bg=PAPER)
        body.pack(fill="both",expand=True)
        self.log=tk.Text(body,bg=PAPER,fg=FG,relief="flat",borderwidth=0,wrap="char",
                         height=6,width=20,font=(MONO,-15),padx=9,pady=4,spacing1=1,
                         cursor="arrow",takefocus=False,state="disabled")
        scroll=ttk.Scrollbar(body,command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        self.log.pack(fill="both",expand=True)
        for color in (GREEN,CYAN,DIM,FG,GOLD,RED):
            self.log.tag_configure(color,foreground=color)
        prompt=tk.Frame(terminal,bg="#122b34")
        prompt.pack(fill="x",side="bottom")
        self.prompt=tk.Label(prompt,bg=prompt["bg"],fg=GREEN,font=(MONO,-16,"bold"),
                             text="lite-sim:~/lite3_lab $")
        self.prompt.pack(side="left",padx=(10,6),pady=4)
        self.entry=tk.Entry(prompt,relief="flat",bg=prompt["bg"],fg="white",
                            font=(MONO,-16),insertbackground=GREEN,insertwidth=2)
        self.entry.pack(side="left",fill="x",expand=True,pady=3)
        tk.Button(prompt,text="执行  ↵",relief="flat",bg="#1a4949",fg=GREEN,bd=0,padx=12,
                  font=(UI,-13,"bold"),activebackground=EDGE,activeforeground="white",
                  cursor="hand2",command=self.enter).pack(side="right",fill="y")
        self.entry.bind("<Return>",self.enter)
        self.entry.bind("<KP_Enter>",self.enter)
        self.entry.bind("<Up>",lambda e:self.recall(-1))
        self.entry.bind("<Down>",lambda e:self.recall(1))
        self.guide(dock)
        self.video(dock)
        self.write("SYS","离线演练  /  命令只作用于虚拟机器狗",GREEN)
        self.write("01","bash lab.sh camera       启动虚拟机载相机")
        self.write("02","bash lab.sh check        只读检查")
        self.write("03","bash lab.sh go --walk    按提示确认后绕障 3.2 m")
        self.write("TIP","输入 help 查看指令。右侧手势摄像头独立开启。",DIM)

    @staticmethod
    def label(parent,text,color,bold=False):
        return tk.Label(parent,bg=parent["bg"],fg=color,text=text,bd=0,font=(UI,-13,"bold" if bold else "normal"))

    def guide(self,dock):
        guide=tk.Frame(dock,bg=PAPER,highlightthickness=1,highlightbackground=EDGE)
        guide.grid(row=0,column=2,sticky="nsew")
        head=tk.Frame(guide,bg=PANEL)
        head.pack(fill="x")
        self.label(head,"手势指令表",CYAN,True).pack(side="left",padx=9,pady=3)
        self.label(head,"点击填入",DIM).pack(side="right",padx=9)
        self.rows={}
        for key,sign,act in SIGNS:
            row=tk.Frame(guide,bg=PAPER,cursor="hand2")
            row.pack(fill="both",expand=True)
            self.rows[key]=row
            for idx,(info,width,ink) in enumerate(((sign,9,FG),(key,8,GREEN),(act,11,DIM))):
                cell=self.label(row,info,ink)
                if idx==1:
                    cell.configure(font=(MONO,-14,"bold"))
                cell.configure(anchor="w",width=width)
                cell.pack(side="left",padx=(9 if not idx else 2,0))
            for widget in (row,*row.winfo_children()):
                widget.bind("<Button-1>",lambda e,k=key:self.fill(k))
                widget.bind("<Enter>",lambda e,r=row:self.tint(r,EDGE))
                widget.bind("<Leave>",lambda e,r=row:self.tint(r,PAPER))

    @staticmethod
    def tint(row, color):
        for widget in (row,*row.winfo_children()):
            widget.configure(bg=color)

    def video(self,dock):
        area=tk.Frame(dock,bg=PAPER,highlightthickness=1,highlightbackground=EDGE)
        area.grid(row=0,column=1,sticky="nsew",padx=8)
        head=tk.Frame(area,bg=PANEL)
        head.pack(fill="x")
        self.label(head,"手势输入",CYAN,True).pack(side="left",padx=7)
        self.source=ttk.Combobox(head,width=2,values=tuple(range(6)),state="readonly",font=(MONO,-13))
        self.source.current(0)
        self.source.pack(side="left",padx=3)
        self.button=tk.Button(head,text="开启摄像头",bg="#1a4949",fg=GREEN,font=(UI,-13,"bold"),
                              activebackground=EDGE,activeforeground=FG,bd=0,relief="flat",cursor="hand2",
                              command=lambda:self.execute("cam off" if self.cam else "cam on"))
        self.button.pack(side="right",fill="y",ipadx=5)
        self.preview=tk.Canvas(area,bg=BG,highlightthickness=0,width=232,height=116)
        self.preview.pack(fill="both",expand=True)
        self.preview.bind("<Configure>",lambda e:self.idle_preview() if not self.cam else None)
        self.caption=self.label(area,"本地识别  /  不录像",DIM)
        self.caption.pack(pady=1)
        self.photo=None

    def idle_preview(self,info="摄像头已关闭"):
        c=self.preview
        c.delete("all")
        self.photo=None
        w,h=c.winfo_width(),c.winfo_height()
        x,y=w//2,h//2-10
        for i in range(8,w,15):
            for j in range(8,h,15):
                c.create_line(i,j,i+1,j,fill="#203446")
        for a in (-1,1):
            for b in (-1,1):
                c.create_line(x+a*26,y+b*8,x+a*26,y+b*17,x+a*16,y+b*17,fill="#3d7582",width=2)
        c.create_rectangle(x-13,y-8,x+6,y+8,outline=DIM,width=2)
        c.create_polygon(x+6,y-3,x+14,y-8,x+14,y+8,x+6,y+3,outline=DIM,fill=BG,width=2)
        c.create_text(x,y+32,text=info,fill=DIM,font=(UI,-13))

    def write(self,source,text,color=FG):
        self.log.configure(state="normal")
        self.log.insert("end",time.strftime("%H:%M:%S  "),DIM)
        self.log.insert("end",f"{source:<5} ",color if color!=FG else CYAN)
        self.log.insert("end",text+"\n",color)
        if int(self.log.index("end-1c").split(".")[0])>240:
            self.log.delete("1.0","31.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def fill(self,txt):
        self.entry.delete(0,"end")
        self.entry.insert(0,txt)
        self.entry.focus_set()
        self.entry.icursor("end")
        return "break"

    def recall(self,delta):
        self.index=min(len(self.history),max(0,self.index+delta))
        return self.fill(self.history[self.index] if self.index<len(self.history) else "")

    def enter(self,event=None):
        command=self.entry.get().strip()
        if command or self.lab.pending:
            if command and not self.lab.pending and not command.startswith("WALK"):
                self.history=(self.history+[command])[-80:]
            self.index=len(self.history)
            self.fill("")
            self.write("USER",command[:120],CYAN)
            self.execute(command)
            self.entry.focus_set()
        return "break"

    def interrupt(self,escape=False):
        if not escape and not (self.lab.pending or self.lab.monitor or self.lab.capture or self.move or self.app.playing or self.app.manual):
            if self.lab.camera:
                self.execute("camera off")
                return
        self.execute("stop")

    def camera(self,enable):
        if not enable:
            if self.cam:
                self.cam.close()
                self.retiring,self.cam=self.cam,None
                if self.moving_by_hand:
                    self.halt()
                self.write("CAM","手势输入已关闭")
            self.source.configure(state="readonly")
            self.button.configure(text="开启摄像头",fg=GREEN)
            self.caption.configure(text="本地识别  /  不录像",fg=DIM)
            self.idle_preview()
            return
        if self.cam:
            return
        if self.retiring and self.retiring.worker.is_alive():
            self.write("CAM","正在释放上一个摄像头，请稍后再试",GOLD)
            return
        self.gate=HoldGate()
        self.last_sample=None
        self.app.canvas.focus_set()
        self.cam=Webcam(int(self.source.get()))
        self.source.configure(state="disabled")
        self.button.configure(text="关闭摄像头",fg=GOLD)
        self.idle_preview("正在启动本地识别…")
        self.caption.configure(text="正在加载模型",fg=CYAN)
        self.write("CAM","使用镜像预览。单手保持 0.5 秒，张掌立即暂停。",CYAN)

    def update_camera(self,now):
        if not self.cam:
            return
        frame=self.cam.read()
        if self.cam.error or (now-(self.last_sample or self.cam.started) > (2. if self.last_sample else 18.)):
            error=self.cam.error or "长时间无新画面，已暂停手势输入"
            self.camera(False)
            self.write("ERR",error,RED)
            self.caption.configure(text="请检查设备或更换编号",fg=GOLD)
            return
        if not frame:
            return
        if now-frame.time>.45 and frame.command!="stop":
            return
        self.last_sample=frame.time
        key=frame.command
        cmd=self.gate.sample(key,frame.time)
        if key=="stop" and (self.app.playing or self.move or self.app.manual):
            cmd="stop"
        c=self.preview
        w,h=c.winfo_width(),c.winfo_height()
        if w>1 and h>1:
            image=frame.preview
            image.thumbnail((w,h),Image.Resampling.BILINEAR)
            self.photo=ImageTk.PhotoImage(image)
            c.delete("all")
            c.create_image(w//2,h//2,image=self.photo)
            c.create_rectangle(0,h-4,w*self.gate.progress,h,fill=GREEN,outline="")
        hint="请只举一只手" if frame.count>1 else "手势未确认" if frame.count else "等待手势"
        if key:
            hint=f"{NAMES[key]}  /  {key}  "+("已触发" if self.gate.latched==key else f"{self.gate.progress:.0%}")
        self.caption.configure(text=hint,fg=GREEN if key else DIM)
        if cmd:
            self.write("HAND",f"{NAMES[cmd]}  →  {cmd}",CYAN)
            self.execute(cmd,hand=True)

    def halt(self):
        self.app.stop_input()
        self.app.playing=False
        self.app.repaint()

    def cancel_motion(self):
        self.lab.clear_job()
        self.move=None
        self.moving_by_hand=False

    def retreat_move(self,key):
        return self.app.sim.can_retreat and key in ("back","left","right")

    def motion_frame(self):
        sim=self.app.sim
        if self.retreat_move(self.move[0]):
            return MOVES[self.move[0]][:3]
        if (sim.guard.state=="STOPPED" or sim.imu_missing or sim.result.coverage_problem
                or sim.result.state=="UNKNOWN" or (self.move[0] in ("forward","imu-step") and sim.result.state!="CLEAR")):
            self.write("HOLD","短动作已停止，请检查通道和传感器",GOLD)
            self.cancel_motion()
            return None
        return MOVES[self.move[0]][:3]

    def committed(self):
        if self.move:
            self.move[1]-=1
            if self.move[1]<=0 or (self.app.sim.guard.state=="STOPPED" and not self.retreat_move(self.move[0])):
                self.cancel_motion()
                self.status()

    def status(self):
        s=self.app.sim
        p=s.robot_pose
        mode="短动作" if self.move else "自动" if self.app.playing else "手动驾驶" if self.app.manual else "暂停"
        self.write("POSE",f"{mode}  X {p.right:+.2f} m  Y {p.forward:+.2f} m  朝向 {p.heading_deg:+.0f}°  /  {s.result.state}")

    def observe(self):
        s=self.app.sim
        state=(s.guard.state, s.navigator.phase if s.navigator else None, self.app.playing,s.can_retreat)
        if state==self.last_state:
            return
        self.last_state=state
        if s.can_retreat:
            self.write("HOLD",RETREAT_HINT,GOLD)
        elif s.guard.state=="STOPPED":
            arrived=bool(s.navigator and s.navigator.arrived)
            self.write("DONE" if arrived else "HOLD",stop_text(s) or "已停止",GREEN if arrived else GOLD)
        elif self.app.playing and s.navigator and s.guard.state=="FORWARD":
            self.write("AUTO",s.navigator.descriptions[s.navigator.phase],GREEN)

    def scan(self):
        a=self.app
        self.halt()
        s=a.sim
        pairs=[f"{t.region}区表盘{t.label}" for t in s.vision_targets
               if t.region and t.label in ("正常","偏高","偏低","无法确认")]
        a.cam_mode.set("赛场视觉" if pairs else "表盘识别")
        a.selected=None
        sentence="，".join(pairs) if pairs else report(s.gauge_readings)
        self.write("SCAN",sentence,GREEN if pairs or s.gauge_readings else GOLD)
        a.last_report=("；".join(t.description for t in s.vision_targets) if pairs else sentence)
        a.speak(sentence.replace("|","。"))

    def execute(self,line,hand=False):
        # The user input never reaches a shell. A pending WALK is not replayable.
        text=" ".join(line.split())
        key=ALIASES.get(text.lower(),text.lower())
        if self.lab.pending and key not in ("stop","cancel"):
            if not hand:
                self.lab.confirm(line.strip())
            return
        if (self.lab.capture or self.lab.monitor) and key not in ("stop","cancel","status","help","clear","cam off"):
            if not hand:
                self.write("LAB","按 Ctrl+C 结束当前采集或观察，再输入下一条命令",GOLD)
            return
        try:
            if self.lab.dispatch(text):
                return
        except (ValueError,OSError) as err:
            self.write("LAB",str(err),GOLD)
            return
        a=self.app
        s=a.sim
        if key in ("cam on","cam off"):
            self.camera(key=="cam on")
        elif key=="help":
            self.write("HELP","bash lab.sh camera  →  bash lab.sh check  →  bash lab.sh go --walk")
            self.write("HELP","bash lab.sh gauge --once   /   bash lab.sh record --seconds 12 --fps 5 --color")
            self.write("HELP","mode avoid 自动绕障  /  mode straight 遇障停车  /  mode step 直行  /  mode go 绕障到点")
            self.write("HELP","start 开始   stop 暂停   cancel 取消   forward 前进   back 后退 5 cm   left / right 转向")
            self.write("HELP","gauges 六表场景   scan 读表   reset 复位   step 单步   status 状态")
            self.write("HELP","cam on / cam off 手势   camera off 机载相机   clear 清屏   speak 播报   Esc 暂停")
        elif key=="clear":
            self.log.configure(state="normal")
            self.log.delete("1.0","end")
            self.log.configure(state="disabled")
        elif key=="status":
            self.status()
        elif key=="reset":
            a.reset()
        elif key=="step":
            if a.playing or a.manual or self.move or s.guard.state=="STOPPED":
                self.write("HOLD","仅在暂停、未锁停时可单步",GOLD)
            else:
                a.single_step()
                self.status()
        elif key=="gauges":
            if s.scene.contest:
                a.environment.set("实验室")
                a.switch_environment()
            a.station.set("默认起点")
            a.goto_station()
            a.layout.set("六表巡检")
            a.load_layout()
            self.write("SCENE",f"六表巡检已就绪。输入 scan 或做「{NAMES['scan']}」手势。",GREEN)
        elif key=="speak":
            a.speak()
        elif key=="scan":
            self.scan()
        elif key in ("stop","cancel"):
            self.halt()
            if key=="cancel" and s.guard.state!="STOPPED":
                s.manual_command=None
                s.reset_control()
                s.record()
            if s.can_retreat:
                self.write("HOLD",RETREAT_HINT,GOLD)
            elif s.guard.state=="STOPPED":
                self.write("HOLD","任务已结束或锁停，请先检查并用 reset 复位",GOLD)
            else:
                self.write("SIM","已暂停，start 继续" if key=="stop" else "已取消，保留当前位置和巡检记录",GOLD)
        elif key in ("start","forward","back","left","right"):
            retreat=self.retreat_move(key)
            if s.guard.state=="STOPPED" and not retreat:
                self.write("HOLD",RETREAT_HINT if s.can_retreat else "任务已结束或锁停，请先检查并用 reset 复位",GOLD)
                return
            if self.cam and self.gate.current=="stop":
                self.write("HOLD","请先放下张开的手掌",GOLD)
                return
            if not retreat and (s.imu_missing or s.result.state=="UNKNOWN" or s.result.coverage_problem):
                self.write("HOLD","传感器数据不完整，已拒绝动作",GOLD)
                return
            if key=="start":
                if a.playing:
                    return
                a.start()
                if a.playing:
                    self.write("RUN",a.drive_mode.get(),GREEN)
            else:
                self.halt()
                self.move=[key,MOVES[key][3]]
                if self.motion_frame() is None:
                    return
                self.write("MOVE",ACTIONS[key],GREEN)
            self.moving_by_hand=hand and bool(a.playing or self.move)
        else:
            self.write("ERR","未知指令，输入 help 查看可用命令",RED)
