"""Parse a small set of Lite3 shell commands locally. No shell, SSH or ROS transport."""
from pathlib import Path
import re
import time

from PIL import Image
from gauge_reader import report
from lab_capture import Recorder
from lab_mission import TASKS
from sim_world import CAL, camera_messages

ROOT = Path(__file__).resolve().parents[1]
MODES = {"avoid":"自动绕障", "straight":"遇障停车", **{k:v[0] for k,v in TASKS.items()}}
DIR = r"(?:~|\$HOME|/home/[a-zA-Z0-9_-]+)/lite3_lab(?:_[a-f0-9]{10}|_new)?"
PREFIX = rf"(?:{DIR}/|\./)?"
RECEIVER = "/sim/lite3_base"
HINT = "请先输入 bash lab.sh camera 启动虚拟机载相机"
RETREAT_HINT = "前进受限，可用 back 后退 5 cm 或 left / right 转向。通道畅通后再输入 start。"


class Capture:
    """Store only synthetic depth and RGB in a fresh, clearly marked folder."""
    def __init__(self, args, now, base):
        values={"--seconds":20., "--fps":5., "--max-mib":96., "--color":False}
        limits={"--seconds":120, "--fps":15, "--max-mib":512}
        seen=set()
        it=iter(args)
        for arg in it:
            if arg in seen or arg not in values:
                raise ValueError("用法  bash lab.sh record --seconds 12 --fps 5 --color")
            seen.add(arg)
            if arg=="--color":
                values[arg]=True
            else:
                number=next(it,"")
                if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?",number) or not 1<=float(number)<=limits[arg]:
                    raise ValueError(f"{arg} 应在 1 到 {limits[arg]} 之间")
                values[arg]=float(number)
        self.start=self.next=self.rgb_time=now
        self.end=now+values["--seconds"]
        self.interval=1/values["--fps"]
        name=time.strftime("sim_%Y%m%d_%H%M%S_")+str(time.time_ns()%1000000)
        self.folder=base/name
        self.folder.mkdir(parents=True,exist_ok=False)
        self.colors=0
        self.rgb=self.folder/"depth_color" if values["--color"] else None
        if self.rgb:
            self.rgb.mkdir()
        self.file=(self.folder/"depth.l3cap").open("xb")
        try:
            self.rec=Recorder(self.file,CAL,values["--fps"],values["--max-mib"],"/leg_odom2")
        except Exception:
            self.file.close()
            raise

    def poll(self,sim,now):
        if now>=self.end or self.rec.stop:
            return True
        if now<self.next:
            return False
        self.next=now+self.interval
        # The room may be paused. Timestamp each exposure independently of the drive clock.
        image,info=camera_messages(sim.raw,0)
        ns=1_000_000_000+int((now-self.start)*1e9)
        image.header.stamp.sec,image.header.stamp.nanosec=divmod(ns,1_000_000_000)
        self.rec.receive("info",info,ns)
        self.rec.receive("depth",image,ns)
        if self.rgb and now>=self.rgb_time and not self.rec.stop:
            Image.fromarray(sim.rgb).save(self.rgb/f"rgb_{self.colors:03}.png")
            self.colors+=1
            self.rgb_time=now+1.
        return bool(self.rec.stop)

    def close(self):
        self.file.close()
        return (f"{self.rec.stop}  写入 {self.rec.count['saved']} 帧，彩色 {self.colors} 张"
                f"  /  模拟采集/{self.folder.name}")


class LabTerminal:
    def __init__(self,console):
        self.c=console
        self.app=console.app
        self.camera=False
        self.pending=None
        self.monitor=None
        self.next_report=0.
        self.capture=None
        self.folder=ROOT/"模拟采集"
        self.cwd="~/lite3_lab"
        self.ros=False

    def info(self,text):
        self.c.write("LAB",text)

    def clear_job(self):
        self.pending=None
        self.monitor=None
        if self.capture:
            job,self.capture=self.capture,None
            self.info(job.close())

    def close(self):
        self.clear_job()
        self.camera=False

    def poll(self,now):
        if self.capture:
            try:
                if self.capture.poll(self.app.sim,now):
                    self.clear_job()
            except (OSError,ValueError) as err:
                self.clear_job()
                self.info("录制中止  "+str(err))
        if self.monitor and now>=self.next_report:
            self.next_report=now+3.
            self.read_view(self.monitor)

    def read_view(self,view):
        s=self.app.sim
        if view=="表盘识别":
            msg=report(s.gauge_readings)
        elif view=="赛场视觉":
            msg="；".join(t.description for t in s.vision_targets) or "未检出赛场目标"
        else:
            msg=s.result.state+"  "+(s.result.coverage_problem or s.result.reason)
        self.app.last_report=msg
        self.info(msg)

    def require_motion(self,near=False):
        s=self.app.sim
        if self.app.playing or self.app.manual or self.c.move:
            raise ValueError("已有任务运行，请先停止")
        if s.guard.state=="STOPPED":
            raise ValueError(RETREAT_HINT if s.can_retreat else "任务已结束或锁停，请检查后输入 reset")
        if s.imu_missing or s.result.state=="UNKNOWN" or s.result.coverage_problem:
            raise ValueError("传感器异常，取消动作")
        if s.result.state=="DANGER" and not near:
            raise ValueError("起步通道受阻，取消动作")
        if self.c.cam and self.c.gate.current=="stop":
            raise ValueError("检测到张掌，保持暂停")

    def request(self,key,near=False):
        self.require_motion(near)
        prompt="WALK" if key=="imu-step" else "WALK "+RECEIVER
        self.pending=(key,near,prompt)
        self.info(f"模拟确认  /  输入 {prompt} 执行，直接回车取消")
        self.c.entry.focus_set()

    def confirm(self,line):
        key,near,prompt=self.pending
        self.pending=None
        if line!=prompt:
            self.info("已取消，未启动")
            return
        try:
            self.require_motion(near)
        except ValueError as err:
            self.info(str(err))
            return
        if key=="imu-step":
            self.c.halt()
            self.c.move=[key,5]
            self.info("模拟短试走  /  0.10 m/s × 0.5 s")
        else:
            self.app.select_mode(MODES[key],key)
            self.app.sim.reset_control()
            self.app.sim.manual_command=None
            self.app.start()
            self.info("模拟执行  /  "+MODES[key])

    def dispatch(self,line):
        """True only for commands belonging to the practice shell."""
        if re.fullmatch(rf"cd {DIR}/?",line) or line=="pwd":
            if line!="pwd":
                self.cwd=line[3:].rstrip("/")
                self.c.prompt.configure(text=f"lite-sim:~/{self.cwd.rsplit('/',1)[-1]} $")
            self.info("模拟工作目录  "+self.cwd)
        elif line=="source /opt/ros/foxy/setup.bash":
            self.ros=True
            self.info("已在模拟终端选择 ROS 2 Foxy")
        elif line=="hostname":
            self.info("lite-sim  /  离线")
        elif re.fullmatch(rf"python3 {PREFIX}lite3_ros\.py(?: --step)?",line):
            if not self.ros:
                raise ValueError("先输入 source /opt/ros/foxy/setup.bash")
            if self.app.sim.imu_missing:
                raise ValueError("模拟 /imu/data 中断")
            if line.endswith(" --step"):
                self.request("imu-step")
            else:
                self.info("模拟 /imu/data 正常，未发送速度")
        elif line.startswith("mode "):
            key=line[5:]
            if key not in MODES:
                raise ValueError("mode 可选 avoid / straight / step / go")
            if self.app.sim.guard.state=="STOPPED":
                raise ValueError(RETREAT_HINT if self.app.sim.can_retreat else "请检查后先输入 reset")
            self.app.select_mode(MODES[key],key if key in TASKS else None)
            self.info(MODES[key]+"  /  输入 start 开始")
        elif line=="camera off":
            self.c.halt()
            self.close()
            self.info("虚拟机载相机已停止")
        elif re.fullmatch(rf"bash {PREFIX}lab\.sh(?: .+)?",line):
            self.lab_command(line.split()[2:])
        else:
            return False
        return True

    def lab_command(self,words):
        key=words[0] if words else "help"
        args=words[1:]
        flags=set(args)
        a=self.app
        s=a.sim
        if key=="help" and not args:
            self.info("bash lab.sh  camera / check / preview / gauge / step / go / record")
            return
        if key in ("setup","test","survey","replay"):
            raise ValueError("该步骤在感知主机运行，详见全部命令表。模拟器使用虚拟标定。")
        if key=="camera" and not args:
            self.camera=True
            self.info("虚拟机载相机运行中。实机保持窗口 1，本处可继续输入窗口 2 命令。")
            a.repaint()
            return
        if not self.camera:
            raise ValueError(HINT)
        if self.capture or self.monitor or a.playing or a.manual or self.c.move:
            raise ValueError("当前任务仍在运行，按 Ctrl+C 停止后再输入")
        if key=="record":
            self.capture=Capture(args,time.monotonic(),self.folder)
            self.info("录制虚拟机载画面，Ctrl+C 提前结束。电脑手势摄像头不参与录制。")
            return
        if len(args)!=len(flags):
            raise ValueError("参数重复")
        if (key=="gauge" and flags<={"--once","--field"}) or (key=="preview" and not args):
            view=("三维通道避障" if key=="preview" else "赛场视觉" if "--field" in flags else "表盘识别")
            a.cam_mode.set(view)
            a.selected=None
            a.repaint()
            self.read_view(view)
            if "--once" not in flags:
                self.monitor=view
                self.next_report=time.monotonic()+3
                self.info("持续观察中，按 Ctrl+C 结束")
            return
        if key in ("check","step","go") and not args:
            ok=not s.imu_missing and s.result.state=="CLEAR" and not s.result.coverage_problem
            self.info(f"只读  /  {s.result.state}  /  IMU {'中断' if s.imu_missing else '正常'}  /  无运动")
            self.info("当前虚拟通道可通行，未检查实机 ROS 链路" if ok else "预检未通过，请核查通道与传感器")
            return
        if key in TASKS and (flags=={"--walk"} or (key=="go" and flags=={"--walk","--start-turn"})):
            self.request(key,"--start-turn" in flags)
            return
        raise ValueError("指令或参数不支持，输入 bash lab.sh help")
