"""Windows client for the Lite3 SSH gesture receiver. No simulator or ROS imports."""
import os
from pathlib import Path
from queue import Queue, Empty
import re
import subprocess
import sys
import threading
import time
import tkinter as tk

from PIL import ImageTk
from gesture_input import NAMES, Webcam


LABELS = {**NAMES, "none":"未举手", "unknown":"未确认", "scan":"拇指向下（不行走）"}
STATES = {"CHECK":"检查传感器与静止状态", "REST":"收手，等待准备",
          "WAIT":"请竖拇指准备", "ARMED":"已准备，请保持一个方向", "MOVE":"动作中，松手即请求停车"}
ENDPOINT = r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9_.-]*"


def ssh_args(host, jump, folder, walk):
    if not re.fullmatch(ENDPOINT,host) or (jump and not re.fullmatch(ENDPOINT,jump)):
        raise ValueError("地址请填 用户名@主机 或 SSH 别名，直连时跳板留空。")
    match=re.fullmatch(r"(?:(?:~|/home/[a-zA-Z0-9_.-]+)/)?(lite3_lab(?:_[a-f0-9]{10}|_new)?)/?",folder)
    if not match:
        raise ValueError("请填上传成功行的目录，如 ~/lite3_lab 或带后缀的目录。")
    # These are the only two remote commands. No hand data enters a shell.
    command="bash ~/"+match[1]+"/lab.sh hand"+(" --walk" if walk else "")
    ssh=str(Path(os.environ["SystemRoot"])/"System32/OpenSSH/ssh.exe") if os.name=="nt" else "ssh"
    return [ssh,"-T","-o","ConnectTimeout=10","-o","ServerAliveInterval=3",
            "-o","ServerAliveCountMax=2"]+(["-J",jump] if jump else [])+[host,command]


def frame_sign(sample,now):
    if sample is None or not 0<=now-sample.time<=.18:
        return "stop"
    if sample.command=="stop" or sample.count>1:
        return "stop"
    if not sample.count:
        return "none"
    return sample.command if sample.command in NAMES else "unknown"


def reply(line,sample,now):
    fields=line.split()
    if (len(fields)!=4 or fields[0]!="L3POLL" or not re.fullmatch("[0-9a-f]{16}",fields[1])
            or fields[2] not in LABELS or fields[3] not in STATES):
        raise ValueError("狗端回显格式异常")
    return fields[1]+" "+frame_sign(sample,now),fields[2],fields[3]


def send(proc,text):
    proc.stdin.write((text+"\n").encode("ascii"))
    proc.stdin.flush()


def handshake(proc,walk,ask=input):
    confirmed=False
    for line in proc.stdout:
        line=line.decode("utf-8","replace").strip()
        if line.startswith("L3CONFIRM "):
            node=line.split(" ",1)[1]
            if not walk or confirmed or not re.fullmatch(r"/[a-zA-Z0-9_/]+",node):
                raise ValueError("确认请求与会话不符")
            answer=ask("现场确认后手输完整确认行，回车取消 > ").strip()
            if answer!="WALK "+node:
                raise ValueError("已取消，未授权运动")
            send(proc,answer)
            confirmed=True
        elif line.startswith("L3BEGIN "):
            if line!=("L3BEGIN WALK" if walk else "L3BEGIN ECHO") or walk!=confirmed:
                raise ValueError("狗端模式不匹配")
            return
        else:
            print(line,flush=True)
    raise RuntimeError("连接未建立。检查 Windows SSH、跳板、目录和新版上传包。")


def display(proc,walk,index):
    root=tk.Tk()
    root.title("Lite3  ·  电脑手势 / "+("实机运动" if walk else "只读回显"))
    root.configure(bg="#09111b")
    def label(text,color="#dfedf5",size=15):
        item=tk.Label(root,text=text,font=("Microsoft YaHei UI",-size,"bold"),
                      bg="#09111b",fg=color,anchor="w",justify="left")
        item.pack(fill="x",padx=18,pady=4)
        return item
    label("实机运动  /  请由队友持手柄值守" if walk else "只读回显  /  不发送速度",
          "#ff8984" if walk else "#75dfbc",20)
    video=tk.Canvas(root,width=416,height=240,bg="#111d2b",highlightthickness=0)
    video.pack(padx=18,pady=5)
    picture=video.create_image(208,120)
    local=label("电脑   ·   正在打开摄像头")
    remote=label("狗端   ·   等待连接","#84d4ff")
    status=label("待机","#ffc979",17)
    label("竖拇指准备  →  保持食指向上、向左或向右\n张掌停止，握拳取消。每次动作后先收手。","#a3bdcb",14)
    label("Esc 结束连接    /    手势不能代替手柄急停","#ffad9c",14)
    root.bind("<Escape>",lambda e:root.quit())
    root.protocol("WM_DELETE_WINDOW",root.quit)
    lines=Queue(16)
    def reader():
        try:
            for data in proc.stdout:
                lines.put(data.decode("utf-8","replace").strip())
        finally:
            lines.put(None)
    threading.Thread(target=reader,daemon=True).start()
    cam=Webcam(index)
    active=False
    stop_pending=False
    latest=last_ack=None
    last_poll=time.monotonic()
    errors=[]
    def tick():
        nonlocal latest,last_ack,last_poll,active,stop_pending
        try:
            now=time.monotonic()
            sample=cam.read()
            if cam.error:
                raise RuntimeError(cam.error)
            if walk and active and root.focus_displayof() is None:
                stop_pending=True
            if sample is not None:
                # Never skip a palm, loss of hand, or release between two SSH polls.
                current=frame_sign(sample,now)
                if walk and (current=="stop" or (latest and latest.command in ("forward","left","right")
                                                 and current!=latest.command)):
                    stop_pending=True
                latest=sample
                video.photo=ImageTk.PhotoImage(sample.preview)
                video.itemconfigure(picture,image=video.photo)
                local.configure(text="电脑   ·   "+LABELS[current])
                if not active and now-sample.time<=.18:
                    send(proc,"READY WALK" if walk else "READY ECHO")
                    last_poll=now
                    active=True
            if not active and now-cam.started>20:
                raise RuntimeError("没有收到电脑摄像头画面")
            if active and (now-latest.time>.45 or now-last_poll>(12. if last_ack is None else 1.5)):
                raise RuntimeError("摄像头或 SSH 响应中断")
            while True:
                try:
                    line=lines.get_nowait()
                except Empty:
                    break
                if line is None:
                    raise RuntimeError("狗端已结束，请核对终端提示")
                if not line.startswith("L3POLL "):
                    print(line,flush=True)
                    continue
                if not active:
                    raise RuntimeError("狗端提前请求动作")
                last_poll=time.monotonic()
                answer,ack,phase=reply(line,None if stop_pending else latest,last_poll)
                send(proc,answer)
                stop_pending=False
                if last_ack!=(ack,phase):
                    last_ack=ack,phase
                    remote.configure(text="狗端收到   ·   "+LABELS[ack])
                    text=STATES[phase] if walk else "仅回显   ·   不驱动底盘"
                    status.configure(text=text)
                    print("狗端收到",LABELS[ack],"/",text,flush=True)
            root.after(10,tick)
        except Exception as exc:
            errors.append(exc)
            root.quit()
    root.after(10,tick)
    try:
        root.mainloop()
    finally:
        proc.stdin.close()
        cam.close()
        root.destroy()
        cam.worker.join(timeout=1)
    if errors:
        raise errors[0]


def main():
    print("Lite3 · 电脑摄像头 → SSH → 感知主机\n1 只读回显（默认）   2 实机点动   Q 退出")
    choice=input("请选择 > ").strip() or "1"
    if choice not in ("1","2"):
        return
    walk=choice=="2"
    host=input("感知主机（用户名@地址，或已配置的 SSH 别名） > ").strip()
    jump=input("跳板（用户名@地址，直连或已配跳板时回车） > ").strip()
    folder=input("上传目录（默认 ~/lite3_lab） > ").strip() or "~/lite3_lab"
    index=int(input("电脑摄像头编号（默认 0） > ").strip() or "0")
    if index not in range(6):
        raise ValueError("摄像头编号应为 0 到 5")
    argv=ssh_args(host,jump,folder,walk)
    if walk:
        print("先完成标定和只读预检。保持狗端相机运行。确认转身范围、方向、制动和手柄接管。")
    print("正在连接",host,"。若 SSH 要求登录，请在此终端按提示操作。",flush=True)
    proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        handshake(proc,walk)
        display(proc,walk,index)
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=2)
        proc.stdout.close()
        print("连接已结束。实机请现场确认已停稳。")


if __name__=="__main__":
    try:
        main()
    except (ValueError,EOFError,KeyboardInterrupt,OSError,RuntimeError,tk.TclError) as exc:
        print("已结束",exc)
        sys.exit(1)
