"""Lite3 side of the gesture link. Default is a local echo, with no ROS imports."""
import argparse
import math
import os
from pathlib import Path
import secrets
import select
import socket
import sys
import time


SIGNS = {"none","unknown","start","stop","cancel","forward","left","right","scan","exit"}
DIRECTIONS = {"forward","left","right"}
ZERO = (0.,0.)
TIMEOUT = .30
HOLD = .50
MAX_ACTION = 2.


class GestureGate:
    """One thumb-up authorizes at most one held direction. Remain stopped after release."""
    class NoProgress(ValueError):
        """Valid pose feedback but insufficient movement after an action started."""

    turn_timeout = MAX_ACTION
    turn_goal = 30.
    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = "REST"
        self.candidate = self.action = None
        self.since = self.armed = self.began = None
        self.origin = None
        return ZERO

    def tick(self, sign, now, pose, ready):
        if sign in ("stop","cancel","scan") or sign not in SIGNS:
            return self.reset()
        if self.action:
            limit = MAX_ACTION if self.action=="forward" else self.turn_timeout
            if sign != self.action or now-self.began >= limit:
                return self.reset()
            return self.velocity(pose,now)
        if not ready:
            return self.reset()
        if self.phase=="ARMED" and (sign=="none" or now-self.armed >= 6.):
            return self.reset()
        if sign!=self.candidate:
            self.candidate,self.since=sign,now
        held=now-self.since
        if self.phase=="REST" and sign=="none" and held>=.30:
            self.phase="WAIT"
        elif self.phase=="WAIT" and sign=="start" and held>=HOLD:
            self.phase,self.armed="ARMED",now
        elif self.phase=="ARMED" and sign in DIRECTIONS and held>=HOLD:
            self.phase,self.action,self.began,self.origin="MOVE",sign,now,pose
            return self.velocity(pose,now)
        return ZERO

    def velocity(self,pose,now):
        if pose is not None:
            x,y,deg=pose
            x0,y0,h0=self.origin
            a=math.radians(h0)
            f=(x-x0)*math.sin(a)+(y-y0)*math.cos(a)
            r=(x-x0)*math.cos(a)-(y-y0)*math.sin(a)
            turn=(deg-h0+180.)%360.-180.
            if not all(math.isfinite(v) for v in (r,f,turn)):
                raise ValueError("无效里程计")
            if self.action=="forward":
                if abs(r)>.05 or abs(turn)>5. or f<-.02:
                    raise ValueError("直行偏离或方向异常")
                if f>=.20:
                    return self.reset()
                progress=f>=.015
            else:
                signed=turn if self.action=="right" else -turn
                if math.hypot(r,f)>.06 or signed < -3.:
                    raise ValueError("转向偏离或方向异常")
                if signed>=self.turn_goal:
                    return self.reset()
                progress=signed>=2.
            if now-self.began>.8 and not progress:
                raise self.NoProgress("未检测到预期位移或转向")
        if self.action=="forward":
            return .10,0.
        # ROS Twist uses positive angular.z for a left turn.
        return 0.,math.radians(15 if self.action=="left" else -15)


class HandLink:
    """One outstanding poll over SSH. Expiry is measured on the robot, not the PC."""
    def __init__(self,walk):
        self.walk=walk
        self.gate=GestureGate()
        self.token=None
        self.buffer=b""
        self.deadline=None
        self.sign="none"
        self.settled=None
        self.log=[]

    def confirm(self,receiver):
        if not self.walk:
            raise RuntimeError("回显模式不允许授权")
        print("L3CONFIRM",receiver,flush=True)
        return sys.stdin.buffer.readline(256).decode("ascii").strip()

    def open(self):
        mode="WALK" if self.walk else "ECHO"
        print("L3BEGIN",mode,flush=True)
        if sys.stdin.buffer.readline(64).strip()!=("READY "+mode).encode("ascii"):
            raise RuntimeError("电脑端没有就绪，取消")
        # A blocked SSH channel must never block the control loop.
        os.set_blocking(0,False)
        os.set_blocking(1,False)
        self.started=time.monotonic()

    def read_pipe(self):
        return os.read(0,128) if select.select([0],[],[],0)[0] else None

    def write_pipe(self,packet):
        if os.write(1,packet)!=len(packet):
            raise RuntimeError("手势链路写入失败")

    def receive(self,data,now):
        if not data:
            raise RuntimeError("电脑端已断开")
        self.buffer+=data
        if len(self.buffer)>80 or self.token is None or now>=self.deadline:
            raise ValueError("手势响应超时或格式错误")
        if b"\n" not in self.buffer:
            return
        line,tail=self.buffer.split(b"\n",1)
        parts=line.decode("ascii").split()
        if tail or len(parts)!=2 or parts[0]!=self.token or parts[1] not in SIGNS:
            raise ValueError("手势响应无效或已过期")
        self.sign=parts[1]
        self.buffer,self.token=b"",None
        # Bound the age of the last accepted response by its original request.
        self.deadline=self.requested+TIMEOUT

    def poll(self,now,ctl=None):
        if self.deadline is not None and now>=self.deadline:
            raise RuntimeError("手势链路超时")
        if now-self.started>=180.:
            raise RuntimeError("已到 3 分钟会话上限")
        data=self.read_pipe()
        if data is not None:
            self.receive(data,now)
        if self.sign=="exit":
            raise RuntimeError("电脑端请求结束")
        velocity,phase=self.advance(now,ctl)
        if self.token is None:
            self.token=secrets.token_hex(8)
            self.requested=now
            if self.deadline is None:
                self.deadline=now+TIMEOUT
            packet="L3POLL {} {} {}\n".format(self.token,self.sign,phase).encode("ascii")
            self.write_pipe(packet)
        return velocity if ctl is not None else ZERO

    def advance(self,now,ctl):
        """Shared gesture gate, odometry bounds and clearance veto for both inputs."""
        if self.walk != (ctl is not None):
            raise RuntimeError("手势模式不匹配")
        ready,pose=True,None
        if ctl is not None:
            if ctl.guard.state!="FORWARD":
                ready=False
            elif not ctl.last_clear or not ctl.poses:
                raise RuntimeError("前方通道受阻或缺少里程计")
            else:
                # Use the latest measured rotation centre, not integrated commands.
                pose=ctl.mission.relative(ctl.poses[-1][1])
                if not all(math.isfinite(x) for x in pose):
                    raise ValueError("无效位姿")
                if self.settled is None:
                    self.settled=now,pose
                t,(x,y,h)=self.settled
                stable=(math.hypot(pose[0]-x,pose[1]-y)<=.03 and abs((pose[2]-h+180)%360-180)<=3.)
                if not self.gate.action and not stable:
                    if self.gate.phase!="REST":
                        raise RuntimeError("等待手势时机身移动")
                    self.settled=now,pose
                ready=stable and now-t>=.40 and ctl.clear_count>=5
        if not ready and self.gate.action and pose is None:
            raise RuntimeError("感知或运动链路未就绪")
        old=self.gate.action
        velocity=self.gate.tick(self.sign,now,pose,ready)
        if ctl is not None and velocity[1]:
            # The logged map has 2.5 cm cells and its origin is the chassis pivot.
            # Only veto observed obstructions. Blind sides still need a spotter.
            x,y,_=pose
            nav=ctl.mission
            row,col=(nav.observed==2).nonzero()
            if ((col/40.-3.-x)**2 + (4.4-row/40.-y)**2 < nav.turn_margin**2).any():
                raise ValueError("转身范围内有已观测的障碍")
        if old and not self.gate.action:
            self.settled=None
        phase=self.gate.phase if ready or self.gate.action else "CHECK"
        if ctl is not None:
            self.log.append((round(now-self.started,3),self.sign,phase,*velocity))
        return velocity,phase


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk",action="store_true")
    args=parser.parse_args()
    link=HandLink(args.walk)
    print("感知主机",socket.gethostname(),"目录",Path.cwd(),flush=True)
    if not args.walk:
        print("只回显手势，无 ROS 速度发布",flush=True)
        link.open()
        while True:
            link.poll(time.monotonic())
            time.sleep(.05)
    from lab_run import run
    from lab_setup import load_settings
    args.mode,args.odom_topic,args.start_turn="hand","/leg_odom2",False
    return run(args,load_settings(Path.cwd()),hands=link)


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,ImportError,RuntimeError,ValueError,OSError) as error:
        print("手势会话结束",error,file=sys.stderr)
        sys.exit(1)
