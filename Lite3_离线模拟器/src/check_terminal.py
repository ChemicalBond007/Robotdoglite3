"""Regression test the actual Tk dispatcher without a webcam, speech or robot."""
import math
import sys
import time
import tkinter as tk
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path

from PIL import Image
from gesture_input import HoldGate, Sample, hand_command
from sim_app import SimulatorWindow
from sim_world import DT, RobotPose, TURN_TO_FRONT
from scene_objects import DOG


def check_gate():
    # Mirrored left and right hands, including a weak model response.
    for mirror in (1,-1):
        hand=[(0,0)] + [(0,-50)]*20
        hand[9]=(0,-100)
        hand[2:5]=[(35*mirror,-52),(43*mirror,-10),(44*mirror,32)]
        assert hand_command("Thumb_Down",.9,hand)=="scan"
        assert hand_command("None",.2,hand)=="scan"
        assert hand_command("Victory",.99,hand) is None
        assert hand_command("Open_Palm",.85,hand)=="stop"
        hand[4]=(44*mirror,-130)
        assert hand_command("Thumb_Up",.8,hand)=="start"
        assert hand_command("Thumb_Down",.9,hand) is None
        hand[4]=(44*mirror,-52)
        assert hand_command("Closed_Fist",.9,hand)=="cancel"
    gate=HoldGate()
    assert not gate.sample("start",10)
    assert not gate.sample("start",10.25)
    assert gate.sample("start",10.5)=="start"
    assert not gate.sample("start",11)
    assert not gate.sample(None,11.1)
    assert not gate.sample("start",11.2)
    assert not gate.sample("start",11.45)
    assert not gate.sample("start",11.7)
    assert gate.sample("stop",11.71)=="stop"
    assert not gate.sample("stop",11.8)
    gate.sample(None,12)
    gate.sample(None,12.3)
    assert gate.sample("stop",12.31)=="stop"
    assert not gate.sample("left",12.4)
    assert not gate.sample("left",13.2)  # stale gap cannot trigger motion


def check_manual(app,until,command):
    # A withdrawn Tk window cannot take desktop focus. Keep the real dispatcher
    # and physics, and switch only the scene focus predicate for the key events.
    def key(name,state=0):
        return SimpleNamespace(keysym=name,state=state)
    def settled():
        return not app.manual and app.playback.pending is None
    def tap(*names):
        for name in names:
            assert app.key_down(key(name))=="break"
            app.key_up(key(name))
        until(settled)
    sim=app.sim
    start=sim.robot_pose
    original=sim.start_pose
    assert app.canvas.bind("<B3-Motion>") and app.root.bind("<KeyRelease>")
    try:
        app.scene_focus=lambda:False
        for name in "wasdqe":
            assert app.key_down(key(name)) is None
        assert not app.manual
        app.scene_focus=lambda:True
        app.key_down(key("a",4))  # Ctrl+A
        assert not app.manual
        for name,dx,dy,angle in (("w",0,1,0),("s",0,0,0),("a",-1,0,0),
                                 ("d",0,0,0),("q",None,None,-75*DT),("e",0,0,0)):
            tap(name)
            p=sim.robot_pose
            if dx is not None:
                assert abs(p.right-start.right-dx*.45*DT)<1e-6
                assert abs(p.forward-start.forward-dy*.45*DT)<1e-6
            assert abs(p.heading_deg-start.heading_deg-angle)<1e-6
        before=sim.travelled
        tap("w","d")
        assert math.isclose(sim.travelled-before,.45*DT)
        command("start")
        app.key_down(key("w"))
        assert not app.playing and app.manual
        before=sim.travelled
        until(lambda:sim.travelled>before+.06)
        app.key_up(key("w"))
        until(settled)
        before=sim.robot_pose.heading_deg
        x=round(app.offset[0]+120*app.display_scale)
        y=round(app.offset[1]+150*app.display_scale)
        dx=round(20*app.display_scale)
        app.begin_drag(SimpleNamespace(x=x,y=y,num=3))
        app.drag(SimpleNamespace(x=x+dx,y=y))
        app.end_drag(None)
        until(settled)
        assert abs(sim.robot_pose.heading_deg-before-.30*dx/app.display_scale)<1e-6
        app.key_down(key("s"))
        app.scene_focus=lambda:False
        app.focus_out(None)
        app.root.update_idletasks()
        assert not app.manual
        app.scene_focus=lambda:True
        app.key_down(key("e"))
        app.key_down(key("Escape"))
        assert not app.manual

        # Reproduce the rounded X +0.49, Y +0.35, +98° in the object editor.
        wall=RobotPose(.494,.35,98.)
        pivot=wall.advance(-TURN_TO_FRONT)
        approach=RobotPose(pivot.right,pivot.forward,105.5).advance(TURN_TO_FRONT)
        def face_wall():
            app.place_robot(approach)
            sim.travelled=7.27
            tap("q")
            assert sim.result.reason=="ground plane unconfirmed" and sim.can_retreat
            assert sim.guard.state=="STOPPED" and not app.playing
            assert abs(sim.robot_pose.right-wall.right)<1e-6
        app.show_editor(True)
        app.panel.select(DOG)
        face_wall()
        blocked=sim.robot_pose
        tap("w")
        assert sim.robot_pose==blocked
        tap("s")
        assert not sim.can_retreat and sim.guard.state=="WAITING" and not app.playing
        assert sim.result.state=="CLEAR" and math.isclose(sim.travelled,7.27+.45*DT)
        assert sim.robot_pose.right<blocked.right and app.editing
        face_wall()
        app.key_down(key("w"))
        app.key_down(key("q"))
        until(lambda:not sim.can_retreat)
        app.key_up(key("q"))
        until(settled)
        assert sim.robot_pose.heading_deg<=68.01 and math.isclose(sim.travelled,7.27)
        app.key_down(key("w"))  # key repeat must not re-start an interrupted advance
        assert not app.manual
        app.key_up(key("w"))
        tap("w")
        assert sim.travelled>7.27 and not app.playing
        face_wall()
        # Tk reports a one-pixel canvas for a withdrawn test window.
        app.display_scale=1.
        app.offset=(0,0)
        app.begin_drag(SimpleNamespace(x=120,y=150,num=3))
        app.drag(SimpleNamespace(x=200,y=150))
        app.end_drag(None)
        until(settled)
        assert sim.robot_pose.heading_deg>110 and not sim.can_retreat
        app.show_editor(False)
        face_wall()
        for cmd in ("forward","start","cancel"):
            command(cmd)
            assert not app.playing and not app.console.move and sim.can_retreat
        command("back")
        until(lambda:not app.console.move)
        assert math.isclose(sim.travelled,7.32) and sim.result.state=="CLEAR"
        assert not app.playing and not sim.can_retreat
        face_wall()
        command("left")
        until(lambda:not app.console.move)
        assert abs(sim.robot_pose.heading_deg-68)<.001 and not sim.can_retreat
        sim.guard.stop("locked")
        app.key_down(key("q"))
        assert not app.manual
    finally:
        del app.scene_focus
        app.show_editor(False)
        sim.start_pose=original
        command("reset")


def check_window():
    root=tk.Tk()
    root.withdraw()
    errors=[]
    root.report_callback_exception=lambda kind,value,tb:errors.append(value)
    app=SimulatorWindow(root)
    c=app.console
    spoken=[]
    app.speak=spoken.append
    def until(condition):
        end=time.monotonic()+15
        while not condition():
            root.update()
            if errors: raise errors[0]
            assert time.monotonic()<end, c.log.get("1.0","end")
            time.sleep(.005)
    def command(text):
        c.fill(text)
        c.enter()
    try:
        assert not c.cam and not app.playing and "mediapipe" not in sys.modules
        check_manual(app,until,command)
        command("right")
        until(lambda:not c.move)
        assert math.isclose(app.sim.robot_pose.heading_deg,30)
        command("左转")
        until(lambda:not c.move)
        assert math.isclose(app.sim.robot_pose.heading_deg,0,abs_tol=.001)
        command("forward")
        until(lambda:not c.move)
        assert math.isclose(app.sim.travelled,.20)
        command("start")
        until(lambda:app.playback.pending is not None)
        command("stop")
        position=app.sim.robot_pose
        until(lambda:app.playback.pending is None)
        assert position==app.sim.robot_pose and not app.playing
        command("reset")
        assert app.sim.travelled==0
        # Send recognized frames through the same gate and dispatcher as live input.
        img=Image.new("RGB",(160,120))
        fake=SimpleNamespace(error=None,started=time.monotonic(),close=lambda:None,
                             worker=SimpleNamespace(join=lambda timeout:None))
        c.cam=fake
        def present(key,moment):
            fake.read=lambda:Sample(moment,img,key,1)
            c.update_camera(moment)
        for moment in (10,10.25,10.5,10.6):
            present("start",moment)
        assert app.playing and c.log.get("1.0","end").count("HAND")==1
        present("stop",10.61)
        assert not app.playing
        c.camera(False)
        command("start")
        command("cancel")
        assert not app.playing and app.sim.guard.state=="WAITING"
        app.sim.guard.stop("测试锁停")
        for cmd in ("forward","back","left","right","start","cancel"):
            command(cmd)
            assert not c.move and not app.playing and app.sim.guard.state=="STOPPED"
        command("reset")
        app.sim.imu_missing=True
        command("forward")
        assert not c.move
        app.sim.imu_missing=False
        app.layout.set("12 cm 障碍")
        app.load_layout()
        command("forward")
        assert not c.move and not app.playing
        command("gauges")
        assert "拇指向下" in c.log.get("1.0","end")
        command("scan")
        assert "6 块表盘" in spoken[-1] and "3号" in spoken[-1] and "4号" in spoken[-1]
        assert "6 块表盘" in c.log.get("1.0","end")
        assert app.cam_mode.get()=="表盘识别" and not app.playing
        c.recall(-1)
        assert c.entry.get()=="scan"
        app.show_editor(True)
        app.show_editor(False)
        command("start && forward")
        assert not app.playing and not c.move and "未知指令" in c.log.get("1.0","end")
        command("help")
        command("status")
        assert not hasattr(app,"go") and not hasattr(app,"single")
        command("cd ~/lite3_lab_123456abcd")
        assert c.lab.cwd=="~/lite3_lab_123456abcd"
        command("cd ~/lite3_lab")
        command("bash lab.sh go --walk")
        assert not c.lab.pending and not app.playing and not c.lab.camera
        command("bash ~/lite3_lab/lab.sh camera")
        assert c.lab.camera
        command("bash ./lab.sh gauge --once")
        assert "6 块表盘" in c.log.get("end-2l","end")
        command("bash lab.sh gauge --field")
        assert c.lab.monitor=="赛场视觉"
        c.interrupt()
        assert not c.lab.monitor and c.lab.camera
        app.layout.set("空地")
        app.load_layout()
        for mode in ("avoid","straight","step","go"):
            command("mode "+mode)
            assert not app.playing
        for arg in ("check","step","go","check --walk","go --start-turn","go --walk ; echo"):
            command("bash lab.sh "+arg)
            assert not c.lab.pending and not app.playing and not app.sim.travelled
        command("bash lab.sh go --walk")
        assert c.lab.pending and not app.playing
        assert not app.take_control()
        command("")
        assert not app.playing and not c.lab.pending
        command("bash lab.sh go --walk")
        command("WALK /not-a-receiver")
        assert not app.playing and not c.lab.pending
        command("bash lab.sh go --walk")
        command("WALK /sim/lite3_base")
        assert app.playing and app.sim.task=="go"
        c.interrupt()
        assert not app.playing and not any(line.startswith("WALK") for line in c.history)
        command("bash lab.sh step --walk")
        command("WALK /sim/lite3_base")
        assert app.sim.task=="step" and app.playing
        until(lambda:not app.playing)
        assert app.sim.navigator.arrived and abs(app.sim.travelled-.5)<.015
        command("reset")
        command("source /opt/ros/foxy/setup.bash")
        command("python3 ~/lite3_lab/lite3_ros.py --step")
        assert c.lab.pending
        command("WALK")
        until(lambda:not c.move)
        assert math.isclose(app.sim.travelled,.05)
        with TemporaryDirectory() as tmp:
            from lab_capture import frames,read_meta
            c.lab.folder=Path(tmp)
            command("bash lab.sh record --seconds 1 --fps 5 --color")
            assert c.lab.capture
            until(lambda:not c.lab.capture)
            with next(Path(tmp).glob("*/depth.l3cap")).open("rb") as stream:
                read_meta(stream)
                assert 1<=len(list(frames(stream)))<=5
            assert list(Path(tmp).glob("*/depth_color/*.png"))
        c.interrupt()
        assert not c.lab.camera
        if errors: raise errors[0]
    finally:
        app.close()


if __name__=="__main__":
    check_gate()
    check_window()
    print("PASS: wall retreat, WASD/QE, mouse, focus, terminal, gate, stop priority, stale frames, seven actions, IMU, lockout, readout, history")
