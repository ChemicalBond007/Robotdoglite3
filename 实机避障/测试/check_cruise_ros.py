"""Offline harness for the actual ROS runner. No ROS, camera or real publishers."""
import contextlib, io, os, sys, tempfile, signal, time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as M
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"程序"))
from check_cruise import CAL,PIVOT,header,odom,scene,intrinsics
import lab_run
from cruise_feedback import endpoint_ids

OBS=scene(intrinsics(4),0,0,0,[])
NEAR=(*OBS[:2],replace(OBS[2],state="DANGER",reason="obstacle",forward_m=.17,
                        right_m=.16,height_m=.20))
class Twist:
    def __init__(self):
        self.linear=M(x=0.);self.angular=M(z=0.)

def fake_run(mode, native=False, short=False, triangle=False,cone=False):
    folder=Path.cwd().resolve()
    walk=mode not in ("monitor","monitor_near")
    callbacks={}
    sent=[]
    publishers=[]
    handlers={}
    clock=M(t=100.,idx=0,y=0.,fired=False,closed=False)
    def now():return round(clock.t*1.e9)
    def sub(t,name,fn,q):
        callbacks[name]=fn
        return name
    def pub(t,name,q):
        assert t is Twist and name=="/cmd_vel" and walk and not publishers
        publishers.append(name)
        return M(get_subscription_count=lambda:1,publish=lambda m:sent.append((clock.t,m.linear.x,m.angular.z)))
    def info(topic):
        kinds={"/leg_odom":"geometry_msgs/msg/PoseWithCovarianceStamped","/leg_odom2":"nav_msgs/msg/Odometry","/imu/data":"sensor_msgs/msg/Imu"}
        if native: assert topic!="/leg_odom"
        return [M(node_namespace="/",node_name="motion_receiver",topic_type=kinds[topic],endpoint_gid=[1]*24)]
    def counts(t):
        if t=="/cmd_vel_corrected":
            return int(mode=="other" and clock.y>.1)
        return len(publishers)
    node=M(create_subscription=sub,destroy_subscription=lambda key:callbacks.pop(key),
           create_publisher=pub,get_clock=lambda:M(now=lambda:M(nanoseconds=now())),
           get_publishers_info_by_topic=info,
           get_subscriptions_info_by_topic=lambda t:[M(node_name="motion_sender",node_namespace="/",topic_type="geometry_msgs/msg/Twist")],
           count_publishers=counts,destroy_node=lambda:None)
    def poll():
        if clock.idx%4:return None
        if mode=="lost" and clock.y>.12:return None
        if mode=="monitor_near" or mode=="start_near" or (mode=="near" and clock.y>.12):
            return header(now()-50000,"depth"),clock.t+.35,*NEAR
        return header(now()-50000,"depth"),clock.t+.35,*OBS
    def spin(node,timeout_sec):
        dt=max(.005,min(.02,timeout_sec))
        clock.idx+=1
        clock.t+=dt
        assert clock.t<170., "hung"
        if sent and mode!="stalled":clock.y+=dt*sent[-1][1]
        if "/leg_odom2" not in callbacks:return
        a,b=odom(now()-50000,0.,clock.y,6. if mode=="drift" and clock.y>.1 else 0.,not native)
        if "/imu/data" in callbacks:
            callbacks["/imu/data"](M(header=header(now(),"base_link"),linear_acceleration=M(x=0,y=0,z=9.81)))
        if "/leg_odom" in callbacks:callbacks["/leg_odom"](a)
        if mode=="pairfault" and clock.y>.10:b.child_frame_id="fake"
        callbacks["/leg_odom2"](b)
        if clock.y>3.5 and not clock.fired:
            clock.fired=True
            handlers[signal.SIGINT](signal.SIGINT,None)
    ros=M(init=lambda args:None,create_node=lambda name:node,spin_once=spin,ok=lambda:not clock.closed,shutdown=lambda:setattr(clock,'closed',True))
    modules={'rclpy':ros,'rclpy.qos':M(qos_profile_sensor_data=1,QoSProfile=M),
             'sensor_msgs.msg':M(Imu=object),'geometry_msgs.msg':M(Twist=Twist,PoseWithCovarianceStamped=object),
             'nav_msgs.msg':M(Odometry=object)}
    def bridge(n,f):
        return ('odom','base_link'),endpoint_ids(n,all(f))
    def confirmation(*args,**kw):
        assert walk
        if mode=="cancel":raise RuntimeError("cancelled mock")
        return "/motion_sender"
    fake_time=M(monotonic=lambda:clock.t, time_ns=now,strftime=time.strftime,
                sleep=lambda secs:setattr(clock,"t",clock.t+secs))
    fake_args=M(mode="cruise",seconds=4,walk=walk,odom_topic="/leg_odom2",start_turn=False,
                boxes=short or triangle,short_test=short,triangle=triangle,cone=cone,base_cm=40.)
    out=io.StringIO()
    with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,modules),patch.object(lab_run,"time",fake_time),patch('lab_run.signal.signal',side_effect=lambda s,v:handlers.setdefault(s,v)),patch.object(lab_run,'CalibratedDepthStream',return_value=M(poll=poll,close=lambda:None)),patch('cruise_feedback.check_bridge',side_effect=bridge),patch("motion_time.MotionTime",return_value=M(convert=lambda kind,stamp:stamp)),patch("lab_run.confirm",side_effect=confirmation),contextlib.redirect_stdout(out):
        try:
            os.chdir(tmp)
            try:ok=lab_run.run(fake_args,(CAL,PIVOT,.45))
            except RuntimeError as err:
                assert mode=="cancel" and "cancelled" in str(err),err
                ok=False
            if mode=="cancel":
                assert not publishers and not sent
            else:
                result=next(Path("runs").glob("*/cruise.txt")).read_text(encoding="utf8")
                if triangle:
                    assert next(Path("runs").glob("*-cone-*/turns.csv" if cone else "*-triangle-*/turns.csv")).is_file()
                assert bool(ok)==(mode in ("monitor","manual","finish")), (mode,ok,result,out.getvalue()[-600:])
                if short:
                    assert all(v in (0.,.1) and w==0. for _,v,w in sent)
                    assert "已回线" not in result
                if walk:
                    if mode=="start_near":
                        assert not sent
                        return
                    assert publishers==["/cmd_vel"] and len(sent)>10
                    assert all(cmd[1:]==(0.,0.) for cmd in sent[-10:])
                    assert any(cmd[1]>0. for cmd in sent)
                    if mode=="manual":
                        assert clock.y>3.5 and '已稳定' in result
                    elif mode=="finish":
                        assert short and .50<=clock.y<.53 and '已稳定' in result and '到点停车' in result
                    else:
                        assert clock.y<.30
                else:
                    assert not publishers and not sent
        finally:os.chdir(folder)
    print("Mock ROS:", "boxstep" if short else "cone" if cone else "triangle" if triangle else "cruise",mode, "native" if native else "paired", "published to memory",len(sent),"y=%.3f"%clock.y, "OK")


def check_preflight():
    import subprocess
    settings=(CAL,PIVOT,.45)
    for flag in ("--triangle","--short-test","--cone"):
        cmd=['lab_run.py','cruise','--boxes',flag,'--walk']
        if flag=="--cone":
            cmd+=["--triangle","--base-cm","42"]
        with patch.object(sys,'argv',cmd), patch.object(lab_run,"load_settings",return_value=settings) as load, \
                patch.object(lab_run,"run",return_value=True) as run,patch("subprocess.run") as probe:
            probe.return_value=M(returncode=1)
            assert lab_run.main()==1 and not run.called
            assert "--walk" not in probe.call_args.args[0] and flag in probe.call_args.args[0]
            if flag=="--cone":
                assert probe.call_args.args[0][-3:]==["--cone","--base-cm","42.0"]
            assert probe.call_args.kwargs["stdin"]==subprocess.DEVNULL
            probe.return_value=M(returncode=0)
            load.side_effect=[settings,(CAL,PIVOT,.50)]
            assert lab_run.main()==2 and not run.called
            load.side_effect=None
            assert lab_run.main()==0 and run.call_count==1 and run.call_args.args[0].walk
    print("PASS separate static preflight, veto on failure and changed calibration")

if __name__=="__main__":
    for scenario in ('monitor','cancel','manual','lost','other','pairfault'):
        fake_run(scenario)
        if scenario!='pairfault':
            fake_run(scenario,True)
    for scenario in ('monitor','cancel','finish','lost','other','pairfault','start_near','near','drift','stalled'):
        fake_run(scenario,short=True)
        if scenario!='pairfault':
            fake_run(scenario,True,short=True)
    for scenario in ('monitor','monitor_near','cancel','manual','lost','other','pairfault','start_near'):
        fake_run(scenario,triangle=True)
        fake_run(scenario,triangle=True,cone=True)
        if scenario!='pairfault':
            fake_run(scenario,True,triangle=True)
    check_preflight()
