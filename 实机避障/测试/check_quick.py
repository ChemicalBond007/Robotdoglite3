"""Run the published paste package through the real controller with in-memory ROS."""
import ast,base64,hashlib,io,math,runpy,sys,time,zipfile,tempfile,signal
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as M
from contextlib import redirect_stdout

class Twist:
    def __init__(self):
        self.linear=M(x=0.)
        self.angular=M(z=0.)

def check_trial(quick,direct=False):
    """Check the TEST -> Enter -> Q path using a live-rate synthetic sign stream."""
    c=M(t=0.,started=False)
    phases=[]
    def ready(*_):
        if c.started and c.t<9.:
            c.t+=.05
            return [],[],[]
        return [1],[],[]
    class Feed:
        picture=True
        def check(self):
            assert 'rclpy' not in sys.modules
        def fresh(self):
            c.started=True
            self.t=c.t
        def drain(self):
            self.check()
            if c.t-self.t<.165:
                return False
            self.t=c.t
            if direct:
                self.sign='none' if c.t<1.4 else 'cancel' if c.t<2.15 else 'left'
            else:
                self.sign='none' if c.t<1. or c.t>3.55 else 'start' if c.t<2.2 else 'right'
            return True
        def status(self,phase):
            phases.append(phase)
    mode='TEST POINT' if direct else 'TEST'
    output=io.StringIO()
    with patch('sys.stdin',io.StringIO(mode+'\n\nQ\n')),patch('time.monotonic',side_effect=lambda:c.t),\
            patch.dict(quick['choose'].__globals__,select=M(select=ready)),redirect_stdout(output):
        assert quick['choose'](Feed(),M(heartbeat=M(value=1))) is None
    assert 'TEST DONE' in phases and phases[-1]=='VIEW'
    if direct:
        assert 'TEST MOVE LEFT 29/30 deg' in phases
        assert 'TEST POINT LEFT 2.0s 0%' in phases
        assert 'TEST POINT LEFT 1.0s 50%' in phases or 'TEST POINT LEFT 1.0s 49%' in phases
        assert '还需保持 2.0 秒' in output.getvalue() and '还需保持 1.0 秒' in output.getvalue()
        assert 'TEST STOPPED' not in phases and 'TEST ARMED' not in phases
        print('PASS TEST POINT -> brief fist, countdown, simulated left, hold, done -> menu -> Q, no ROS')
        return
    assert 'TEST MOVE RIGHT 29/30 deg' in phases
    assert any('ARMED' in p and '%' in p for p in phases)
    print('PASS TEST -> simulated right, release, done -> menu -> Q, no ROS')

def check_gate():
    from one_move import OneMove, ZERO
    gate=OneMove()
    pos=(0.,0.,174.)
    def tick(sign,t,pose=pos):
        return gate.tick(sign,t,pose,t-.17)
    for i in range(4):
        assert tick('none',i*.17)==ZERO
    for i in range(6):
        assert tick('start',1+i*.17)==ZERO
    assert gate.phase=='ARMED'
    for i in range(5):
        assert tick('left',2+i*.17)==ZERO
    assert tick(None,2.82)==ZERO
    for i in range(5):
        assert tick('right',3+i*.17)==ZERO
    assert tick('right',3.85)[1]<0 and gate.action=='right'
    assert tick('none',4.,(0.,0.,-179.))[1]<0
    assert tick('left',4.2,(0.,0.,-160.))[1]<0
    assert tick(None,4.4,(0.,0.,-156.))==ZERO and gate.reason=='DONE'
    for i in range(50):
        assert tick('right',5.+i*.17)==ZERO
    for sign in ('stop','cancel','multi'):
        gate.phase,gate.action,gate.origin,gate.began='MOVE','right',pos,10.
        assert tick(sign,10.05)==ZERO and gate.reason=='STOPPED'
    for action in ('forward','left','right'):
        gate.phase,gate.action,gate.origin,gate.began='MOVE',action,pos,10.
        p=(0.,-.03,174.) if action=='forward' else (0.,0.,174.+(5 if action=='right' else -5))
        assert tick(None,15.1,p)==ZERO and gate.reason=='LIMIT'
    print('PASS distinct votes, wraparound, single shot, priority stop, hard limits')

def check_recordings():
    from one_move import OneMove,ZERO
    pos=(0.,0.,0.)
    for direct in (False,True):
        gate=OneMove(direct=direct)
        def read(sign,t):
            return gate.tick(sign,t+.17,pos,t)
        for i in range(4):
            assert read('none',i*.17)==ZERO
        if not direct:
            # 18:33:56 clip. FIST around 13 s used to lock out THUMB UP at 14-16 s.
            for i in range(5):
                assert read('cancel',.7+.17*i)==ZERO and gate.phase=='WAIT'
            for i in range(10):
                assert read('start',1.6+.17*i)==ZERO
            assert gate.phase=='ARMED'
            for i in range(5):
                assert read('cancel',3.3+.17*i)==ZERO and gate.phase=='ARMED'
            for i in range(5):
                assert read('forward',4.2+.17*i)==ZERO
            assert read('forward',5.05)[0]>0
            assert read('cancel',5.22)==ZERO and gate.reason=='STOPPED'
            continue
        # 18:36:43 clip. FIST at 2.10, INDEX LEFT at 2.24, brief unknown, then left.
        assert read('cancel',2.10)==ZERO
        assert read('left',2.24)==ZERO and gate.display(pos)=='POINT LEFT 2.0s 0%'
        assert read('unknown',2.38)==ZERO and read('unknown',2.53)==ZERO
        for i in range(12):
            assert read('left',2.67+.166*i)==ZERO
        assert read('left',4.69)[1]>0 and gate.action=='left'
        assert read('stop',4.86)==ZERO and gate.reason=='STOPPED'
        for i in range(20):
            assert read('left',5.+i*.17)==ZERO
    for interrupt in ('none','cancel','stop','right','multi'):
        gate=OneMove(direct=True)
        for i in range(4):
            assert read('none',i*.17)==ZERO
        for i in range(12):
            assert read('left',1.+i*.17)==ZERO
        assert read(interrupt,3.)==ZERO
        for i in range(12):
            assert read('left',3.2+i*.17)==ZERO
        assert not gate.action
    print('PASS recorded sign sequences, direct countdown, pre-confirmation abort and post-confirmation stop')

def simulate(walk,case,direct=False):
    c=M(t=50.,heading=0.,y=0.,start=None,closed=False)
    stuck=case.startswith('stuck_')
    pair=case=='pair'
    ns=lambda:round(c.t*1e9)
    sent=[]
    callbacks={}
    signals={}
    def subscribe(cls,topic,cb,qos):
        assert topic=='/leg_odom'
        callbacks[topic]=cb
    def publish(cls,topic,qos):
        assert topic=='/cmd_vel' and cls is Twist
        sent.append(None)
        return M(get_subscription_count=lambda:1,publish=lambda msg:sent.append((msg.linear.x,msg.angular.z)))
    def spin(node,timeout_sec):
        dt=min(.02,max(.004,timeout_sec))
        c.t+=dt
        assert c.t<(72. if pair else 68.)
        if sent and sent[-1] and not stuck:
            v,w=sent[-1]
            c.y+=v*dt
            c.heading+=math.degrees(w*dt)
        if not (case=='odomloss' and c.y>.04):
            h=math.radians(c.heading)/2
            q=M(w=math.cos(h),x=0.,y=0.,z=math.sin(h))
            s,n=divmod(ns(),10**9)
            callbacks['/leg_odom'](M(header=M(frame_id='odom',stamp=M(sec=s,nanosec=n)),
                pose=M(pose=M(position=M(x=c.y,y=0.),orientation=q))))
        if c.start and c.t-c.start>(17. if pair else 10.):
            signals[signal.SIGINT](signal.SIGINT,None)
    def endpoint(name,kind):
        return [M(node_name=name,node_namespace='/',topic_type='geometry_msgs/msg/'+kind,endpoint_gid=[1])]
    node=M(get_clock=lambda:M(now=lambda:M(nanoseconds=ns())),create_subscription=subscribe,create_publisher=publish,
           count_publishers=lambda name:int(name=='/cmd_vel' and bool(sent)),
           get_publishers_info_by_topic=lambda name:endpoint('motion_receiver','PoseWithCovarianceStamped'),
           get_subscriptions_info_by_topic=lambda name:endpoint('motion_sender','Twist'),destroy_node=lambda:None)
    ros=M(create_node=lambda name:node,ok=lambda:not c.closed,spin_once=spin,init=lambda args:None,shutdown=lambda:setattr(c,'closed',True))
    from color_only import CameraFeed
    phases=[]
    class Feed(CameraFeed):
        def __init__(self):
            super().__init__(None,None)
            self.reader=self.worker=M(is_alive=lambda:True)
            self.gap=None
            self.index=0
        def status(self,phase):
            phases.append(phase.split()[0])
        def fresh(self):
            c.start=self.done=c.t
            self.t=c.t-.18
            self.capture=c.t-.012
            self.next=c.t+.17
        def drain(self):
            # The video shows 5.7-6.1 fps with a hand and 155-197 ms inference.
            # The camera still produces at 30 Hz while the model works.
            if case!='freeze' or c.y<=.04:
                self.latest=math.floor(c.t*30)/30,None
            if c.y>.04:
                if case=='loss':
                    self.failure='rgb loss'
                if case=='gap' and self.gap is None:
                    self.gap=c.t
                    self.capture=c.t+.30
                    self.next=c.t+.47
            if c.t>=self.next and not (case=='freeze' and c.y>.04):
                t=self.capture-c.start
                sign='none' if t<1.2 else ('cancel' if direct else 'start') if t<2.5 else (
                      case if case in ('left','right') else 'forward')
                if case=='unarmed' and sign=='start':
                    sign='right'
                if case=='brief' and t>2.9:
                    sign='none'
                if case=='flicker' and (1.55<=t<1.73 or 2.86<=t<3.04):
                    sign='unknown'
                if c.y>.04 and case in ('none','stop','cancel','unknown','multi','replace'):
                    sign='left' if case=='replace' else case
                if abs(c.heading)>3:
                    sign='none'
                if stuck and t>=2.5:
                    sign=case.split('_')[1]
                if pair and t>=2.5:
                    sign='left' if t<5.4 else 'none' if t<9.6 else 'right'
                self.out.append((self.capture,sign,self.next))
                self.index+=1
                self.capture=self.next-.014
                self.next+= (.160,.174,.155,.197,.169,.165,.172)[self.index%7]
            return super().drain()
    modules={'rclpy':ros,'rclpy.qos':M(qos_profile_sensor_data=1,QoSProfile=M),
             'geometry_msgs.msg':M(Twist=Twist,PoseWithCovarianceStamped=object)}
    console=io.StringIO()
    with patch.dict(sys.modules,modules),patch.dict(walk.__globals__,MotionTime=lambda clk:M(convert=lambda name,t:t)),\
            patch('os.set_blocking'),patch('os.get_blocking',return_value=True),patch('time.monotonic',side_effect=lambda:c.t),\
            patch('time.sleep'),patch.object(signal,'SIGHUP',1,create=True),\
            patch('signal.signal',side_effect=lambda s,h:signals.setdefault(s,h)),redirect_stdout(console):
        try:
            if stuck:
                feed=Feed()
                feed.picture=True
                view=M(heartbeat=M(value=1))
                with patch.dict(walk.__globals__,select=M(select=lambda *a:([1],[],[]))),\
                        patch('sys.stdin',io.StringIO(('POINT' if direct else 'GO')+'\nQ\n')):
                    walk.__globals__['session'](feed,view)
                assert c.closed and phases[-1]=='CHECK' and 'DONE' not in phases
                log=console.getvalue()
                count=sum(bool(v or w) for v,w in sent[1:])
                assert 14<=count<=18 and ('发出 %d 次'%count) in log and '不会自动重试' in log
                assert log.count('选择并确认 >')==2
            else:
                walk(Feed(),direct=direct)
        except RuntimeError as exc:
            assert case in ('loss','odomloss'),(case,exc)
    assert len(sent)>11 and sent[-10:]==[(0.,0.)]*10
    assert all(0<=v<=.08 and abs(w)<=math.radians(10) for v,w in sent[1:])
    starts=sum(a==(0.,0.) and b!=(0.,0.) for a,b in zip(sent[1:],sent[2:]))
    assert starts==(2 if pair else int(case not in ('unarmed','brief'))),(case,starts,phases)
    assert ('HOLD' in phases)==(case in ('gap','freeze')),(case,phases)
    if stuck:
        assert c.y==c.heading==0.
    elif pair:
        assert c.y==0. and abs(c.heading)<1. and phases.count('POINT')>2
        assert any(w>0 for v,w in sent[1:]) and any(w<0 for v,w in sent[1:])
        assert console.getvalue().count('DONE 达到目标')==2
    elif case in ('forward','none','unknown','replace','flicker'):
        assert .20<=c.y<.21 and c.heading==0. and 'DONE' in phases
    elif case in ('left','right'):
        assert 30<=c.heading*(1 if case=='left' else -1)<31 and c.y==0 and 'DONE' in phases
    elif case in ('unarmed','brief'):
        assert c.y==c.heading==0.
    else:
        assert .038<c.y<.08 and 'DONE' not in phases
    if direct:
        assert 'POINT' in phases and 'ARMED' not in phases and 'WAIT' not in phases
    print('PASS','POINT' if direct else 'GO',case,round(c.y,3),round(c.heading,2))

def simulate_posture(posture,mode,sign):
    c=M(t=100.,start=None,closed=False,callback=None,active=False)
    ns=lambda:round(c.t*1e9)
    sent=[]
    def subscribe(cls,topic,cb,qos):
        assert topic=='/leg_odom2'
        c.callback=cb
        return topic
    def publish(cls,topic,qos):
        assert topic=='/simple_cmd'
        c.active=True
        return M(get_subscription_count=lambda:1,publish=lambda m:sent.append((m.cmd_code,m.size,m.type)))
    def spin(node,timeout_sec):
        c.t+=min(.015,timeout_sec)
        if c.callback:
            s,n=divmod(ns(),10**9)
            c.callback(M(header=M(stamp=M(sec=s,nanosec=n)),twist=M(twist=M(linear=M(x=0.,y=0.),angular=M(z=0.)))))
    def endpoint(name,kind):
        return [M(node_name=name,node_namespace='/',topic_type=kind,endpoint_gid=[1])]
    node=M(get_clock=lambda:M(now=lambda:M(nanoseconds=ns())),create_subscription=subscribe,create_publisher=publish,
           count_publishers=lambda name:int(name=='/simple_cmd' and c.active),
           get_publishers_info_by_topic=lambda name:endpoint('motion_receiver','nav_msgs/msg/Odometry'),
           get_subscriptions_info_by_topic=lambda name:endpoint('motion_sender','transfer_interfaces/msg/MotionSimpleCMD'),
           destroy_node=lambda:None)
    ros=M(create_node=lambda name:node,ok=lambda:not c.closed,spin_once=spin,init=lambda args:None,shutdown=lambda:setattr(c,'closed',True))
    class Feed:
        def fresh(self):
            c.start=self.t=c.t
        def drain(self):
            if c.t-self.t<.1:
                return False
            self.t=c.t
            self.sign='none' if self.t-c.start<2 else sign
            return True
    modules={'rclpy':ros,'rclpy.qos':M(qos_profile_sensor_data=1),'nav_msgs.msg':M(Odometry=object),
             'transfer_interfaces.msg':M(MotionSimpleCMD=M)}
    allowed=(mode,sign) in [('sit','down'),('stand','start')]
    with patch.dict(sys.modules,modules),patch.dict(posture.__globals__,MotionTime=lambda clk:M(convert=lambda name,t:t)),\
            patch('sys.stdin',M(isatty=lambda:True)),patch('time.monotonic',side_effect=lambda:c.t),patch('time.sleep'),\
            redirect_stdout(io.StringIO()):
        try:
            posture(mode,Feed(),confirmed=mode.upper())
        except RuntimeError:
            assert not allowed
    assert sent==([(0x21010202,0,0)] if allowed else []),sent
    print('PASS',mode,sign,len(sent))

if __name__=='__main__':
    txt=(Path(__file__).resolve().parents[2]/'纯彩色手势_窗口3粘贴.txt').read_text(encoding='utf8')
    ast.parse('\n'.join(txt.splitlines()[1:-1]),feature_version=(3,8))
    payload=base64.b64decode(txt.split("b'''")[1].split("'''")[0])
    assert hashlib.sha256(payload).hexdigest() in txt
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'test.pyz'
        path.write_bytes(payload)
        sys.path.insert(0,str(path))
        quick=runpy.run_path(str(path))
        import rgb_posture
        check_trial(quick)
        check_trial(quick,True)
        check_gate()
        check_recordings()
        for case in ('forward','left','right','stop','none','cancel','unknown','multi','loss','odomloss','gap',
                     'freeze','flicker','replace','unarmed','brief','stuck_left','stuck_right','stuck_forward'):
            simulate(quick['walk'],case)
            if case!='unarmed':
                simulate(quick['walk'],case,True)
        simulate(quick['walk'],'pair',True)
        for mode in ('sit','stand'):
            for sign in ('start','down','stop','cancel','multi','unknown'):
                simulate_posture(rgb_posture.posture,mode,sign)
