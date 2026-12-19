"""One confirmed direction -> one bounded odometry target, only for onboard RGB."""
import math
from hand_motion import GestureGate, DIRECTIONS, ZERO

CONFIRM=.80
DIRECT_CONFIRM=2.
SWITCH_FIST=1.2
LINEAR=.08
ANGULAR=10.
LABELS={'start':'THUMB','forward':'UP','left':'LEFT','right':'RIGHT'}

class OneMove(GestureGate):
    def __init__(self,direct=False):
        self.direct=direct
        self.duration=DIRECT_CONFIRM if direct else CONFIRM
        super().__init__()

    def reset(self,reason=''):
        super().reset()
        self.reason=reason
        self.missing=self.fist_since=None
        self.clear_vote()
        return ZERO

    def clear_vote(self):
        self.candidate=self.since=self.last_seen=None
        self.count=0
        self.missed_at=None
        self.progress=0.

    def confirm(self,sign,t):
        # One uncertain frame may pause a vote. An empty image or a change of
        # direction clears it. Never count a control poll as a camera frame.
        if sign=='unknown' and self.candidate and self.missed_at is None and t-self.last_seen<.30:
            self.missed_at=t
            return False
        allowed=('start',) if self.phase=='WAIT' else DIRECTIONS
        if sign not in allowed:
            self.clear_vote()
            return False
        if self.candidate!=sign or t-self.last_seen>.45:
            self.clear_vote()
            self.candidate,self.since=sign,t
        elif self.missed_at is not None:
            self.since+=self.missed_at-self.last_seen
            self.missed_at=None
        self.last_seen=t
        self.count+=1
        self.progress=min(1.,(t-self.since)/self.duration)
        return self.progress>=1. and self.count>=(8 if self.direct else 4)

    @property
    def remaining(self):
        return max(1,math.ceil((1.-self.progress)*self.duration*10-1e-7))/10.

    def tick(self,sign,now,pose,taken):
        # None is a control tick between results. 'none' is a fresh empty image.
        if self.action:
            # Any stop gesture takes priority on its first classified frame.
            if sign in ('stop','cancel','multi'):
                return self.reset('STOPPED')
            return self.advance(pose,now)
        if self.phase=='ARMED' and now-self.armed>=10.:
            return self.reset('EXPIRED')
        if sign is None:
            return ZERO
        if self.phase=='REST':
            if sign!='none':
                self.since=None
            elif self.since is None:
                self.since=taken
            elif taken-self.since>=.35:
                self.phase='POINT' if self.direct else 'WAIT'
                self.reason=''
                self.clear_vote()
            return ZERO
        if sign=='multi':
            return self.reset('STOPPED')
        if sign in ('stop','cancel'):
            # Even a single fist clears ALL accumulated direction time. With
            # no movement yet, a fist while switching thumb -> index must
            # not prevent the next fresh direction from starting a new vote.
            self.clear_vote()
            if self.phase=='ARMED':
                if sign=='stop':
                    return self.reset('STOPPED')
                if self.fist_since is None:
                    self.fist_since=taken
                if taken-self.fist_since>=SWITCH_FIST:
                    return self.reset('STOPPED')
            return ZERO
        self.fist_since=None
        if self.phase=='ARMED':
            if sign=='none':
                if self.missing is None:
                    self.missing=taken
                if taken-self.missing>=1.2:
                    return self.reset('EXPIRED')
            else:
                self.missing=None
        if self.confirm(sign,taken):
            self.clear_vote()
            if self.phase=='WAIT':
                self.phase,self.armed='ARMED',now
            else:
                self.phase,self.action,self.began,self.origin='MOVE',sign,now,pose
                return self.advance(pose,now)
        return ZERO

    def advance(self,pose,now):
        if pose is None:
            raise ValueError('里程计缺失')
        # Reuse the existing 20 cm / 30 degree goal, drift, direction and
        # no-progress guards. Only their zero / nonzero result is used.
        v,w=super().velocity(pose,now)
        if (v,w)==ZERO:
            return self.reset('DONE')
        if now-self.began >= (4. if v else 5.):
            return self.reset('LIMIT')
        distance,angle=self.measured(pose)
        if v:
            return (.05 if distance>=16. else LINEAR),0.
        return 0.,math.copysign(math.radians(6. if angle>=24. else ANGULAR),w)

    def measured(self,pose):
        x,y,h=self.origin
        a=math.radians(h)
        cm=100*((pose[0]-x)*math.sin(a)+(pose[1]-y)*math.cos(a))
        return cm,abs((pose[2]-h+180.)%360.-180.)

    def display(self,pose):
        if self.action:
            cm,angle=self.measured(pose)
            if self.action=='forward':
                return 'MOVE UP %d/20 cm'%max(0,cm)
            return 'MOVE %s %d/30 deg'%(self.action.upper(),angle)
        if self.candidate:
            return '%s %s %.1fs %d%%'%(self.phase,LABELS[self.candidate],
                                        self.remaining,min(99,int(self.progress*100)))
        return self.reason or self.phase
