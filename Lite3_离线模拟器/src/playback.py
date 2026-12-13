"""Render between completed camera exposures without advancing the controller."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy

from sim_world import DT, REST, TURN_TO_FRONT, RobotPose, wrapped


def interpolate(start, end, fraction):
    a, gait_a = start
    b, gait_b = end
    if fraction >= 1:
        return end
    if fraction <= 0:
        return start
    t = fraction
    a,b = a.advance(-TURN_TO_FRONT),b.advance(-TURN_TO_FRONT)
    pose = RobotPose(a.right + (b.right-a.right)*t, a.forward + (b.forward-a.forward)*t,
                     wrapped(a.heading_deg + wrapped(b.heading_deg-a.heading_deg)*t)).advance(TURN_TO_FRONT)
    gait = tuple(x + (y-x)*t for x,y in zip(gait_a,gait_b))
    return pose, gait


def advance(frame, command):
    if command is None:
        frame.step()
    else:
        frame.drive(*command)
    return frame


class Playback:
    """One in-flight sensor update. Only the GUI thread commits finished frames."""
    def __init__(self, sim):
        self.sim = sim
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera")
        self.pending = None
        self.next_capture = 0.
        self.freeze()

    def freeze(self):
        self.source = self.target = (self.sim.robot_pose, (self.sim.motion[0], *REST[1:]))
        self.start = self.last_commit = 0.
        self.duration = DT
        self.next_capture = 0.
        self.base = None
        if self.pending is not None:
            self.pending.cancel()

    def submit(self, now, command):
        # The world editor can change a layout or move a light during exposure.
        # Isolate the arrays that are mutated by the detector and the controller.
        sim = self.sim
        frame = copy(sim)
        frame.scene = deepcopy(sim.scene)
        frame.filter = copy(sim.filter)
        frame.guard = deepcopy(sim.guard)
        frame.navigator = deepcopy(sim.navigator)
        frame.inspections = sim.inspections.copy()
        frame.records = []
        self.base = sim.records[-1]
        self.pending = self.worker.submit(advance, frame, command)
        self.next_capture = now + DT

    def commit(self, now):
        if self.pending is None or not self.pending.done():
            return False
        done, self.pending = self.pending, None
        sim = self.sim
        # Edits, resets and manual takeovers invalidate older exposures.
        if self.base is not sim.records[-1] or done.cancelled():
            return False
        frame = done.result()
        self.source = self.sample(now)
        self.target = (frame.robot_pose, frame.motion)
        self.duration = min(.25, max(DT, now-self.last_commit)) if self.last_commit else DT
        self.last_commit = self.start = now
        sim.records.extend(frame.records)
        frame.records = sim.records
        frame.scene = sim.scene
        sim.__dict__.update(vars(frame))
        return True

    def sample(self, now):
        return interpolate(self.source, self.target, (now-self.start)/self.duration)

    def sync_pose(self):
        if self.target[0] != self.sim.robot_pose:
            self.freeze()

    def animating(self, now, running):
        if now < self.start+self.duration:
            return True
        if not running and self.pending is None and self.target[1][1]:
            self.source = self.target
            self.target = (self.sim.robot_pose, (self.sim.motion[0], *REST[1:]))
            self.start, self.duration = now, .15
            return True
        return False

    def close(self):
        self.freeze()
        self.worker.shutdown(wait=False)
