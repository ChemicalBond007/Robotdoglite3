"""Local Lite3 motion bridge clock conversion. Never restamp a delayed packet as new."""
import time

NS = 1_000_000_000


class MotionTime:
    """Convert local Jetson2Motion RCL_STEADY_TIME into the camera's ROS epoch.

    On this Linux host rcl steady time and time.monotonic_ns share CLOCK_MONOTONIC.
    The offset is sampled from clocks, never estimated from network arrivals.
    Preserve ROS-epoch input on firmware that already uses the system clock.
    """
    def __init__(self, ros_clock):
        self.clock = ros_clock
        before, wall, after = min((self.sample() for _ in range(7)), key=lambda x:x[2]-x[0])
        self.offset = wall-(before+after)//2
        if after-before > 2_000_000 or abs(wall-time.time_ns()) > 50_000_000 or self.offset < 100*NS:
            raise ValueError("无法建立本机系统时间与单调时钟的对应关系")
        self.domain = None
        self.last = {}

    def sample(self):
        return time.monotonic_ns(), self.clock.now().nanoseconds, time.monotonic_ns()

    def convert(self, topic, raw):
        before, now, after = self.sample()
        if (after-before > 10_000_000 or abs(now-(before+after)//2-self.offset) > 20_000_000):
            raise ValueError("本机时钟偏移改变，停止并重新检查")
        if raw <= self.last.get(topic, 0):
            raise ValueError(topic+" 时间戳为零、重复或倒退")
        if self.domain is None:
            if abs(raw-now) < NS:
                self.domain = "ROS"
            elif abs(raw-after) < NS:
                self.domain = "STEADY"
            else:
                raise ValueError(topic+" 时间戳与本机两个时钟均不符")
        stamp = raw+self.offset if self.domain=="STEADY" else raw
        limit = 300_000_000 if topic=="imu" else 350_000_000
        if not -50_000_000 <= now-stamp < limit:
            raise ValueError("%s 时间基准不一致或已过期，帧龄 %.1f ms"%(topic,(now-stamp)/1e6))
        self.last[topic] = raw
        return stamp
