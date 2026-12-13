#!/usr/bin/env python3
"""arm_shutdown_pose - 将机械臂缓慢折叠到关机前姿态。"""
import argparse
import json
import math
import os
import time
import serial

PORT = "/dev/ttyUSB0"
BAUD = 115200
DEFAULT_SPEED = 5.0
ACCEL = 10.0
LIMITS = {
    "b": (-180.0, 180.0),
    "s": (-90.0, 90.0),
    "e": (-90.0, 90.0),
    "w": (-90.0, 90.0),
    "h": (-45.0, 45.0),
}
SHUTDOWN_POSE = {"b": 0.0, "s": -85.0, "e": 85.0, "w": 0.0, "h": 45.0}
H_FILE = os.path.expanduser("~/.armctl_last_h")


def load_h():
    try:
        return float(open(H_FILE).read().strip())
    except Exception:
        return 45.0


def save_h(h):
    with open(H_FILE, "w") as f:
        f.write(str(h))


def open_port():
    return serial.Serial(PORT, BAUD, timeout=1, write_timeout=1)


def read_raw():
    s = open_port()
    try:
        time.sleep(0.2)
        s.reset_input_buffer()
        s.write((json.dumps({"T": 105}) + "\n").encode())
        deadline = time.time() + 2.0
        while time.time() < deadline:
            line = s.readline().decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("T") == 1051:
                return d
    finally:
        s.close()
    raise SystemExit("错误: 2 秒内没有收到 T=1051 状态")


def pose_deg(raw):
    return {k: math.degrees(float(raw[k])) for k in ("b", "s", "e", "w")}


def show(prefix, raw):
    d = pose_deg(raw)
    print("{}: b={:.2f} s={:.2f} e={:.2f} w={:.2f} 度 | XYZ=({:.1f}, {:.1f}, {:.1f})".format(
        prefix, d["b"], d["s"], d["e"], d["w"],
        float(raw["x"]), float(raw["y"]), float(raw["z"])))


def validate_pose(pose):
    for j, v in pose.items():
        lo, hi = LIMITS[j]
        if not lo <= v <= hi:
            raise SystemExit("拒绝: {}={:.1f} 超出限位 [{}, {}]".format(j, v, lo, hi))


def send_json(cmd):
    s = open_port()
    try:
        s.write((json.dumps(cmd) + "\n").encode())
        s.flush()
    finally:
        s.close()


def main():
    parser = argparse.ArgumentParser(description="将机械臂缓慢折叠到关机前姿态")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                        help="运动速度（度/秒，默认 5.0，范围 1~30）")
    parser.add_argument("--torque-off", action="store_true",
                        help="到位后发送 T=210 cmd=0 释放扭矩锁")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅读取状态并打印指令，不实际下发")
    args = parser.parse_args()

    if not 1.0 <= args.speed <= 30.0:
        raise SystemExit("拒绝: --speed 必须在 [1, 30] 度/秒范围内")
    validate_pose(SHUTDOWN_POSE)

    raw_before = read_raw()
    show("折叠前", raw_before)
    before = pose_deg(raw_before)
    before["h"] = load_h()

    cmd = {
        "T": 122,
        "b": SHUTDOWN_POSE["b"],
        "s": SHUTDOWN_POSE["s"],
        "e": SHUTDOWN_POSE["e"],
        "w": SHUTDOWN_POSE["w"],
        "h": SHUTDOWN_POSE["h"],
        "spd": args.speed,
        "acc": ACCEL,
    }
    if args.dry_run:
        print("试运行(未发送):", json.dumps(cmd))
        return

    max_delta = max(abs(SHUTDOWN_POSE[k] - before[k]) for k in LIMITS)
    wait_sec = min(20.0, max(1.5, max_delta / args.speed + 0.5))

    send_json(cmd)
    save_h(SHUTDOWN_POSE["h"])
    print("发送:", json.dumps(cmd))
    time.sleep(wait_sec)

    raw_after = read_raw()
    show("折叠后", raw_after)

    if args.torque_off:
        off_cmd = {"T": 210, "cmd": 0}
        send_json(off_cmd)
        print("已发送释放扭矩指令:", json.dumps(off_cmd))


if __name__ == "__main__":
    main()
