#!/usr/bin/env python3
"""armctl - 机械臂简单控制（每次发送全部 5 个关节，避免未指定关节被复位）"""
import json, math, os, sys, time
import serial

PORT = "/dev/ttyUSB0"
BAUD = 115200
SPEED = 5.0
ACCEL = 10.0
LIMITS = {"b": (-180.0, 180.0), "s": (-90.0, 90.0), "e": (-90.0, 90.0),
          "w": (-90.0, 90.0), "h": (-45.0, 45.0)}
H_FILE = os.path.expanduser("~/.armctl_last_h")
USAGE = """用法:
  python3 armctl.py status
  python3 armctl.py move <b|s|e|w> <相对角度>
  python3 armctl.py goto b=0 s=0 e=0 w=0 h=0
  python3 armctl.py grip <open|close>
  python3 armctl.py h <角度>          # 仅重设/同步夹爪角度
说明: T=105 不回报 h，程序把上次发送的 h 记在 ~/.armctl_last_h。
"""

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

def check(j, v):
    lo, hi = LIMITS[j]
    if not lo <= v <= hi:
        raise SystemExit("拒绝: {}={:.1f} 超出限位 [{}, {}]".format(j, v, lo, hi))
    return v

def send(pose, wait):
    for j, v in pose.items():
        check(j, v)
    cmd = {"T": 122, "b": pose["b"], "s": pose["s"], "e": pose["e"],
           "w": pose["w"], "h": pose["h"], "spd": SPEED, "acc": ACCEL}
    s = open_port()
    try:
        s.write((json.dumps(cmd) + "\n").encode())
        s.flush()
    finally:
        s.close()
    save_h(pose["h"])
    print("发送:", json.dumps(cmd))
    time.sleep(wait)

def show(raw):
    d = pose_deg(raw)
    print("状态: b={:.2f} s={:.2f} e={:.2f} w={:.2f} 度 | XYZ=({:.1f}, {:.1f}, {:.1f})".format(
        d["b"], d["s"], d["e"], d["w"], float(raw["x"]), float(raw["y"]), float(raw["z"])))

def main():
    a = sys.argv[1:]
    if not a or a[0] == "status":
        show(read_raw()); return
    raw = read_raw()
    pose = pose_deg(raw)
    pose["h"] = load_h()
    if a[0] == "move" and len(a) == 3:
        j, delta = a[1], float(a[2])
        if j not in ("b", "s", "e", "w"):
            raise SystemExit("关节只能是 b/s/e/w；夹爪用 grip 或 h")
        pose[j] = check(j, pose[j] + delta)
        send(pose, max(1.5, abs(delta) / SPEED + 0.5))
    elif a[0] == "goto" and len(a) >= 2:
        old_h = load_h()
        for kv in a[1:]:
            j, v = kv.split("=")
            if j not in LIMITS:
                raise SystemExit("未知关节: " + j)
            pose[j] = check(j, float(v))
        maxd = max(abs(pose[k] - (old_h if k == "h" else pose_deg(raw)[k])) for k in LIMITS)
        send(pose, min(30.0, max(1.5, maxd / SPEED + 0.5)))
    elif a[0] == "grip" and len(a) == 2 and a[1] in ("open", "close"):
        pose["h"] = check("h", LIMITS["h"][0] if a[1] == "open" else LIMITS["h"][1])
        send(pose, 19.0)
    elif a[0] == "h" and len(a) == 2:
        pose["h"] = check("h", float(a[1]))
        send(pose, 2.0)
    else:
        print(USAGE); return
    show(read_raw())

if __name__ == "__main__":
    main()
