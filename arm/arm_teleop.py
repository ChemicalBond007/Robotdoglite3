#!/usr/bin/env python3
"""arm_teleop - 单键控制机械臂。

安全设计:
  - x / 空格: 立即停止（读取实际角度并作为目标下发）
  - q: 先停止，再退出
  - Ctrl+C: 先停止，再退出
  - 每次按键都从“实际角度”出发走一步，按住的连发不会把目标越堆越远
"""
import json, math, os, select, sys, termios, tty, time
import serial

PORT, BAUD = "/dev/ttyUSB0", 115200
LIMITS = {"b": (-180.0, 180.0), "s": (-90.0, 90.0), "e": (-90.0, 90.0),
          "w": (-90.0, 90.0), "h": (-45.0, 45.0)}
H_FILE = os.path.expanduser("~/.armctl_last_h")
JOINTS = ("b", "s", "e", "w")
STOP_SPEED = 30.0
# 复位目标：与厂商手册的默认姿态一致（各关节默认 0°）
HOME = {"b": 0.0, "s": 0.0, "e": 0.0, "w": 0.0, "h": 0.0}
HOME_SPEED = 10.0        # 复位速度固定 10°/s，不受 -/= 调节影响，避免误操作太快
HOME_CONFIRM_SEC = 3.0   # 按 0 之后按 y 确认的有效时间

def load_h():
    try:
        return float(open(H_FILE).read().strip())
    except Exception:
        return 45.0

def save_h(h):
    with open(H_FILE, "w") as f:
        f.write(str(h))

def open_port():
    return serial.Serial(PORT, BAUD, timeout=0.2, write_timeout=1)

def read_status(s):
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
            return {k: math.degrees(float(d[k])) for k in JOINTS}
    raise RuntimeError("no T=1051 reply")

def send(s, pose, speed, acc=10):
    cmd = {"T": 122, "b": pose["b"], "s": pose["s"], "e": pose["e"],
           "w": pose["w"], "h": pose["h"], "spd": speed, "acc": acc}
    s.write((json.dumps(cmd) + "\n").encode())
    s.flush()
    save_h(pose["h"])

def stop(s):
    """读取实际角度并把它作为目标下发 —— 让机械臂就地停住。"""
    actual = read_status(s)
    actual["h"] = load_h()
    send(s, actual, STOP_SPEED)
    return actual

def check_home():
    """防止 HOME 被改成超限值后下发危险指令。"""
    for j, v in HOME.items():
        lo, hi = LIMITS[j]
        if not lo <= v <= hi:
            raise SystemExit("HOME 配置超出限位: {}={} 不在 [{}, {}]".format(j, v, lo, hi))

def read_key(fd):
    """等一个按键。按键连发（按住不放）会一次收到多个字符，只当成一次动作；
    其中若有 q/x/空格 则优先返回它。"""
    select.select([fd], [], [])
    buf = os.read(fd, 64)
    end = time.time() + 0.03
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.005)
        if r:
            buf += os.read(fd, 64)
    text = buf.decode("utf-8", "ignore")
    for c in text:
        if c in ("q", "x", " "):
            return c
    return text[-1] if text else ""

def fmt(pose, step, speed, tag):
    return "{tag}: b={b:7.2f} s={s:7.2f} e={e:7.2f} w={w:7.2f} h={h:6.1f} | step={st:.0f} speed={sp:.0f}".format(
        tag=tag, b=pose["b"], s=pose["s"], e=pose["e"], w=pose["w"], h=pose["h"], st=step, sp=speed)

HELP = """
按键（不需要回车，用主键盘数字，不要用小键盘）:
  1 / 2   b 底盘  -/+
  3 / 4   s 肩    -/+
  5 / 6   e 肘    -/+  （e 负方向向上，负载大时可能走不动）
  7 / 8   w 腕    -/+
  o / c   夹爪 张开/闭合
  0       复位到 b=0 s=0 e=0 w=0 h=0（按 0 后再按 y 确认，3 秒内有效）
  x / 空格  立即停止（读实际角度并就地锁定）
  r       同步并显示实际状态
  [ / ]   步长 -/+（1~10度）
  - / =   速度 -/+（5~30度/秒）
  q       停止并退出
"""

def main():
    check_home()
    s = open_port()
    actual = read_status(s)
    cmd = dict(actual)
    cmd["h"] = load_h()
    actual["h"] = cmd["h"]
    if "--status" in sys.argv:
        print(fmt(actual, 2, 10, "actual"))
        s.close()
        return
    try:
        ans = input("夹爪现在是什么状态？[o=张开 / c=闭合 / 回车沿用上次 {:.0f}°]: ".format(cmd["h"])).strip().lower()
    except EOFError:
        ans = ""
    if ans == "o":
        cmd["h"] = LIMITS["h"][0]; save_h(cmd["h"])
    elif ans == "c":
        cmd["h"] = LIMITS["h"][1]; save_h(cmd["h"])
    elif ans:
        try:
            cmd["h"] = max(LIMITS["h"][0], min(LIMITS["h"][1], float(ans))); save_h(cmd["h"])
        except ValueError:
            print("未识别，沿用上次角度")
    step, speed = 5.0, 10.0
    home_pending = 0.0
    print(HELP)
    print(fmt(cmd, step, speed, "cmd"))
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            ch = read_key(fd)
            if ch == "":
                print("\n输入结束。")
                break
            if ch == "0":
                home_pending = time.time() + HOME_CONFIRM_SEC
                print("复位待确认：{:.0f} 秒内按 y 确认，机械臂将回到 b=0 s=0 e=0 w=0 h=0（按其它键取消）".format(
                    HOME_CONFIRM_SEC))
                continue
            if ch == "y" and time.time() <= home_pending:
                home_pending = 0.0
                try:
                    actual = read_status(s)          # 先读实际角度，顺便校验通信
                    dist = max([abs(HOME[k] - actual[k]) for k in JOINTS]
                               + [abs(HOME["h"] - load_h())])
                    cmd = dict(HOME)
                    print("复位中: b=0 s=0 e=0 w=0 h=0 | 速度 {:.0f}°/s | 约 {:.1f} 秒 | 按 x 可停止".format(
                        HOME_SPEED, dist / HOME_SPEED))
                    send(s, cmd, HOME_SPEED)
                    print(fmt(cmd, step, speed, "RESET "))
                except Exception as e:
                    print("复位失败: {}；机械臂没有收到复位指令。".format(e))
                continue
            home_pending = 0.0          # 任何其它按键都取消复位确认
            if ch == "q":
                try:
                    actual = stop(s)
                    print(fmt(actual, step, speed, "STOP  "))
                    print("已停止，退出。")
                except Exception as e:
                    print("停止命令发送失败: {}；请关闭 12V 电源急停。".format(e))
                break
            if ch in ("x", " "):
                try:
                    actual = stop(s)
                    print(fmt(actual, step, speed, "STOP  "))
                except Exception as e:
                    print("停止失败: {}；请关闭 12V 电源急停。".format(e))
                continue
            if ch == "r":
                actual = read_status(s)
                print(fmt(actual, step, speed, "actual"))
                continue
            if ch == "[":
                step = max(1.0, step - 1); print(fmt(cmd, step, speed, "cmd")); continue
            if ch == "]":
                step = min(10.0, step + 1); print(fmt(cmd, step, speed, "cmd")); continue
            if ch == "-":
                speed = max(5.0, speed - 5); print(fmt(cmd, step, speed, "cmd")); continue
            if ch == "=":
                speed = min(30.0, speed + 5); print(fmt(cmd, step, speed, "cmd")); continue
            mapping = {"1": ("b", -1), "2": ("b", 1), "3": ("s", -1), "4": ("s", 1),
                       "5": ("e", -1), "6": ("e", 1), "7": ("w", -1), "8": ("w", 1)}
            if ch in mapping:
                j, sign = mapping[ch]
                try:
                    actual = read_status(s)
                except Exception as e:
                    print("读取状态失败: {}；请检查串口/电源。".format(e))
                    continue
                cmd = dict(actual)
                cmd["h"] = load_h()
                target = cmd[j] + sign * step
                lo, hi = LIMITS[j]
                if not lo <= target <= hi:
                    print("拒绝: {}={:.1f} 超出 [{}, {}]".format(j, target, lo, hi))
                    continue
                cmd[j] = target
                move_speed = speed
            elif ch == "o":
                actual = read_status(s)
                cmd = dict(actual); cmd["h"] = LIMITS["h"][0]; move_speed = 30.0
            elif ch == "c":
                actual = read_status(s)
                cmd = dict(actual); cmd["h"] = LIMITS["h"][1]; move_speed = 30.0
            else:
                continue
            send(s, cmd, move_speed)
            print(fmt(cmd, step, speed, "cmd   "))
    except KeyboardInterrupt:
        print("\n中断，正在停止...")
        try:
            stop(s)
            print("已停止。")
        except Exception as e:
            print("停止命令发送失败: {}；请关闭 12V 电源急停。".format(e))
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        s.close()

if __name__ == "__main__":
    main()
