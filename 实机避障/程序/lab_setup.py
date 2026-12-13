#!/usr/bin/env python3
"""Interactive Lite3 survey. Terminal lengths are in centimetres, JSON lengths in metres."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from corridor_geometry import Calibration


CAL_FILE = "lab_calibration.json"
BODY_FILE = "lab_body.json"
# Broad input checks for a forward-facing lab setup. They catch unit mix-ups,
# but neither specify the robot's dimensions nor replace an actual measurement.
FIELDS = (
    ("camera_height_m", "深度镜头光心距地高度", 10, 150),
    ("camera_forward_m", "光心相对机身最前缘，后方负、前方正", -150, 100),
    ("camera_right_m", "光心相对行走中线，右正、左负", -90, 90),
    ("pitch_down_deg", "镜头俯仰，向下正、向上负", -89.99, 89.99),
    ("yaw_right_deg", "镜头偏航，相对正前方右正、左负", -89.99, 89.99),
    ("roll_right_down_deg", "镜头横滚，从后向前看右侧低为正", -89.99, 89.99),
    ("swept_width_m", "行走时含脚的外廓总宽，取中线到最外侧的两倍", 10, 180),
    ("side_margin_m", "行走通道单侧额外余量", 0, 60),
    ("front_offset_m", "从里程计转心沿中线向前到机身最前缘的距离", 0, 150),
    ("turn_radius_m", "转身时转心到最远足端或机身的半径，含余量", 10, 200),
)
CAL_KEYS = tuple(key for key, *_ in FIELDS[:8])
BODY_KEYS = tuple(key for key, *_ in FIELDS[8:])


def _checked(values):
    for key, label, low, high in FIELDS:
        n = values[key]
        unit, factor = ("厘米", 100) if key.endswith("_m") else ("度", 1)
        if type(n) not in (float, int) or not low/factor <= n <= high/factor:
            raise ValueError(f"{label}应在 {low} 至 {high} {unit}内，请核对单位和方向")
    cal = Calibration(**{k: values[k] for k in CAL_KEYS})
    front, radius = (float(values[k]) for k in BODY_KEYS)
    if abs(cal.camera_right_m) > cal.swept_width_m/2:
        raise ValueError("镜头超出机身外廓，请核对横向偏移和总宽")
    camera_radius = math.hypot(front + cal.camera_forward_m, cal.camera_right_m)
    if radius + 1e-10 < max(front, cal.half_width_m, camera_radius):
        raise ValueError("转身半径需覆盖前缘、含余量的通道半宽和镜头位置，请重新测量")
    return cal, front, radius


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("JSON 中存在重复字段")
    return data


def load_settings(directory):
    """Return the validated calibration, front offset and turn radius, both in metres."""
    values = {}
    for name, keys in ((CAL_FILE, CAL_KEYS), (BODY_FILE, BODY_KEYS)):
        path = Path(directory) / name
        with path.open(encoding="utf-8-sig") as f:
            data = json.load(f, object_pairs_hook=_unique)
        if not isinstance(data, dict) or set(data) != set(keys):
            raise ValueError(f"{name} 应且仅应包含 {', '.join(keys)}")
        values.update(data)
    return _checked(values)


def _save(directory, values):
    # Stage both files before making changes. Keep the pair unreadable between
    # replacements rather than exposing a new camera survey with an old body.
    _checked(values)
    cal, body = directory / CAL_FILE, directory / BODY_FILE
    for path in (cal, body):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"配置目标必须是普通文件，请检查 {path}")
    with TemporaryDirectory(dir=str(directory)) as tmp:
        stage = Path(tmp)
        for name, keys in ((CAL_FILE, CAL_KEYS), (BODY_FILE, BODY_KEYS)):
            data = {k: values[k] for k in keys}
            (stage / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
        load_settings(stage)
        previous_cal, previous_body = stage / "previous_cal", stage / "previous_body"
        try:
            if cal.exists():
                cal.replace(previous_cal)
            if body.exists():
                body.replace(previous_body)
            (stage / CAL_FILE).replace(cal)
            (stage / BODY_FILE).replace(body)
        except BaseException:
            for target, previous in ((cal, previous_cal), (body, previous_body)):
                if previous.exists():
                    previous.replace(target)
                elif not (stage / target.name).exists():
                    target.replace(stage / target.name)
            raise


def _ask(field, previous):
    key, label, low, high = field
    unit, factor = ("厘米", 100) if key.endswith("_m") else ("度", 1)
    old = "" if previous is None else f" [回车沿用 {previous*factor:.10g}]"
    while True:
        text = input(f"{label}（{unit}）{old}  ").strip()
        if not text and previous is not None:
            return previous
        if re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", text):
            number = float(text)
            if low <= number <= high:
                return number/factor
        print(f"请输入 {low} 至 {high} 之间的数字，单位为{unit}，无需输入单位。")


def main():
    directory = Path.cwd()
    print(f"实机测量向导 · {directory}")
    print("本程序只保存尺寸，不连接底盘。请让机器狗在平地站稳、机械臂收拢，按实际测试姿态测量。")
    print("以机器狗自身朝向区分左右。长度输入厘米，角度输入度。Ctrl+C 取消。")
    values = {}
    if (directory / CAL_FILE).exists() or (directory / BODY_FILE).exists():
        try:
            cal, front, radius = load_settings(directory)
            values = dict(asdict(cal), front_offset_m=front, turn_radius_m=radius)
            print("已有有效配置。请逐项确认，安装或步态变化后应重新测量。")
        except (OSError, ValueError) as exc:
            print(f"原配置不完整或无效，需重新测量。{exc}")
    while True:
        for field in FIELDS:
            values[field[0]] = _ask(field, values.get(field[0]))
        try:
            cal, _, _ = _checked(values)
        except ValueError as exc:
            print(f"{exc}。请修改有误的值，其余可按回车沿用。")
            continue
        print("\n请核对以下实测值及正负号。文件中长度以米保存。")
        for key, label, *_ in FIELDS:
            n = values[key]
            display = f"{100*n:.10g} 厘米（{n:.10g} 米）" if key.endswith("_m") else f"{n:.10g} 度"
            print(f"  {display}  {label}")
        print(f"含两侧余量的判定通道总宽为 {200*cal.half_width_m:.10g} 厘米。")
        print(f"将写入或替换当前目录的 {CAL_FILE} 和 {BODY_FILE}。")
        choice = input("输入 SAVE 确认，输入 EDIT 修改，其余取消  ").strip()
        if choice == "EDIT":
            continue
        if choice != "SAVE":
            sys.exit("已取消，未写入配置。")
        _save(directory, values)
        print("保存完成。请先静止核对地面和障碍物检测结果。")
        return


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        sys.exit("\n已中断，请在下一次运行时核对配置。")
    except (ValueError, OSError) as exc:
        sys.exit(f"参数保存失败。{exc}")
