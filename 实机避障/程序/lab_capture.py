#!/usr/bin/env python3
"""Lite3 短时深度采集与回放。录制仅订阅，回放不加载 ROS。

python3 lab_capture.py record run01.l3cap --config lab_calibration.json --seconds 20
python lab_capture.py replay run01.l3cap --csv run01.csv

每帧保存精确配对的毫米深度与内参，以及录制时已收到的最近 IMU、里程计样本。
仅重算三维通道检测，不复现实时通信时序、控制动作或运动闭环。
"""
import argparse
from collections import Counter, deque
import csv
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import struct
import time
from types import SimpleNamespace as Msg
import zlib

import numpy as np

from corridor_geometry import Calibration, Intrinsics
from depth_filter_5m import SOURCE, read_depth_mm
from horizon_distance import CAMERA_INFO, describe, inspect_pair, stamp_ns


FORMAT = "lite3-depth-v1"
MIB = 1 << 20
MAX_PIXELS = 2 * MIB
HEADER_LIMIT = 16384
RESERVE = 256 * MIB
CONFIG = Path("lab_calibration.json")
COLOR_TOPIC = "/camera/color/image_raw"


def png_bytes(rgb):
    """Lossless RGB8 with PNG filter 0. No additional libraries on the robot."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data)))
    h, w = rgb.shape[:2]
    rows = np.empty((h, 1 + w * 3), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = rgb.reshape(h, 3 * w)
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows.tobytes(), 1)) + chunk(b"IEND", b""))


class ColorSamples:
    """Keep independent RGB snapshots beside the original depth recording."""
    def __init__(self, path):
        from gauge_reader import rgb_from_message
        self.decode = rgb_from_message
        self.folder = path.with_name(path.stem + "_color")
        self.folder.mkdir()
        self.last = None
        self.saved = 0
        self.size = 0
        self.limit = 96 * MIB
        self.stop = ""
        self.warned = False

    def receive(self, msg):
        stamp = stamp_ns(msg.header)
        if self.stop or (self.last is not None and stamp - self.last < 1_000_000_000):
            return
        try:
            if msg.width * msg.height > MAX_PIXELS or stamp <= 0:
                raise ValueError("彩色分辨率过大或时间戳无效")
            data = png_bytes(self.decode(msg))
        except (ValueError, BufferError, TypeError) as exc:
            if not self.warned:
                print("跳过无效彩色帧", exc, flush=True)
                self.warned = True
            return
        if self.size + len(data) > self.limit:
            self.stop = "已达彩色文件总量限制"
        elif shutil.disk_usage(self.folder).free < RESERVE + len(data):
            self.stop = "彩色采集可用空间不足"
        else:
            with (self.folder / f"rgb_{stamp}.png").open("xb") as out:
                out.write(data)
            self.saved += 1
            self.size += len(data)
            self.last = stamp

    def status(self):
        return f"彩色 {self.saved} 张，{self.size/MIB:.1f} MiB {self.stop}".rstrip()


def line(data):
    b = (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    if len(b) > HEADER_LIMIT:
        raise ValueError("录制帧头过长")
    return b


def vector(v):
    return [float(v.x), float(v.y), float(v.z)]


def sensor_row(topic, msg, now_ns):
    if topic == "cmd":
        # Twist is unstamped. Only the local receive time is available.
        return dict(arrival_ns=now_ns, linear=vector(msg.linear), angular=vector(msg.angular))
    row = dict(stamp_ns=stamp_ns(msg.header), frame_id=msg.header.frame_id)
    if topic == "imu":
        row.update(accel=vector(msg.linear_acceleration), gyro=vector(msg.angular_velocity))
        q = msg.orientation
    else:
        row.update(child_frame_id=msg.child_frame_id, position=vector(msg.pose.pose.position))
        q = msg.pose.pose.orientation
    row["xyzw"] = vector(q) + [float(q.w)]
    return row


def encode(image, info):
    if (not image.header.frame_id or image.header.frame_id != info.header.frame_id
            or stamp_ns(image.header) != stamp_ns(info.header)
            or (image.width, image.height) != (info.width, info.height)
            or image.width * image.height > MAX_PIXELS):
        raise ValueError("深度与内参的坐标系、时间戳或尺寸不匹配，或图像过大")
    Intrinsics.from_camera_info(info)  # Reject unsupported ROI, binning and projection.
    depth = np.ascontiguousarray(read_depth_mm(image), dtype="<u2")
    data = zlib.compress(depth.tobytes(), 1)
    meta = dict(stamp_ns=stamp_ns(image.header), frame_id=image.header.frame_id,
                width=image.width, height=image.height, size=len(data),
                k=list(map(float, info.k)), p=list(map(float, info.p)))
    return meta, data


class Recorder:
    """Each JSON frame header precedes one independent zlib payload, no trailing index."""
    def __init__(self, file, cal, fps, max_mib, odom_topic, bench_cmd=False, motion_time=None):
        self.file, self.limit = file, max_mib * MIB
        self.motion_time = motion_time
        self.interval_ns = int(1e9 / fps)
        self.last = 0
        self.stop = ""
        self.count = Counter()
        self.buffers = {"depth": {}, "info": {}}
        self.samples = {topic: deque(maxlen=64) for topic in ("imu", "odom", "cmd")}
        topics = dict(depth=SOURCE, info=CAMERA_INFO, imu="/imu/data", odom=odom_topic)
        if bench_cmd:
            topics["cmd"] = "/cmd_vel"
        self.file.write(line(dict(format=FORMAT, calibration=asdict(cal) if cal else None,
                                  topics=topics, fps=fps)))

    def receive(self, topic, msg, now_ns):
        self.count[topic] += 1
        if topic in self.samples:
            row = sensor_row(topic, msg, now_ns)
            if self.motion_time is not None and topic in ("imu","odom"):
                row["source_stamp_ns"] = row["stamp_ns"]
                try:
                    row["stamp_ns"] = self.motion_time.convert(topic, row["source_stamp_ns"])
                except ValueError as exc:
                    self.samples[topic].clear()
                    if not self.count["bad_stamp_"+topic]:
                        print("跳过运动数据", exc, flush=True)
                    self.count["bad_stamp_"+topic] += 1
                    return
            try:
                line(row)  # Reject NaNs without throwing away the corresponding depth frame.
            except ValueError:
                self.count["invalid_" + topic] += 1
                return
            self.samples[topic].append(row)
            return
        stamp = stamp_ns(msg.header)
        if stamp <= self.last:
            return
        buf = self.buffers[topic]
        buf[stamp] = msg
        if len(buf) > 8:
            del buf[min(buf)]
        images, infos = self.buffers["depth"], self.buffers["info"]
        if stamp not in images or stamp not in infos:
            return
        image, info = images.pop(stamp), infos.pop(stamp)
        self.count["pairs"] += 1
        if self.last and stamp - self.last < self.interval_ns:
            return
        try:
            meta, data = encode(image, info)
        except (ValueError, BufferError, TypeError) as exc:
            if not self.count["rejected"]:
                print("跳过无效深度帧", exc, flush=True)
            self.count["rejected"] += 1
            return
        meta["arrival_ns"] = now_ns
        for topic, history in self.samples.items():
            key = "arrival_ns" if topic == "cmd" else "stamp_ns"
            base = now_ns if topic == "cmd" else stamp
            sample = min(history, key=lambda s: abs(s[key] - base), default=None)
            if sample and sample[key] > 0 and abs(sample[key] - base) <= 150_000_000:
                meta[topic] = sample
        head = line(meta)
        if self.file.tell() + len(head) + len(data) > self.limit:
            self.stop = "达到文件大小限制"
        elif shutil.disk_usage(Path(self.file.name).parent).free < RESERVE + len(data) + len(head):
            self.stop = "可用磁盘空间不足"
        else:
            self.file.write(head)
            self.file.write(data)
            self.file.flush()
            self.last = stamp
            self.count["saved"] += 1
            for key in self.samples:
                self.count["paired_" + key] += int(key in meta)

    def status(self):
        c = self.count
        return ("深度 {depth} / 内参 {info} / 同步对 {pairs} / 无效 {rejected} / "
                "写入 {saved} 帧，其中匹配 IMU {paired_imu}、里程计 {paired_odom}，"
                "{size:.1f} MiB").format_map(Counter(c, size=self.file.tell()/MIB))


def record(args):
    cal = None
    if args.config:
        cal = Calibration.from_json(args.config)
    elif CONFIG.is_file():
        try:
            cal = Calibration.from_json(CONFIG)
        except (ValueError, TypeError) as exc:
            print("忽略未完成的标定", exc)
    if not cal:
        print("仅录原始数据，回放时请用 --config 指定现场实测标定。")
    import rclpy
    from motion_time import MotionTime
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, Imu

    if shutil.disk_usage(args.file.parent).free < RESERVE + MIB:
        raise ValueError("磁盘空间不足，至少保留 256 MiB")
    rclpy.init(args=[])
    node = rclpy.create_node("lite3_lab_capture")
    try:
        with args.file.open("xb") as out:
            rec = Recorder(out, cal, args.fps, args.max_mib, args.odom_topic, args.bench_cmd,
                           MotionTime(node.get_clock()))

            def listen(cls, name, topic):
                def callback(msg):
                    rec.receive(topic, msg, node.get_clock().now().nanoseconds)
                node.create_subscription(cls, name, callback, qos_profile_sensor_data)

            listen(Image, SOURCE, "depth")
            listen(CameraInfo, CAMERA_INFO, "info")
            listen(Imu, "/imu/data", "imu")
            listen(Odometry, args.odom_topic, "odom")
            color = ColorSamples(args.file) if args.color else None
            if color:
                node.create_subscription(Image, COLOR_TOPIC, color.receive, qos_profile_sensor_data)
                print("彩色照片另存于", color.folder, "每秒最多一张，未与深度配准。", flush=True)
            def status():
                return rec.status() + (" / " + color.status() if color else "")
            if args.bench_cmd:
                print("仅限底盘禁动台架。此订阅会影响 /cmd_vel 接收者计数。")
                listen(Twist, "/cmd_vel", "cmd")
            print("只读采集", args.file, "按 Ctrl+C 提前结束", flush=True)
            start = time.monotonic()
            report = start + 2
            try:
                while rclpy.ok() and not rec.stop and time.monotonic() - start < args.seconds:
                    rclpy.spin_once(node, timeout_sec=.05)
                    if time.monotonic() >= report:
                        print(status(), flush=True)
                        report += 2
            except KeyboardInterrupt:
                pass
            print(rec.stop or "结束", status())
            print("运动时钟",rec.motion_time.domain,"拒绝时间戳 IMU",rec.count["bad_stamp_imu"],
                  "里程计",rec.count["bad_stamp_odom"])
            if not rec.count["saved"]:
                raise ValueError("未录到有效深度帧，请检查深度和 CameraInfo 是否发布且时间戳相同。")
            if color and not color.saved:
                raise ValueError("深度已保存，未录到彩色照片，请检查 " + COLOR_TOPIC)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def read_meta(file):
    raw = file.readline(HEADER_LIMIT + 1)
    if not raw:
        return None
    if not raw.endswith(b"\n") or len(raw) > HEADER_LIMIT:
        raise ValueError("文件尾截断或帧头过长")
    msg = json.loads(raw)
    if not isinstance(msg, dict):
        raise ValueError("帧头格式错误")
    return msg


def frames(file):
    """Read after the recording header. Decode one frame at a time without ROS."""
    while True:
        meta = read_meta(file)
        if meta is None:
            return
        w, h, size = meta["width"], meta["height"], meta["size"]
        if min(w, h) < 2 or w*h > MAX_PIXELS or not 0 < size <= 2*w*h + 65536:
            raise ValueError("帧尺寸异常")
        decoder = zlib.decompressobj()
        depth = decoder.decompress(file.read(size), 2*w*h+1)
        if not decoder.eof or decoder.unused_data or len(depth) != 2*w*h:
            raise ValueError("深度帧损坏或文件尾截断")
        sec, nanosec = divmod(meta["stamp_ns"], 10**9)
        header = Msg(frame_id=meta["frame_id"], stamp=Msg(sec=sec, nanosec=nanosec))
        image = Msg(header=header, width=w, height=h, encoding="16UC1", step=w*2,
                    is_bigendian=False, data=depth)
        info = Msg(header=header, width=w, height=h, k=meta["k"], p=meta["p"])
        yield meta, image, info


def replay(args):
    counts = Counter()
    last_state = None
    with args.file.open("rb") as file:
        header = read_meta(file)
        if not header or header.get("format") != FORMAT:
            raise ValueError("不是 Lite3 深度录制文件")
        if args.config:
            cal = Calibration.from_json(args.config)
        elif header.get("calibration"):
            cal = Calibration(**header["calibration"])
        else:
            raise ValueError("未内嵌标定，请加 --config lab_calibration.json")
        print("回放检测，标定来源", args.config or "录制文件")
        out = args.csv.open("x", encoding="utf-8-sig", newline="") if args.csv else None
        try:
            if out:
                writer = csv.writer(out)
                writer.writerow(("stamp_ns", "state", "reason", "forward_m", "right_m", "height_m",
                                 "coverage_problem", "imu_stamp_ns", "odom_stamp_ns", "odom_x_m",
                                 "odom_y_m", "cmd_vx_mps", "cmd_wz_radps"))
            for meta, image, info in frames(file):
                _, _, result = inspect_pair(image, info, cal)
                counts[result.state] += 1
                counts["imu"] += int("imu" in meta)
                counts["odom"] += int("odom" in meta)
                if result.state != last_state:
                    print(meta["stamp_ns"], result.state, describe(result))
                    last_state = result.state
                if out:
                    odom, cmd = meta.get("odom", {}), meta.get("cmd")
                    writer.writerow((meta["stamp_ns"], result.state, result.reason, result.forward_m,
                                     result.right_m, result.height_m, result.coverage_problem,
                                     meta.get("imu", {}).get("stamp_ns"), odom.get("stamp_ns"),
                                     *odom.get("position", [None, None])[:2],
                                     cmd["linear"][0] if cmd else None, cmd["angular"][2] if cmd else None))
        finally:
            if out:
                out.close()
            print("已处理 CLEAR {CLEAR}，DANGER {DANGER}，UNKNOWN {UNKNOWN}，有匹配 IMU {imu}、"
                  "里程计 {odom} 帧".format_map(counts))
        if not counts:
            raise ValueError("文件无可回放帧")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    rec = sub.add_parser("record", help="ROS 2 只读录制")
    play = sub.add_parser("replay", help="离线重新检测")
    for cmd in (rec, play):
        cmd.add_argument("file", type=Path)
        cmd.add_argument("--config", type=Path, help="实测安装参数 JSON，录制默认查找 lab_calibration.json")
    rec.add_argument("--seconds", type=float, default=20, help="时长 1–120 秒，默认 20")
    rec.add_argument("--fps", type=float, default=5, help="采样上限 1–15 Hz，默认 5")
    rec.add_argument("--max-mib", type=int, default=96, help="文件上限 1–512 MiB，默认 96")
    rec.add_argument("--color", action="store_true",
                     help="另存彩色 PNG，每秒最多 1 张，单次额外上限 96 MiB，不做像素配准")
    rec.add_argument("--odom-topic", default="/leg_odom2")
    rec.add_argument("--bench-cmd", action="store_true",
                     help="仅限底盘禁动台架。订阅 /cmd_vel 会改变接收者计数，行走时禁用")
    play.add_argument("--csv", type=Path, help="逐帧写入新的 CSV")
    args = parser.parse_args()
    try:
        if args.action == "record":
            if not (1 <= args.seconds <= 120 and 1 <= args.fps <= 15 and 1 <= args.max_mib <= 512):
                parser.error("请检查 --seconds、--fps 和 --max-mib 取值范围")
            record(args)
        else:
            replay(args)
    except (ImportError, OSError, ValueError, KeyError, TypeError, zlib.error, RuntimeError) as exc:
        parser.exit(1, "采集或回放未完成，{}\n".format(exc))


if __name__ == "__main__":
    main()
