#!/usr/bin/env python3
"""显示 Lite3 直行通道、逐帧地面参考和达到 10 cm 的一米内障碍。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np

from corridor_geometry import Calibration, Intrinsics, assess_3d
from depth_filter_5m import SOURCE, display_gray, pack_image, read_depth_mm


CAMERA_INFO = "/camera/depth/camera_info"
PREVIEW_TOPIC = "/lite3/horizon/preview"
DEFAULT_CONFIG = Path(__file__).with_name("corridor_calibration.json")
MAX_DEPTH_AGE = 0.35
COLORS = {"DANGER": (245, 63, 70), "UNKNOWN": (255, 185, 42), "CLEAR": (27, 210, 125)}


def load_config(parser):
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="实测相机安装参数与通道宽度 JSON")
    parser.add_argument("--horizon", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.horizon is not None:
        parser.error("固定横带选项 --horizon 已被三维安装标定取代，请改用 --config。")
    try:
        cal = Calibration.from_json(args.config)
    except (OSError, ValueError, TypeError) as exc:
        parser.error("请先填写实测三维标定文件 {}。{}".format(args.config, exc))
    return args, cal


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def inspect_pair(image, info, cal, assess=assess_3d):
    if (not image.header.frame_id or info.header.frame_id != image.header.frame_id
            or (info.width, info.height) != (image.width, image.height)
            or stamp_ns(image.header) != stamp_ns(info.header)):
        raise ValueError("depth and CameraInfo frame, size or stamp mismatch")
    depth = read_depth_mm(image)
    camera = Intrinsics.from_camera_info(info)
    return depth, camera, assess(depth, camera, cal)


class CalibratedDepthStream:
    """Match RealSense depth/info by exposure stamp. Bound backlog to the latest pair.

    Geometry runs on a separate worker so control timeouts keep running even if
    plane fitting takes longer than one control period. Only spin/poll mutate state.
    """

    def __init__(self, node, cal, on_error, assess=assess_3d, diagnostic=None):
        from rclpy.qos import QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        self.node, self.cal, self.on_error = node, cal, on_error
        self.assess, self.diagnostic = assess, diagnostic
        self.received = self.matched = self.submitted = 0
        self.dropped_before_start = 0
        self.images, self.infos = {}, {}
        self.last_depth_stamp = self.last_pair_stamp = 0
        self.pending = self.future = None
        self.revision = 0
        self.worker = ThreadPoolExecutor(max_workers=1)
        depth_qos = QoSProfile(depth=1, reliability=qos_profile_sensor_data.reliability)
        node.create_subscription(Image, SOURCE, self.receive_depth, depth_qos)
        node.create_subscription(CameraInfo, CAMERA_INFO, self.receive_info, qos_profile_sensor_data)

    def invalidate(self, why):
        self.revision += 1
        self.pending = None
        self.images.clear()
        self.infos.clear()
        self.on_error(why)

    def receive_depth(self, image):
        self.received += 1
        stamp = stamp_ns(image.header)
        ros_age = (self.node.get_clock().now().nanoseconds - stamp) * 1e-9
        if stamp <= self.last_depth_stamp or not -0.05 <= ros_age < MAX_DEPTH_AGE:
            self.invalidate("invalid, repeated or stale depth timestamp")
            return
        self.last_depth_stamp = stamp
        arrival = time.monotonic()
        self.images[stamp] = (image, arrival + MAX_DEPTH_AGE - max(ros_age, 0.0), arrival, ros_age)
        self.match(stamp)

    def receive_info(self, info):
        stamp = stamp_ns(info.header)
        self.infos[stamp] = info
        self.match(stamp)

    def match(self, stamp):
        if stamp in self.infos and stamp in self.images:
            image, expiry, arrival, age = self.images.pop(stamp)
            info = self.infos.pop(stamp)
            if stamp > self.last_pair_stamp:
                self.last_pair_stamp = stamp
                self.matched += 1
                self.pending = (image, info, expiry, arrival, age)
        for cache in (self.images, self.infos):
            if len(cache) > 8:
                del cache[min(cache)]

    def process(self, image, info, arrival, age):
        start = time.monotonic()
        result = inspect_pair(image, info, self.cal, self.assess)
        finish = time.monotonic()
        return result, (age, start-arrival, finish-start, finish)

    def poll(self):
        result = None
        if self.future is not None and self.future.done():
            try:
                (depth, camera, assessed), timing = self.future.result()
                if self.job_revision == self.revision:
                    if self.diagnostic is not None:
                        self.diagnostic(depth, camera, assessed, timing)
                    if time.monotonic() >= self.job_expiry:
                        self.on_error("3D result expired")
                    else:
                        result = (self.job_header, self.job_expiry, depth, camera, assessed)
            except (ValueError, TypeError, BufferError, ArithmeticError, np.linalg.LinAlgError) as exc:
                self.invalidate(str(exc))
            finally:
                self.future = None
        if self.future is None and self.pending is not None:
            image, info, expiry, arrival, age = self.pending
            self.pending = None
            if time.monotonic() < expiry:
                self.job_revision, self.job_header, self.job_expiry = self.revision, image.header, expiry
                self.submitted += 1
                self.future = self.worker.submit(self.process, image, info, arrival, age)
            else:
                self.dropped_before_start += 1
        return result

    def close(self):
        self.worker.shutdown(wait=False)


def describe(result):
    if result.coverage_problem:
        return result.coverage_problem
    if result.state == "DANGER":
        return "F {:.3f}  R {:+.3f}  H {:.3f} m".format(
            result.forward_m, result.right_m, result.height_m)
    return result.reason


def make_preview(depth, result):
    """Grayscale context, teal corridor returns, red hazards and cyan nearest mark."""
    gray = display_gray(depth[::2, ::2])
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    inside = result.corridor_mask[::2, ::2]
    rgb[inside] = rgb[inside] // 2 + np.array([0, 80, 85], dtype=np.uint8)
    # Preserve thin objects and blind strips, even on odd rows/columns.
    for mask, color in ((result.obstacle_mask, COLORS["DANGER"]),
                        (result.review_mask, COLORS["UNKNOWN"])):
        if mask is None:
            continue
        for dy in (0, 1):
            for dx in (0, 1):
                sub = mask[dy::2, dx::2]
                rgb[:sub.shape[0], :sub.shape[1]][sub] = color
    if result.pixel is not None:
        x, y = (int(v)//2 for v in result.pixel)
        marker = COLORS["UNKNOWN"] if result.coverage_problem else (0, 220, 255)
        rgb[max(0, y-4):y+5, x] = marker
        rgb[y, max(0, x-4):x+5] = marker
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="三维模式使用 --config，代替旧的 --horizon。")
    _, cal = load_config(parser)
    import rclpy
    from corridor_cloud import make_cloud
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import Header
    try:
        import cv2
    except ImportError:
        cv2 = None

    rclpy.init(args=[])
    node = rclpy.create_node("lite3_corridor_detector")
    publisher = node.create_publisher(Image, PREVIEW_TOPIC, 1)
    cloud = node.create_publisher(PointCloud2, "/lite3/corridor/points", 1)
    latest = None
    error = "waiting for synchronized depth + CameraInfo"
    last_state = None
    last_log = next_show = next_cloud = 0.0

    def invalidate(reason):
        nonlocal latest, error
        latest, error = None, reason

    stream = CalibratedDepthStream(node, cal, invalidate)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            received = stream.poll()
            if received is not None:
                latest = received
                if time.monotonic() >= next_cloud and cloud.get_subscription_count():
                    header, _, depth, camera, result = latest
                    cloud.publish(make_cloud(header, depth, camera, result))
                    next_cloud = time.monotonic() + 1/3
            now = time.monotonic()
            if now < next_show:
                continue
            next_show = now + 0.15
            if latest is None or now >= latest[1]:
                state = "UNKNOWN"
                label = error if latest is None else "depth / CameraInfo pair stale"
                rgb = np.zeros((240, 424, 3), np.uint8)
                header = Header()
                header.stamp = node.get_clock().now().to_msg()
            else:
                header, _, depth, _, result = latest
                state, label = result.state, describe(result)
                rgb = make_preview(depth, result)
            text = state + "  " + label
            # Add a separate header, retaining the full camera field in the preview.
            strip = np.zeros((38, rgb.shape[1], 3), np.uint8)
            strip[:3] = COLORS[state]
            if cv2 is not None:
                cv2.putText(strip, text, (3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLORS[state], 1)
                cv2.putText(strip, "1m / 10cm | teal: path | red: hit | amber: check",
                            (3, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (210, 215, 218), 1)
            publisher.publish(pack_image(Image, header, np.vstack((strip, rgb)), "rgb8"))
            if state != last_state or now - last_log >= 1.0:
                node.get_logger().info(text)
                last_state, last_log = state, now
    except KeyboardInterrupt:
        pass
    finally:
        stream.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
