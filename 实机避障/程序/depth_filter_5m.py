#!/usr/bin/env python3
"""Filter Lite3 D435i depth at a fixed 5 m display range and preview it in rqt."""

from array import array
import time

import numpy as np


SOURCE = "/camera/depth/image_rect_raw"
FILTERED = "/camera/depth/filtered_5m"
PREVIEW = "/camera/depth/filter_preview"
DISPLAY_MAX_MM = 5000
LAST_REJECTED_GRAY = 10
FAR_START_MM = 3000
JUMP_MM = 150
AGREEMENT_MM = 60
MAX_FRAME_GAP_S = 0.25


def read_depth_mm(msg):
    """View the ROS image without assuming native byte order or packed rows."""
    if msg.encoding != "16UC1":
        raise ValueError("Expected 16UC1 depth in mm, received " + msg.encoding)
    if min(msg.width, msg.height) < 1 or msg.step < msg.width * 2:
        raise ValueError("Invalid depth image dimensions or row stride")
    if len(msg.data) < msg.height * msg.step:
        raise ValueError("Incomplete depth image")
    return np.ndarray(
        (msg.height, msg.width),
        dtype=">u2" if msg.is_bigendian else "<u2",
        buffer=msg.data,
        strides=(msg.step, 2),
    )


def display_gray(depth_mm):
    scaled = np.where(depth_mm == 65535, 0, np.minimum(depth_mm, DISPLAY_MAX_MM)).astype(np.float32)
    return np.rint(scaled * (255.0 / DISPLAY_MAX_MM)).astype(np.uint8)


class DepthFilter:
    def __init__(self):
        self.previous = None
        self.older = None
        self.last_stamp = None
        self.frame_id = None

    def apply(self, depth_mm, stamp, frame_id):
        # Signed arithmetic prevents wraparound when a pixel jumps closer.
        raw = depth_mm.astype(np.int32)
        raw[raw == 65535] = 0
        gray = display_gray(raw)
        valid = gray > LAST_REJECTED_GRAY
        filtered = np.where(valid, raw, 0)
        continuous = (
            self.previous is not None and self.previous.shape == raw.shape
            and self.frame_id == frame_id and 0 < stamp - self.last_stamp <= MAX_FRAME_GAP_S
        )
        if not continuous:
            self.previous = self.older = None

        # Four agreeing neighbours identify isolated spikes on a far surface.
        # The one-pixel border has no complete neighbourhood.
        left, right = raw[1:-1, :-2], raw[1:-1, 2:]
        up, down = raw[:-2, 1:-1], raw[2:, 1:-1]
        low = np.minimum(np.minimum(left, right), np.minimum(up, down))
        high = np.maximum(np.maximum(left, right), np.maximum(up, down))
        local = (left + right + up + down + 2) // 4
        center = raw[1:-1, 1:-1]
        isolated = (
            (low >= FAR_START_MM) & (high - low <= AGREEMENT_MM)
            & (center >= FAR_START_MM) & (np.abs(center - local) >= JUMP_MM)
        )
        if self.previous is not None:
            # A repeated measurement can be a real thin object.
            isolated &= np.abs(center - self.previous[1:-1, 1:-1]) > AGREEMENT_MM
        np.copyto(filtered[1:-1, 1:-1], local, where=isolated)

        if self.older is not None:
            stable_far = (
                (self.previous >= FAR_START_MM) & (self.older >= FAR_START_MM)
                & (np.abs(self.previous - self.older) <= AGREEMENT_MM)
            )
            sudden = valid & stable_far & (np.abs(filtered - self.previous) >= JUMP_MM)
            np.copyto(filtered, self.previous, where=sudden)

        # Keep observations, not corrected output, so a real step is accepted
        # on the second consistent frame and a hole never becomes a fake return.
        self.older, self.previous = self.previous, raw
        self.last_stamp, self.frame_id = stamp, frame_id
        removed = ~valid & (raw != 0)
        corrected = valid & (raw != filtered)
        return gray, filtered.astype(np.uint16), removed, corrected


def comparison_image(gray, filtered_mm, removed, corrected):
    """Left: annotate raw gray. Right: actual filtered gray on the same scale."""
    height, width = gray.shape
    gap = 4
    preview = np.empty((height, 2 * width + gap, 3), dtype=np.uint8)
    before = preview[:, :width]
    after = preview[:, width + gap:]
    before[:] = gray[:, :, None]
    after[:] = display_gray(filtered_mm)[:, :, None]
    before[removed] = (255, 65, 154)
    before[corrected] = (0, 215, 205)
    preview[:, width:width + gap] = (85, 105, 120)
    return preview


def pack_image(image_type, header, pixels, encoding):
    msg = image_type()
    msg.header = header
    msg.height, msg.width = pixels.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = msg.width * (2 if encoding == "16UC1" else 3)
    msg.data = array("B", pixels.tobytes())
    return msg


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile
    from sensor_msgs.msg import Image

    rclpy.init()
    node = Node("lite3_depth_gray_filter")
    # Reliable output works with either reliable or best-effort image viewers.
    output_qos = QoSProfile(depth=1)
    depth_pub = node.create_publisher(Image, FILTERED, output_qos)
    view_pub = node.create_publisher(Image, PREVIEW, output_qos)
    depth_filter = DepthFilter()
    next_preview = 0.0
    next_depth = 0.0
    last_problem = None

    def on_image(msg):
        nonlocal next_preview, next_depth, last_problem
        try:
            depth_mm = read_depth_mm(msg)
        except ValueError as exc:
            if str(exc) != last_problem:
                node.get_logger().error(str(exc))
            last_problem = str(exc)
            return
        last_problem = None
        now = time.monotonic()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        gray, filtered_mm, removed, corrected = depth_filter.apply(
            depth_mm, stamp or now, msg.header.frame_id
        )
        if now >= next_depth:
            pixels = filtered_mm.astype("<u2", copy=False)
            depth_pub.publish(pack_image(Image, msg.header, pixels, "16UC1"))
            next_depth = now + 0.1
        if now >= next_preview:
            preview = comparison_image(gray[::2, ::2], filtered_mm[::2, ::2],
                                       removed[::2, ::2], corrected[::2, ::2])
            view_pub.publish(pack_image(Image, msg.header, preview, "rgb8"))
            next_preview = now + 0.125

    node.create_subscription(Image, SOURCE, on_image, QoSProfile(depth=1))
    node.get_logger().info("Open " + PREVIEW + " in Image View. Filtered depth (mm): " + FILTERED)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
