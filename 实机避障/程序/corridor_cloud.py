"""Colored XYZ samples for RViz; the controller always uses full-resolution depth."""
import numpy as np


CLOUD_TOPIC = "/lite3/corridor/points"
POINT_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])


def cloud_records(depth_mm, intrinsics, result):
    # Keep every fourth row/column for display, plus the exact trigger pixel.
    sample = depth_mm[::4, ::4]
    rows, cols = np.nonzero((sample > 0) & (sample < 65535))
    rows, cols = rows * 4, cols * 4
    if result.pixel is not None:
        col, row = result.pixel
        if row % 4 or col % 4:
            rows, cols = np.append(rows, row), np.append(cols, col)
    z = depth_mm[rows, cols].astype(np.float32) * 0.001
    points = np.empty(z.size, dtype=POINT_DTYPE)
    points["x"] = (cols - intrinsics.cx) * z / intrinsics.fx
    points["y"] = (rows - intrinsics.cy) * z / intrinsics.fy
    points["z"] = z
    points["rgb"] = 0xA1AAB2
    points["rgb"][result.corridor_mask[rows, cols]] = 0x37C5A9
    points["rgb"][result.obstacle_mask[rows, cols]] = 0xFF4454
    return points


def make_cloud(msg_header, depth_mm, intrinsics, result):
    from array import array
    from sensor_msgs.msg import PointCloud2, PointField
    points = cloud_records(depth_mm, intrinsics, result)
    cloud = PointCloud2()
    cloud.header = msg_header
    cloud.height, cloud.width = 1, points.size
    # PCL and RViz interpret 'rgb' as a packed 0x00RRGGBB float32 bit pattern.
    cloud.fields = [PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                    for i, name in enumerate(("x", "y", "z", "rgb"))]
    cloud.is_bigendian = False
    cloud.point_step = POINT_DTYPE.itemsize
    cloud.row_step = cloud.point_step * cloud.width
    cloud.is_dense = True
    cloud.data = array("B", points.tobytes())
    return cloud
