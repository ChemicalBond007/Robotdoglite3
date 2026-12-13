"""Offline regression and example scenes. No ROS, network or motion output."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from corridor_cloud import cloud_records
from corridor_geometry import Calibration, Intrinsics, assess_3d, camera_rotation
from ground_reference import GroundPlane


def example_calibration():
    # Synthetic laboratory ONLY; never use this to configure the real robot.
    camera = Intrinsics(width=320, height=240, fx=200., fy=200., cx=159., cy=119.)
    mount = Calibration(camera_height_m=.40, camera_forward_m=-.10, camera_right_m=0.,
                        pitch_down_deg=0., yaw_right_deg=0., roll_right_down_deg=0.,
                        swept_width_m=.40, side_margin_m=.05)
    return camera, mount


def synthetic_scene(k, cal, boxes=(), wall=2.5):
    """Ray-cast a flat floor, a back wall at the given distance and rectangular objects."""
    v, u = np.indices((k.height, k.width))
    rays = ((u-k.cx)/k.fx, np.ones_like(u, dtype=float), -(v-k.cy)/k.fy)
    origin = (cal.camera_right_m, cal.camera_forward_m, cal.camera_height_m)
    z = np.full((k.height, k.width), wall-origin[1])
    down = rays[2] < 0
    z[down] = np.minimum(z[down], -origin[2]/rays[2][down])
    for lower, upper in boxes:
        entry, leave = np.full_like(z, -np.inf), np.full_like(z, np.inf)
        for start, direction, lo, hi in zip(origin, rays, lower, upper):
            moving = np.abs(direction) > 1e-12
            a = np.divide(lo-start, direction, where=moving, out=np.zeros_like(z))
            b = np.divide(hi-start, direction, where=moving, out=np.zeros_like(z))
            entry = np.maximum(entry, np.where(moving, np.minimum(a, b), -np.inf))
            leave = np.minimum(leave, np.where(moving, np.maximum(a, b),
                                              np.inf if lo <= start <= hi else -np.inf))
        hit = (entry > 0) & (entry <= leave)
        z[hit] = np.minimum(z[hit], entry[hit])
    return (z*1000).round().astype(np.uint16)


def run():
    k, cal = example_calibration()
    floor = synthetic_scene(k, cal)
    side = ((-.54, .70, .0), (-.38, .85, .35))
    low = ((-.06, .75, .0), (.06, .86, .08))
    leg = ((-.025, .85, .0), (.025, .91, .32))
    for boxes, expected in [((), "CLEAR"), ((side,), "CLEAR"), ((low,), "CLEAR"),
                            ((side, leg), "DANGER")]:
        depth = synthetic_scene(k, cal, boxes)
        result = assess_3d(depth, k, cal)
        assert result.state == expected, (boxes, expected, result.state, result.reason)
        if result.state == "DANGER":
            assert .84 <= result.forward_m <= .92 and result.height_m >= .10-1e-7
            records = cloud_records(depth, k, result)
            assert np.any(records["rgb"] == 0xFF4454)
    empty = np.zeros_like(floor)
    assert assess_3d(empty, k, cal).state == "UNKNOWN"
    assert assess_3d(np.full_like(floor, 2000), k, cal).state == "UNKNOWN"
    blocked_sensor = floor.copy()
    blocked_sensor[:, k.width//3:2*k.width//3] = 0
    assert assess_3d(blocked_sensor, k, cal).state == "UNKNOWN"

    # Isolate the exact inequalities from millimetre quantization in a floor fit.
    # At Z=1.10 m and an offset of -0.10 m, the obstacle is exactly 1 m ahead.
    row, col = int(k.cy)+60, int(k.cx)
    flat = GroundPlane(0., 0., 0.)
    with patch("corridor_geometry.fit_ground", return_value=flat):
        for height, z_mm, expected in [(.099,1100,"CLEAR"), (.100,1100,"DANGER"),
                                       (.101,1100,"DANGER"), (.101,1101,"CLEAR")]:
            mounted = replace(cal, camera_height_m=height + (row-k.cy)/k.fy*z_mm/1000.)
            data = synthetic_scene(k, mounted)
            data[row, col] = z_mm
            result = assess_3d(data, k, mounted)
            assert result.state == expected, (height, z_mm, expected, result.state, result.reason)

    # Verify the optical axis and rotation order for a pitched, off-axis camera.
    rot = camera_rotation(replace(cal, yaw_right_deg=30, pitch_down_deg=20, roll_right_down_deg=8))
    yaw, pitch = np.radians([30, 20])
    np.testing.assert_allclose(rot[:, 2], [np.sin(yaw)*np.cos(pitch), np.cos(yaw)*np.cos(pitch),
                                         -np.sin(pitch)], atol=1e-7)
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-7)
    info = SimpleNamespace(width=k.width, height=k.height, k=[k.fx,0,k.cx,0,k.fy,k.cy,0,0,1],
                           p=[k.fx,0,k.cx,0,0,k.fy,k.cy,0,0,0,1,0],
                           binning_x=0, binning_y=0,
                           roi=SimpleNamespace(x_offset=0,y_offset=0,width=0,height=0,do_rectify=False))
    assert Intrinsics.from_camera_info(info) == k
    print("PASS: ground, side return, low box, central leg, missing depth and 10 cm / 1 m boundaries.")


if __name__ == "__main__":
    run()
