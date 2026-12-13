"""Offline, synthetic round trip for lab_capture.py. No ROS or robot."""
import csv
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace as Msg
import zlib

import numpy as np

from check_corridor import example_calibration, synthetic_scene
from lab_capture import ColorSamples, Recorder, frames, read_meta, replay


def check_color(path):
    from gauge_reader import rgb_from_message
    rgb = np.arange(2*7*3, dtype=np.uint8).reshape(2, 7, 3)
    color = ColorSamples(path)
    for name in ("rgb8", "bgr8", "rgba8", "bgra8"):
        data = rgb[:, :, ::-1] if name.startswith("bgr") else rgb
        if "a" in name:
            data = np.pad(data, ((0, 0), (0, 0), (0, 1)), constant_values=255)
        rows = np.pad(data.reshape(2, -1), ((0, 0), (0, 2)))
        image = Msg(encoding=name, width=7, height=2, step=rows.shape[1], data=rows.tobytes(),
                    header=Msg(stamp=Msg(sec=10, nanosec=0)))
        np.testing.assert_array_equal(rgb_from_message(image), rgb)
        color.receive(image)
    image.header.stamp.nanosec = 999999999
    color.receive(image)
    assert color.saved == 1
    image.header.stamp = Msg(sec=11, nanosec=0)
    color.receive(image)
    assert color.saved == 2
    for stamp in (10000000000, 11000000000):
        png = (color.folder / f"rgb_{stamp}.png").read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n") and png[37:41] == b"IDAT"
        size = struct.unpack(">I", png[33:37])[0]
        decoded = zlib.decompress(png[41:41+size])
        assert decoded == b"".join(b"\x00" + row.tobytes() for row in rgb)
    color.limit = color.size
    image.header.stamp.sec += 1
    color.receive(image)
    assert color.stop and color.saved == 2
    image.data = image.data[:-1]
    try:
        rgb_from_message(image)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated RGB accepted")


def pair(k, depth, tick):
    stamp = Msg(sec=10, nanosec=tick * 100_000_000)
    header = Msg(stamp=stamp, frame_id="optical")
    # Big-endian pixels with row padding must survive losslessly on Windows.
    data = np.pad(depth, ((0, 0), (0, 1))).astype(">u2").tobytes()
    image = Msg(header=header, width=k.width, height=k.height, encoding="16UC1",
                data=data, is_bigendian=True, step=2*k.width+2)
    info = Msg(header=header, width=k.width, height=k.height,
               k=[k.fx, 0, k.cx, 0, k.fy, k.cy, 0, 0, 1],
               p=[k.fx, 0, k.cx, 0, 0, k.fy, k.cy, 0, 0, 0, 1, 0])
    return image, info


def run():
    k, cal = example_calibration()
    floor = synthetic_scene(k, cal)
    obstacle = synthetic_scene(k, cal, [((-.05, .85, .0), (.05, .95, .30))])
    blank = np.zeros_like(floor)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.l3cap"
        check_color(path)
        table = path.with_suffix(".csv")
        with path.open("xb") as f:
            rec = Recorder(f, cal, 5, 8, "/leg_odom2")
            image, info = pair(k, floor, 0)
            q = Msg(x=0., y=0., z=0., w=1.)
            imu = Msg(header=image.header, linear_acceleration=q, angular_velocity=q, orientation=q)
            odom = Msg(header=image.header, child_frame_id="base",
                       pose=Msg(pose=Msg(position=q, orientation=q)))
            rec.receive("imu", imu, 10**10)
            rec.receive("odom", odom, 10**10)
            for i, data in enumerate((floor, blank, obstacle, blank, blank)):
                image, info = pair(k, data, i)
                now = 10**10+i*100_000_000
                if i == 3:
                    rec.receive("depth", image, now)  # no matching CameraInfo
                elif i == 2:
                    rec.receive("depth", image, now)
                    rec.receive("info", info, now)
                else:
                    rec.receive("info", info, now)
                    rec.receive("depth", image, now)
            assert rec.count["saved"] == 3 and rec.count["pairs"] == 4, rec.status()
            assert rec.count["paired_imu"] == rec.count["paired_odom"] == 1
            rec.limit = f.tell()
            image, info = pair(k, floor, 6)
            rec.receive("depth", image, 10_600_000_000)
            rec.receive("info", info, 10_600_000_000)
            assert rec.stop and f.tell() == rec.limit
        with path.open("rb") as f:
            assert "cmd" not in read_meta(f)["topics"]
            decoded = list(frames(f))
            assert len(decoded) == 3
            for (_, image, info), original in zip(decoded, (floor, obstacle, blank)):
                np.testing.assert_array_equal(np.frombuffer(image.data, "<u2"), original.ravel())
        result = replay(Msg(file=path, csv=table, config=None))
        assert result["CLEAR"] == result["DANGER"] == result["UNKNOWN"] == 1
        with table.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
            assert [r["state"] for r in rows] == ["CLEAR", "DANGER", "UNKNOWN"]
            assert rows[0]["odom_stamp_ns"] and not rows[1]["imu_stamp_ns"]
            assert abs(float(rows[1]["forward_m"]) - .85) < .001
        # A truncated final payload must not masquerade as a valid observation.
        path.write_bytes(path.read_bytes()[:-4])
        with path.open("rb") as f:
            read_meta(f)
            records = frames(f)
            next(records)
            next(records)
            try:
                next(records)
            except ValueError:
                pass
            else:
                raise AssertionError("truncated frame accepted")
    print("PASS: depth pairing, stride, endianness, sample age, disk cap, replay, CSV, RGB/BGR PNG, truncation")


if __name__ == "__main__":
    run()
