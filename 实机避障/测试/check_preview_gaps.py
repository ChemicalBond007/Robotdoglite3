"""用合成 D435i 深度图复现近处开口、远处受阻的情形。无需 ROS 或相机。"""
import ast
import contextlib
import io
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "程序"))
from corridor_geometry import Intrinsics, _rays


def load_preview():
    path = HERE / "程序" / "preview_gaps.py"
    code = path.read_text(encoding="utf-8")
    tree = ast.parse(code, filename=str(path))
    for part in ast.walk(tree):
        if isinstance(part, ast.Attribute) and part.attr in ("create_publisher", "publish"):
            raise AssertionError("只读预览不应发布消息")
    context = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code.split("def analyze(", 1)[0], str(path), "exec"), context)
    return context


V4 = load_preview()
K = Intrinsics(848, 480, 425, 425, 424, 240)
CAL = V4["cal"]


def depth(boxes, seed=450):
    """按横向中心、前表面、宽、高生成相交深度。背景为平地与远墙。"""
    rr, rf, ru = _rays(K, CAL)
    d = np.minimum((4.8-CAL.camera_forward_m)/rf,
                   CAL.camera_height_m/np.maximum(.00001, -ru))
    for x, y, w, height in boxes:
        lo = np.zeros_like(d)
        hi = np.full_like(d, 200.)
        for src, ray, low, high in (
            (CAL.camera_right_m, rr, x-w/2, x+w/2),
            (CAL.camera_forward_m, rf, y, y+.28),
            (CAL.camera_height_m, ru, 0, height),
        ):
            divisor = np.where(ray == 0., 1e-12, ray)
            a, b = (low-src)/divisor, (high-src)/divisor
            lo = np.maximum(lo, np.minimum(a, b))
            hi = np.minimum(hi, np.maximum(a, b))
        d = np.where((lo < hi) & (lo > 0), np.minimum(lo, d), d)
    rng = np.random.RandomState(seed)
    d = np.where(rng.uniform(0, 1, d.shape) < .28, 0, d+rng.normal(0, .00075, d.shape))
    return np.round(d*1000).astype("uint16")


def furniture(dx=-.28, y=.475, other=.635, w=.215):
    # 近处偏左，右侧的远障碍侵入后续通道。尺寸为测试设定。
    return [(dx, y, w, .86), (-.605, .615, .17, .42),
            (other+.07, .70, .14, .7), (.56, 1.30, .6, .72)]


class PreviewCases(unittest.TestCase):
    def test_near_opening_with_distant_obstruction(self):
        rng = np.random.RandomState(6821)
        for i in range(16):
            objects = furniture(rng.uniform(-.28, -.23), rng.uniform(.46, .495),
                                rng.uniform(.605, .645), rng.uniform(.18, .22))
            for sign, expected in [(1, "RIGHT GAP"), (-1, "LEFT GAP")]:
                with self.subTest(scene=i, direction=expected):
                    raw = depth([(sign*x, y, w, h) for x, y, w, h in objects], seed=791+i)
                    out = V4["scene"](raw, K)
                    self.assertEqual(out.status, expected)
                    self.assertTrue(out.gaps)
                    self.assertFalse(out.paths)
                    self.assertGreaterEqual(out.widths[int(sign > 0)], 56)

    def test_bounded_narrow_opening(self):
        raw = depth([(0, .75, .2, .38), (-.54, .75, .31, .44), (.54, .75, .31, .44)])
        out = V4["scene"](raw, K)
        self.assertEqual(out.status, "NO GAP")
        self.assertFalse(out.paths or out.gaps)

    def test_incomplete_visibility(self):
        for lo, hi in [(.50, 1), (.70, 1), (.86, 1), (.55, .60)]:
            raw = depth(furniture())
            raw[:, round(K.width*lo):round(K.width*hi)] = 0
            out = V4["scene"](raw, K)
            self.assertIn(out.status, ("HOLD", "CHECK VIEW"))
            self.assertFalse(out.paths or out.gaps)
        self.assertEqual(V4["scene"](np.zeros_like(raw), K).status, "HOLD")

    def test_thin_obstacle_and_turn_block(self):
        pin = depth(furniture()+[(.19, .5, .01, .62)])
        out = V4["scene"](pin, K)
        self.assertFalse(out.paths or out.gaps)
        for x, direction in [(-.16, "RIGHT"), (.0, "BOTH"), (.16, "LEFT")]:
            raw = depth([(x, .8, .476, .33)])
            out = V4["scene"](raw, K)
            self.assertEqual(out.status, direction + " PLAN")
            self.assertTrue(out.paths)
            raw[170:173, 844:] = 215
            out = V4["scene"](raw, K)
            self.assertEqual(out.status, direction + " GAP")
            self.assertEqual(out.n, 12)
            self.assertFalse(out.paths)


if __name__ == "__main__":
    unittest.main()
