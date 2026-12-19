"""Metric straight-path clearance for a calibrated, rectified D435i depth frame.

Robot coordinates (metres): right, forward from the front reference plane, up.
Positive angles are yaw towards robot right, pitch nose-down, roll right side down.
The rotation is applied as camera-local roll, pitch, then heading/yaw.
"""
from dataclasses import dataclass, fields
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ground_reference import GroundPlane, INLIER_M, fit_ground
from depth_evidence import review


LIMIT_MM = 1000
MIN_HEIGHT_MM = 100
EPS_M = 1.0e-7  # Sub-micrometre numerical guard at inclusive boundaries.


@dataclass(frozen=True)
class Calibration:
    camera_height_m: float
    camera_forward_m: float
    camera_right_m: float
    pitch_down_deg: float
    yaw_right_deg: float
    roll_right_down_deg: float
    swept_width_m: float
    side_margin_m: float

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Calibration needs a finite measured number for " + f.name)
        if self.camera_height_m <= 0 or self.swept_width_m <= 0 or self.side_margin_m < 0:
            raise ValueError("Invalid camera height, swept width or side margin")
        if abs(self.pitch_down_deg) >= 90 or max(abs(self.yaw_right_deg), abs(self.roll_right_down_deg)) > 180:
            raise ValueError("Invalid mounting angle in degrees")

    @classmethod
    def from_json(cls, path):
        with Path(path).expanduser().open(encoding="utf-8-sig") as f:
            values = json.load(f)
        keys = {f.name for f in fields(cls)}
        if not isinstance(values, dict) or set(values) != keys:
            raise ValueError("Calibration JSON must contain exactly: " + ", ".join(sorted(keys)))
        return cls(**values)

    @property
    def half_width_m(self):
        return self.swept_width_m / 2 + self.side_margin_m


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if self.width < 2 or self.height < 2 or self.fx <= 0 or self.fy <= 0:
            raise ValueError("Invalid depth intrinsics or image size")
        if not all(math.isfinite(v) for v in (self.fx, self.fy, self.cx, self.cy)):
            raise ValueError("Depth intrinsics must be finite")

    @classmethod
    def from_camera_info(cls, msg):
        if hasattr(msg, "k"):
            raw_k = np.asarray(msg.k, dtype=float).reshape(3, 3)
            if not np.isfinite(raw_k).all() or min(raw_k[0, 0], raw_k[1, 1]) <= 0:
                raise ValueError("Uncalibrated depth CameraInfo")
        p = np.asarray(msg.p, dtype=float).reshape(3, 4)
        # P describes the rectified depth frame. An offset stereo projection,
        # cropped ROI or binned calibration needs its own geometry adaptation.
        if not np.allclose(p[2], [0, 0, 1, 0]) or not np.allclose(p[[0, 0, 1, 1], [1, 3, 0, 3]], 0):
            raise ValueError("Unsupported rectified depth projection matrix")
        if getattr(msg, "binning_x", 0) > 1 or getattr(msg, "binning_y", 0) > 1:
            raise ValueError("Binned CameraInfo is unsupported")
        roi = getattr(msg, "roi", None)
        if roi is not None and (roi.x_offset or roi.y_offset or roi.width not in (0, msg.width)
                                or roi.height not in (0, msg.height)):
            raise ValueError("Cropped CameraInfo is unsupported")
        return cls(msg.width, msg.height, p[0, 0], p[1, 1], p[0, 2], p[1, 2])


@dataclass(frozen=True)
class Assessment:
    state: str
    reason: str
    nearest_mm: Optional[int]
    pixel: Optional[Tuple[int, int]]
    height_m: Optional[float]
    right_m: Optional[float]
    forward_m: Optional[float]
    corridor_mask: np.ndarray
    obstacle_mask: np.ndarray
    coverage_mask: np.ndarray
    ground_mask: np.ndarray
    ground_plane: Optional[GroundPlane]
    coverage_problem: Optional[str] = None
    review_mask: Optional[np.ndarray] = None
    # Diagnostic only. None if the ground or the field of view was not verified.
    layer_check: Optional[tuple] = None


def camera_rotation(cal):
    """Columns map optical right/down/forward basis vectors into robot axes."""
    yaw, pitch, roll = np.radians([cal.yaw_right_deg, cal.pitch_down_deg, cal.roll_right_down_deg])
    sy, sp, sr = np.sin([yaw, pitch, roll])
    cy, cp, cr = np.cos([yaw, pitch, roll])
    return np.array([[cy*cr - sy*sp*sr, -cy*sr - sy*sp*cr, sy*cp],
                     [-sy*cr - cy*sp*sr, sy*sr - cy*sp*cr, cy*cp],
                     [-cp*sr, -cp*cr, -sp]], dtype=float)


@lru_cache(maxsize=2)
def _rays(k, cal):
    x = (np.arange(k.width, dtype=np.float32)[None, :] - k.cx) / k.fx
    y = (np.arange(k.height, dtype=np.float32)[:, None] - k.cy) / k.fy
    return tuple(np.asarray(a*x + b*y + c, dtype=np.float32)
                 for a, b, c in camera_rotation(cal))


def _gate_quality(total, seen, gate, layers=None):
    """Equal physical heights, not pixel counts, for supported floor obstacles.

    In the opt-in course every obstacle extends down to the level floor. Check
    every stack starting at the bottom: low, low+middle and all three layers.
    Never borrow evidence from a neighbour, a different distance or a different
    exposure. A clipped column cannot compensate for missing data.
    """
    full = bool((gate != 1. or np.all(total >= 1)) and np.all(seen >= .80*total))
    if layers is None:
        return full
    t = total.reshape(3,8)
    s = seen.reshape(3,8)
    rate = np.divide(s,t,out=np.zeros((3,8),dtype=float),where=t>0)
    complete = np.all(t>0,axis=0)
    low_ok = 5*s[0] >= 4*t[0]
    lower_ok = rate[0]+rate[1] >= 1.6-1.e-12
    column_ok = np.sum(rate,axis=0) >= 2.4-1.e-12
    # Only a complete vertical section can use the column test.
    clipped = np.all(5*s>=4*t,axis=0) & (gate!=1.)
    prior = np.where(complete,low_ok & (5*s[1]>=4*t[1]) & column_ok,clipped)
    ok = np.where(complete,low_ok & lower_ok & column_ok,clipped)
    layers.append((int(gate*100),bool(prior.all()),bool(ok.all()),tuple(np.flatnonzero(~ok)+1)))
    return bool(ok.all())


def _coverage(valid, corridor, forward, k, cal, plane, rays, count_gate=None, layers=None):
    """Check visible rays across three gates, using 8 by 3 metric tiles per gate.

    The 1 m gate must be fully visible. Include visible portions of the 0.5 and
    0.75 m gates. Gate height bounds are for depth *availability* only. Hits
    above the gates are still tested by the full-frame obstacle predicate.
    """
    tested = np.zeros(valid.shape, bool)
    half = cal.half_width_m
    hmin = MIN_HEIGHT_MM / 1000
    hmax = max(cal.camera_height_m, hmin + 0.15)
    norm = math.sqrt(1 + plane.a**2 + plane.b**2)
    rot = camera_rotation(cal)
    quality = True
    for gate in (1.0, 0.75, 0.5):
        corners = np.array([[r, gate, plane.a*r + plane.b*gate + plane.c + h*norm]
                            for r in (-half, half) for h in (hmin, hmax)])
        optical = (corners - [cal.camera_right_m, cal.camera_forward_m, cal.camera_height_m]) @ rot
        if np.any(optical[:, 2] <= 1e-6):
            return tested, "gate behind or across camera plane"
        u = k.fx * optical[:, 0] / optical[:, 2] + k.cx
        v = k.fy * optical[:, 1] / optical[:, 2] + k.cy
        if gate == 1.0 and (u.min() < 0 or v.min() < 0 or u.max() > k.width-1 or v.max() > k.height-1):
            return tested, "1 m gate outside depth field of view"
        x0 = max(0, math.floor(u.min()))
        x1 = min(k.width, math.ceil(u.max())+1)
        y0 = max(0, math.floor(v.min()))
        y1 = min(k.height, math.ceil(v.max())+1)
        if x1 <= x0 or y1 <= y0:
            return tested, "near path gate outside depth field of view"
        if count_gate is not None:
            total,seen = count_gate(gate, x0, x1, y0, y1, tested, hmin, hmax, norm)
        else:
            crop = np.s_[y0:y1, x0:x1]
            rr, rf, ru = (ray[crop] for ray in rays)
            d = np.divide(gate - cal.camera_forward_m, rf, out=np.zeros_like(rf), where=rf > 1e-6)
            r = cal.camera_right_m + d*rr
            h = plane.height_above(r, gate, cal.camera_height_m + d*ru)
            inside = (d > 0) & (np.abs(r) <= half) & (h >= hmin) & (h <= hmax)
            tested[crop] |= inside
            ix = np.clip(((r[inside]/half+1)*4).astype(np.intp), 0, 7)
            iy = np.clip(((h[inside]-hmin)/(hmax-hmin)*3).astype(np.intp), 0, 2)
            tile = iy*8 + ix
            total = np.bincount(tile, minlength=24)
            # An off-path return that occludes the gate (for example the robot's
            # own chassis ahead of the imager) doesn't establish free space there.
            visible = valid[crop] & (corridor[crop] | (forward[crop] >= gate))
            seen = np.bincount(tile[visible[inside]], minlength=24)
        if not total.any():
            return tested, "no visible samples on path gate"
        if not _gate_quality(total,seen,gate,layers):
            quality = False
    return tested, None if quality else "insufficient depth coverage of path"


def assess_3d(depth_mm, intrinsics, cal, *, boxes=False):
    if not isinstance(depth_mm, np.ndarray) or depth_mm.shape != (intrinsics.height, intrinsics.width):
        raise ValueError("Depth frame and CameraInfo dimensions differ")
    if depth_mm.dtype.kind != "u" or depth_mm.dtype.itemsize != 2:
        raise ValueError("Expected rectified 16UC1 depth in millimetres")
    valid = (depth_mm != 0) & (depth_mm != 65535)
    rays = _rays(intrinsics, cal)
    depth = depth_mm.astype(np.float32) * np.float32(0.001)
    right = cal.camera_right_m + depth*rays[0]
    forward = cal.camera_forward_m + depth*rays[1]
    up = cal.camera_height_m + depth*rays[2]
    corridor = (valid & (forward > 0) & (forward <= LIMIT_MM/1000 + EPS_M)
                & (np.abs(right) <= cal.half_width_m + EPS_M))
    empty = np.zeros(valid.shape, bool)
    plane = fit_ground(right, forward, up, valid)
    if plane is None:
        return Assessment("UNKNOWN", "ground plane unconfirmed", None, None, None, None, None,
                          corridor, empty, empty, empty, None)

    height = plane.height_above(right, forward, up)
    ground = valid & (np.abs(height) <= INLIER_M)
    obstacles = corridor & (height >= MIN_HEIGHT_MM/1000 - EPS_M)
    layers=[] if boxes else None
    tested, problem = _coverage(valid, corridor, forward, intrinsics, cal, plane, rays,layers=layers)
    details=tuple(layers) if layers is not None and len(layers)==3 else None
    nearest = (np.unravel_index(np.where(obstacles, forward, np.inf).argmin(), forward.shape)
               if obstacles.any() else None)
    mask = tested & ~valid if problem else None
    if not problem:
        problem, mask = review(depth, valid, intrinsics, cal, rays, plane, height,
                               right, forward, up, tested, nearest)
    if nearest is not None:
        row, col = nearest
        f = float(forward[row, col])
        return Assessment("DANGER", "obstacle in straight path", int(round(1000*f)),
                          (int(col), int(row)), float(height[row, col]), float(right[row, col]), f,
                          corridor, obstacles, tested, ground, plane, problem, mask, details)
    return Assessment("UNKNOWN" if problem else "CLEAR", problem or "observed path clear",
                      None, None, None, None, None, corridor, obstacles, tested, ground, plane, problem, mask, details)
