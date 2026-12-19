"""Conservative single-exposure checks. No scene truth, RGB or hole filling.

All dimensions here are design assumptions, not measured D435i tolerances.
The checks may veto motion. They cannot certify a surface is traversable.
"""
import math

import numpy as np


GAP = "continuous depth gap across path"
DROP = "returns below expected floor"
SPECK = "isolated near return"
FLOOR_GAP = "missing depth on expected floor"
LOW_EDGE = "height near 10 cm boundary"
TILT = "floor-aligned path disagrees"
# Fractions of the focal length approximate projected spans at one metre.
# An isolated 1-pixel wide line can still have long vertical support.
MAX_BELOW_M = .055
EDGE_BAND_M = .003


def _patch(mask, k, windows, fraction):
    """Does any window contain a dense patch? Crop first for sparse defects."""
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return False
    cols = np.flatnonzero(mask.any(axis=0))
    crop = mask[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    if fraction >= .90:
        # For w,h >= 2, disjoint 2x2 tiles number at least w*h/9.
        # A 90%-full window therefore MUST contain a full 2x2 tile.
        # Reject scattered holes before constructing the integral image.
        pairs = crop[1:] & crop[:-1]
        if not (pairs[:,:-1] & pairs[:,1:]).any():
            return False
    prefix = None
    for x_span, y_span in windows:
        w, h = max(2, math.ceil(x_span*k.fx)), max(2, math.ceil(y_span*k.fy))
        if mask.shape[0] < h or mask.shape[1] < w:
            continue
        required = math.ceil(fraction*(w*h) - 1.e-9)
        # Entire outer rows/columns may be zero and still meet the density
        # requirement. Count the cropped support against the FULL window.
        h, w = min(h,crop.shape[0]), min(w,crop.shape[1])
        if h*w < required:
            continue
        if prefix is None:
            prefix = np.zeros((crop.shape[0]+1, crop.shape[1]+1), np.int32)
            s = prefix[1:, 1:]
            np.cumsum(crop, axis=1, dtype=np.int32, out=s)
            np.cumsum(s, axis=0, out=s)
        total = prefix[h:, w:] - prefix[h:, :-w] - prefix[:-h, w:] + prefix[:-h, :-w]
        if total.max() >= required:
            return True
    return False


def _supported(depth, valid, row, col, k):
    # Check the same surface, including samples just outside a metric boundary.
    # Test span, not a blob area cut that would delete a thin stool leg.
    rx, ry = max(3, math.ceil(.022*k.fx)), max(3, math.ceil(.022*k.fy))
    region = np.s_[max(0, row-ry):row+ry+1, max(0, col-rx):col+rx+1]
    close = valid[region] & (np.abs(depth[region] - depth[row, col]) <= .030)
    y, x = np.nonzero(close)
    return len(x) >= 4 and (np.ptp(y) >= max(3, .012*k.fy) or np.ptp(x) >= max(3, .012*k.fx))


def _boundary(valid, k, cal, plane, height, right, forward, up):
    # Secondary hypothesis: the observed floor is level and the camera tilted
    # about its optical centre. Rotate n=(-a,-b,1)/norm onto vertical using
    # the minimum rotation (no independent yaw information). A real incline
    # is also possible: this check can veto a clear path, NEVER clear a hit.
    near = (valid & (forward > -.20) & (forward <= 1.30)
            & (np.abs(right) <= cal.half_width_m+.30) & (height >= .100-EDGE_BAND_M))
    if not near.any():
        return None, None
    norm = math.sqrt(1 + plane.a**2 + plane.b**2)
    origin = plane.height_above(cal.camera_right_m, cal.camera_forward_m, cal.camera_height_m)
    v, u = np.nonzero(near)
    h, f, r = height[v,u], forward[v,u], right[v,u]
    t = (norm*(h-origin) + up[v,u]-cal.camera_height_m)/(norm+1)
    level_f, level_r = f + plane.b*t, r + plane.a*t
    level = (level_f > 0) & (level_f <= 1.0000001) & (np.abs(level_r) <= cal.half_width_m)
    hits = level & (h >= .100-1.e-7)
    mask = np.zeros_like(valid)
    if hits.any():
        mask[v[hits],u[hits]] = True
        return TILT, mask
    # One depth unit of rounding is allowed only when assessing the height
    # boundary of a low top. Taller objects still use the exact metre gate.
    near_edge = (h < .100) & (
        ((level_f > 0) & (level_f <= 1.0010001) & (np.abs(level_r) <= cal.half_width_m))
        | ((f > 0) & (f <= 1.0010001) & (np.abs(r) <= cal.half_width_m)))
    mask[v[near_edge], u[near_edge]] = True
    return _edge_review(mask, k)


def _edge_review(mask, k):
    # Include single-row horizontal contours. A sparse sub-threshold point
    # by itself does not establish an object. Never suppress >=10 cm hits.
    width = max(4, math.ceil(.018*k.fx))
    if mask.any() and mask.shape[1] >= width:
        rows = mask[mask.any(axis=1)]
        count = np.zeros((len(rows), mask.shape[1]+1), np.int32)
        np.cumsum(rows, axis=1, dtype=np.int32, out=count[:, 1:])
        if np.any(count[:,width:] - count[:,:-width] >= width):
            return LOW_EDGE, mask
    return None, None


def review(depth, valid, k, cal, rays, plane, height, right, forward, up, tested, nearest):
    """Return a veto and the affected rays, or (None, None).

    Test the predicted intersection, not the position of a deep return. A
    missing patch / drop one metre ahead can return from much farther away.
    Unobserved floor outside the imager is not tested by this check.
    """
    if nearest is not None and not _supported(depth, valid, *nearest, k):
        mask = np.zeros_like(valid)
        mask[nearest] = True
        return SPECK, mask

    gaps = ~valid & tested
    if _patch(gaps, k, ((.008, .070), (.070, .008), (.028, .028)), .90):
        return GAP, gaps

    low = valid & (height < -MAX_BELOW_M)
    suspect = low | ~valid
    count = np.count_nonzero(suspect)
    if count:
        # For up = a*r + b*f + c the ray hits the plane at scale t/d.
        if count < valid.size//8:
            # Sparse holes are the common case. Only intersect those rays.
            ix = np.flatnonzero(suspect)
            rr, rf, ru = (ray.ravel()[ix] for ray in rays)
        else:
            ix = None
            rr, rf, ru = rays
        t = (cal.camera_height_m - plane.a*cal.camera_right_m
             - plane.b*cal.camera_forward_m - plane.c)
        d = plane.a*rr + plane.b*rf - ru
        f = cal.camera_forward_m*d + t*rf
        r = cal.camera_right_m*d + t*rr
        region = (d > 1.e-6) & (f > 0) & (f <= d) & (np.abs(r) <= cal.half_width_m*d)
        if ix is None:
            floor = region
        else:
            floor = np.zeros(valid.shape, bool)
            floor.ravel()[ix] = region
        below = floor & low
        if _patch(below, k, ((.025, .025), (.060, .012)), .80):
            return DROP, below
        missing = floor & ~valid
        if _patch(missing, k, ((.035, .035), (.080, .014)), .90):
            return FLOOR_GAP, missing

    # A flat 10 cm top can quantise slightly below 100 mm. Do not invent
    # a confirmed 10 cm hit, or grant clearance based on millimetres.
    if nearest is None:
        return _boundary(valid, k, cal, plane, height, right, forward, up)
    return None, None
