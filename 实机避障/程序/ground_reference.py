"""Estimate a local flat floor near the measured standing pose. Coordinates in metres."""
from dataclasses import dataclass
import math

import numpy as np


MAX_SLOPE = math.tan(math.radians(8.0))
MAX_INTERCEPT_M = 0.05
INLIER_M = 0.018
MIN_SAMPLES = 36


@dataclass(frozen=True)
class GroundPlane:
    a: float
    b: float
    c: float

    def height_above(self, right, forward, up):
        """Signed perpendicular distance to up = a*right + b*forward + c."""
        return (up - (self.a * right + self.b * forward + self.c)) / math.sqrt(
            1.0 + self.a * self.a + self.b * self.b)


def fit_ground(right, forward, up, valid):
    """Return None unless one near-horizontal floor has distributed spatial support."""
    rows, cols = valid.shape
    step = (slice(None, None, max(1, (rows+55)//56)),
            slice(None, None, max(1, (cols+95)//96)))
    r, f, h = right[step], forward[step], up[step]
    near_prior = (np.abs(h) <= MAX_INTERCEPT_M + MAX_SLOPE * np.hypot(r, f) + INLIER_M)
    use = valid[step] & (np.abs(r) < 1.0) & (f > 0.12) & (f < 2.25) & near_prior
    if np.count_nonzero(use) < MIN_SAMPLES:
        return None
    r, f, h = (v[use].astype(np.float64) for v in (r, f, h))

    # Three-point candidate planes and the surveyed level floor. Reject walls,
    # furniture tops well above the surveyed floor, and nearly collinear triples.
    samples = np.random.RandomState(19).randint(len(h), size=(3, 64))
    i, j, k = samples
    dr1, df1, dh1 = r[j]-r[i], f[j]-f[i], h[j]-h[i]
    dr2, df2, dh2 = r[k]-r[i], f[k]-f[i], h[k]-h[i]
    det = dr1 * df2 - dr2 * df1
    good = np.abs(det) > 0.015
    i = i[good]
    a = ((dh1*df2 - dh2*df1)[good] / det[good])
    b = ((dr1*dh2 - dr2*dh1)[good] / det[good])
    c = h[i] - a*r[i] - b*f[i]
    feasible = (np.hypot(a, b) <= MAX_SLOPE) & (np.abs(c) <= MAX_INTERCEPT_M)
    a, b, c = (np.r_[0.0, v[feasible]] for v in (a, b, c))
    errors = np.abs(a[:, None]*r + b[:, None]*f + c[:, None] - h)
    candidates = errors <= INLIER_M
    keep = candidates[np.argmax(candidates.sum(axis=1))]
    design = np.column_stack((r, f, np.ones_like(r)))
    for _ in range(2):
        if keep.sum() < max(MIN_SAMPLES, 0.50*len(h)):
            return None
        coeffs, _, rank, _ = np.linalg.lstsq(design[keep], h[keep], rcond=None)
        if rank < 3:
            return None
        a, b, c = coeffs
        residual = h - (a*r + b*f + c)
        keep = np.abs(residual) <= INLIER_M
    if (math.hypot(a, b) > MAX_SLOPE or abs(c) > MAX_INTERCEPT_M
            or keep.sum() < max(MIN_SAMPLES, 0.50*len(h))):
        return None
    # Reject an upper surface when a substantial lower layer is visible.
    if np.count_nonzero(residual < -2 * INLIER_M) > 0.12 * len(h):
        return None
    support_r, support_f = r[keep], f[keep]
    r10, r90 = np.percentile(support_r, (10, 90))
    f10, f90 = np.percentile(support_f, (10, 90))
    if r10 > -0.08 or r90 < 0.08 or f90-f10 < 0.35 or f10 > 1.25:
        return None
    if np.linalg.eigvalsh(np.cov(support_r, support_f))[0] < 0.065**2:
        return None
    return GroundPlane(float(a), float(b), float(c))
