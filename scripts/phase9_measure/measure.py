"""Diameter measurements on 2D lumen contours and the obliquity model.

An oblique plane (angle alpha between the image normal and the vessel axis) cuts a cylinder of diameter D in
an ellipse with minor axis D and major axis D / cos(alpha), the major axis lying along the in-plane projection
of the vessel axis. A caliper through the centre at angle phi from the major axis measures the chord
    L(alpha, phi) = D / sqrt(cos^2(alpha) cos^2(phi) + sin^2(phi))
so the obliquity error of a given caliper is L / D - 1.
"""
from __future__ import annotations

import numpy as np


def polygon_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_centroid(xy: np.ndarray) -> np.ndarray:
    x, y = xy[:, 0], xy[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = cr.sum() / 2
    if abs(A) < 1e-9:
        return xy.mean(0)
    return np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6 * A)


def chord(xy: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray]:
    """Length of the chord of the closed polygon through c along unit direction d, and its two end points."""
    nrm = np.array([-d[1], d[0]])
    s = (xy - c) @ nrm
    t = (xy - c) @ d
    s2, t2 = np.roll(s, -1), np.roll(t, -1)
    cr = (s <= 0) != (s2 <= 0)
    if cr.sum() < 2:
        return float("nan"), np.full((2, 2), np.nan)
    u = s[cr] / (s[cr] - s2[cr])
    tc = t[cr] + u * (t2[cr] - t[cr])
    lo, hi = tc.min(), tc.max()
    return float(hi - lo), np.array([c + lo * d, c + hi * d])


def measures(xy: np.ndarray, beam_dir_fn) -> dict:
    c = polygon_centroid(xy)
    A = polygon_area(xy)
    q = xy - c
    ev, evec = np.linalg.eigh(np.cov(q.T))
    major_dir = evec[:, 1]
    minor_len, _ = chord(xy, c, evec[:, 0])
    major_len, _ = chord(xy, c, major_dir)
    b = beam_dir_fn(c)
    ax_len, ax_pts = chord(xy, c, b)
    return {"centroid": c, "area_mm2": A, "eq_diameter_mm": float(2 * np.sqrt(A / np.pi)), "minor_mm": minor_len, "major_mm": major_len,
            "axial_caliper_mm": ax_len, "axial_caliper_pts": ax_pts, "beam": b, "major_dir": major_dir}


def obliquity_chord_factor(alpha_rad: float, phi_rad: float) -> float:
    return float(1.0 / np.sqrt(np.cos(alpha_rad) ** 2 * np.cos(phi_rad) ** 2 + np.sin(phi_rad) ** 2))


def point_in_polygon(p: np.ndarray, xy: np.ndarray) -> bool:
    x, y = p
    xs, ys = xy[:, 0], xy[:, 1]
    xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (ys2 > y)
    xint = xs + (y - ys) * (xs2 - xs) / (ys2 - ys + 1e-12)
    return bool(np.sum(cond & (x < xint)) % 2)


def distance_to_polygon(p: np.ndarray, xy: np.ndarray) -> float:
    a, b = xy, np.roll(xy, -1, axis=0)
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / ((ab * ab).sum(1) + 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))


def edge_caliper(gray, geo, c: np.ndarray, b: np.ndarray, L_seg: float, *, search_out_mm: float = 8.0, search_in_mm: float = 1.0,
                 step_mm: float = 0.2, blur_px: float = 2.0) -> tuple[float, np.ndarray]:
    """Axial caliper placed like a sonographer: on each side, at the strongest dark -> bright transition
    (maximum outward intensity gradient along the scan line) near the boundary of the segmented lumen."""
    import cv2

    from ..phase4_ct_calib import probe_geometry as PG

    im = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), blur_px)
    half = L_seg / 2
    s = np.arange(-half - search_out_mm, half + search_out_mm + 1e-9, step_mm)
    P = c[None] + s[:, None] * b[None]
    px = PG.image_mm_to_pixels(np.c_[P, np.zeros(len(P))], geo).astype(np.float32)
    I = cv2.remap(im, px[:, :1].reshape(1, -1), px[:, 1:].reshape(1, -1), cv2.INTER_LINEAR)[0]
    g = np.gradient(I, step_mm)
    lo_m = (s <= -half + search_in_mm) & (s >= -half - search_out_mm)        # proximal wall: intensity rises towards the probe
    hi_m = (s >= half - search_in_mm) & (s <= half + search_out_mm)          # distal wall: intensity rises away from the probe
    if not lo_m.any() or not hi_m.any():
        return float("nan"), np.full((2, 2), np.nan)
    s_lo = s[lo_m][np.argmax(-g[lo_m])]
    s_hi = s[hi_m][np.argmax(g[hi_m])]
    return float(s_hi - s_lo), np.array([c + s_lo * b, c + s_hi * b])
