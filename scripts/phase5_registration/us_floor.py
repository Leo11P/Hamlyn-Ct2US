"""Detection of the support-platform surface ("floor" band) in convex US frames.

The phantom sits on rods above a large flat box (the support platform, also visible in the CBCT).
In the US image its top face is the strongest, laterally extended dark->bright step below the vessel.
A plane intersects the (Cartesian) image plane in a straight line, so per frame we sample radial
profiles, take the strongest step per ray and fit a line with RANSAC in image mm.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..phase4_ct_calib.probe_geometry import pixels_to_image_mm


class FloorDetector:
    def __init__(self, us_geo: dict, *, n_rays: int = 72, min_depth_mm: float = 60.0, max_depth_mm: float = 155.0,
                 step_mm: float = 1.5, blur_px: float = 3.0, inlier_mm: float = 2.5, min_inlier_frac: float = 0.4,
                 min_span_mm: float = 40.0, seed: int = 0):
        g = us_geo
        self.geo = g
        a = np.array(g["apex_px"], float)
        ppm = g["px_per_mm"]
        margin = np.radians(3.0)
        th = np.linspace(g["theta_left_rad"] + margin, g["theta_right_rad"] - margin, n_rays)
        r0 = g["r_top_px"] + min_depth_mm * ppm
        r1 = min(g["r_bottom_px"] - 3 * ppm, g["r_top_px"] + max_depth_mm * ppm)
        r = np.arange(r0, r1, 0.5 * ppm)                     # 0.5 mm radial sampling
        self.r, self.th = r, th
        # sample grid (pixels) - same angle convention as pixels_to_image_mm: x = sin(th), y = cos(th)
        self.map_x = (a[0] + r[None, :] * np.sin(th)[:, None]).astype(np.float32)
        self.map_y = (a[1] + r[None, :] * np.cos(th)[:, None]).astype(np.float32)
        self.k = max(1, int(round(step_mm * 2)))            # samples per step (0.5 mm each)
        self.blur = blur_px
        self.inlier_mm, self.min_frac, self.min_span = inlier_mm, min_inlier_frac, min_span_mm
        self.rng = np.random.default_rng(seed)

    def __call__(self, gray: np.ndarray) -> dict | None:
        im = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), self.blur)
        P = cv2.remap(im, self.map_x, self.map_y, cv2.INTER_LINEAR)          # (rays, radii)
        k = self.k
        step = np.zeros_like(P)
        step[:, k:-k] = P[:, 2 * k:] - P[:, :-2 * k]                          # bright below dark
        # the floor is bright *and* a step: weight the step by the brightness just below it
        below = np.zeros_like(P)
        below[:, :-k] = P[:, k:]
        score = step * np.clip(below / 255.0, 0, 1)
        j = score.argmax(1)
        s = score[np.arange(len(j)), j]
        px = np.stack([self.map_x[np.arange(len(j)), j], self.map_y[np.arange(len(j)), j]], 1)
        pts = pixels_to_image_mm(px, self.geo)[:, :2]
        ok = s > max(8.0, 0.25 * np.percentile(s, 90))
        if ok.sum() < 8:
            return None
        best = None
        idx = np.flatnonzero(ok)
        for _ in range(200):
            a, b = self.rng.choice(idx, 2, replace=False)
            d = pts[b] - pts[a]
            L = np.linalg.norm(d)
            if L < 10:
                continue
            n = np.array([-d[1], d[0]]) / L
            res = np.abs((pts[idx] - pts[a]) @ n)
            inl = idx[res < self.inlier_mm]
            sc = s[inl].sum()
            if best is None or sc > best[0]:
                best = (sc, inl)
        if best is None:
            return None
        inl = best[1]
        # least-squares line through inliers (total least squares)
        c = pts[inl].mean(0)
        _, _, vt = np.linalg.svd(pts[inl] - c)
        n = vt[1]
        inl = idx[np.abs((pts[idx] - c) @ n) < self.inlier_mm]
        frac = len(inl) / len(self.th)
        span = float(np.ptp(pts[inl] @ vt[0])) if len(inl) else 0.0
        if frac < self.min_frac or span < self.min_span:
            return None
        return {"points_mm": np.c_[pts[inl], np.zeros(len(inl))], "px": px[inl], "inlier_frac": frac, "span_mm": span,
                "strength": float(np.median(s[inl])), "normal_img": n, "angle_deg": float(np.degrees(np.arctan2(vt[0][1], vt[0][0])))}
