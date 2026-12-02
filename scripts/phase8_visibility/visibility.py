"""Edge visibility.

Prediction, for every point of the expected (CT) lumen contour in the US plane:
  incidence angle  theta = angle between the scan line (radial from the convex virtual apex) and the in-plane
                   normal of the wall; 0 deg = beam perpendicular to the wall = strong specular echo,
                   90 deg = beam tangent to the wall = edge invisible
  out-of-plane     |n_z| = elevation component of the 3D wall normal; large = the wall crosses the image
                   plane obliquely -> partial-volume blur over the slice thickness
  V = cos(theta)^p_spec * (1 - |n_z|^2)^(p_oop / 2)          in [0, 1]

Measurement on the US frame at the same points:
  edge strength along the scan line = max |dI/ds| within +-search_mm of the point (tolerates the residual
  registration error), normalised by the frame's median gradient magnitude inside the sector; the same along
  the in-plane wall normal is also stored (direction-independent edge strength).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..phase4_ct_calib import probe_geometry as PG


def predict(sector, xy: np.ndarray, normal: np.ndarray, p_spec: float = 2.0, p_oop: float = 1.0) -> dict:
    n2 = normal[:, :2]
    nn = np.linalg.norm(n2, axis=1)
    n2u = n2 / (nn[:, None] + 1e-12)
    d = sector.beam_dir(xy[:, 0], xy[:, 1])
    cos_t = np.abs((d * n2u).sum(1))
    nz = np.clip(np.abs(normal[:, 2]), 0, 1)
    V = cos_t ** p_spec * (1 - nz ** 2) ** (p_oop / 2)
    return {"theta_deg": np.degrees(np.arccos(np.clip(cos_t, 0, 1))), "nz": nz, "V": V, "beam": d, "n2": n2u}


class EdgeMeter:
    def __init__(self, geo: dict, sector, *, search_mm: float = 4.0, step_mm: float = 0.25, blur_px: float = 1.5):
        self.geo, self.sector = geo, sector
        self.s = np.arange(-search_mm - 1.0, search_mm + 1.0 + 1e-9, step_mm)
        self.step, self.search, self.blur = step_mm, search_mm, blur_px

    def frame_scale(self, im: np.ndarray, mask: np.ndarray) -> float:
        gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
        g = np.hypot(gx, gy)[mask > 0]
        # Sobel ~ 8 x per-pixel difference; convert to intensity per mm along a line
        return float(np.median(g) / 8.0 * self.geo["px_per_mm"]) + 1e-6

    def profiles(self, im: np.ndarray, xy: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        P = xy[:, None, :] + self.s[None, :, None] * dirs[:, None, :]            # (n, m, 2) image mm
        px = PG.image_mm_to_pixels(np.c_[P.reshape(-1, 2), np.zeros(P.shape[0] * P.shape[1])], self.geo)
        mx = px[:, 0].reshape(P.shape[:2]).astype(np.float32)
        my = px[:, 1].reshape(P.shape[:2]).astype(np.float32)
        return cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def measure(self, gray: np.ndarray, mask: np.ndarray, xy: np.ndarray, beam: np.ndarray, n2: np.ndarray) -> dict:
        im = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), self.blur)
        sc = self.frame_scale(im, mask)
        out = {}
        for name, dirs in (("beam", beam), ("normal", n2)):
            I = self.profiles(im, xy, dirs)
            g = np.gradient(I, self.step, axis=1)
            w = np.abs(self.s) <= self.search
            G = np.abs(g[:, w])
            j = G.argmax(1)
            out[f"edge_{name}"] = G.max(1) / sc
            out[f"edge_{name}_offset_mm"] = self.s[w][j]
        out["frame_grad_scale"] = sc
        return out


def spearman(a, b):
    from scipy.stats import spearmanr

    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return float("nan"), 0
    r = spearmanr(a[ok], b[ok])
    return float(r.correlation), int(ok.sum())


def colour(V: np.ndarray) -> np.ndarray:
    """V in [0,1] -> BGR, red (invisible) -> yellow -> green (visible)."""
    V = np.clip(V, 0, 1)
    r = np.where(V < 0.5, 255, (1 - V) * 2 * 255)
    g = np.where(V < 0.5, V * 2 * 255, 255)
    return np.stack([np.zeros_like(V), g, r], 1).astype(np.uint8)
