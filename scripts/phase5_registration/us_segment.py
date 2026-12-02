"""Lumen segmentation on the US frames.

The phantom is immersed in water: the lumen is anechoic, but so is the water around the
vessel. What makes the lumen special is that it is ENCLOSED by the bright vessel wall.
As for the CT (phase 4), every dark pixel gets an enclosure score: the fraction of 16
in-plane rays (up to `max_ray_mm`) that meet bright material before leaving the sector.
Rays along a longitudinally cut vessel escape, the others hit the walls, so both
transverse (round) and longitudinal (band) lumens score high, while open water does not.
Specular wall dropout only removes a few rays, so the score is robust to it.
Candidates must also be convex-ish (solidity) and mostly surrounded by bright wall
(wall coverage of a 2.5 mm band), which rejects the water pockets above the tank floor.
Processing is done at quarter resolution (≈1.25 px/mm); contours are returned in screen
pixels of the full-resolution capture and in image-frame mm.
"""
from __future__ import annotations

import cv2
import numpy as np

DIRS16 = np.array([(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])


def enclosure2d(material: np.ndarray, inside: np.ndarray, max_ray_px: int) -> np.ndarray:
    """Fraction of 16 rays that hit `material` before leaving `inside` (the sector)."""
    H, W = material.shape
    P = max_ray_px + 1
    mat = np.pad(material, P)
    ins = np.pad(inside, P)
    hits = np.zeros((H, W), np.float32)
    hit = np.empty((H, W), bool)
    alive = np.empty((H, W), bool)
    for dx, dy in DIRS16:
        hit[:] = False
        alive[:] = True
        for s in range(1, max_ray_px + 1):
            ox, oy = int(round(dx * s)), int(round(dy * s))
            m = mat[P + oy:P + oy + H, P + ox:P + ox + W]
            hit |= alive & m
            alive &= ins[P + oy:P + oy + H, P + ox:P + ox + W] & ~m
        hits += hit
    return hits / len(DIRS16)


class LumenSegmenter:
    def __init__(self, sector_mask: np.ndarray, px_per_mm_full: float, *, scale: float = 0.25, max_ray_mm: float = 30.0,
                 min_enclosure: float = 0.75, min_area_mm2: float = 8.0, max_area_mm2: float = 3000.0,
                 near_field_mm: float = 3.0, top_px_full: float | None = None, min_solidity: float = 0.8,
                 min_coverage: float = 0.45):
        self.s = scale
        H, W = sector_mask.shape
        self.size = (int(W * scale), int(H * scale))
        sec = cv2.resize(sector_mask.astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST) > 0
        self.inside = cv2.erode(sec.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.border = sec & ~cv2.erode(sec.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        self.ppm = px_per_mm_full * scale
        self.max_ray = int(np.ceil(max_ray_mm * self.ppm))
        self.min_enc = min_enclosure
        self.amin = min_area_mm2 * self.ppm ** 2
        self.amax = max_area_mm2 * self.ppm ** 2
        self.min_solidity = min_solidity
        self.min_coverage = min_coverage

    def __call__(self, gray_full: np.ndarray) -> dict:
        g = cv2.resize(gray_full, self.size, interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(g, (0, 0), 1.2)
        vals = g[self.inside]
        thr, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        material = (g > thr) & self.inside
        # remove isolated bright speckles / particles floating in the water
        n, lab, st, _ = cv2.connectedComponentsWithStats(material.astype(np.uint8), 8)
        small = np.where(st[:, cv2.CC_STAT_AREA] < max(6, int(0.5 * self.ppm ** 2 * 4)))[0]
        material[np.isin(lab, small[small > 0])] = False
        dark = (g <= thr) & self.inside
        enc = enclosure2d(material, self.inside, self.max_ray)
        cand = dark & (enc >= self.min_enc)
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
        comps = []
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            if a < self.amin or a > self.amax:
                continue
            m = lab == k
            if (m & self.border).any():
                continue
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            hull = cv2.convexHull(c)
            solidity = float(cv2.contourArea(c) / max(cv2.contourArea(hull), 1e-6))
            r = max(2, int(round(2.5 * self.ppm)))          # ~2.5 mm band around the lumen
            ring = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool) & ~m
            coverage = float(material[ring].mean()) if ring.any() else 0.0
            if solidity < self.min_solidity or coverage < self.min_coverage:
                continue
            comps.append({"contour_px": (c + 0.5) / self.s - 0.5, "area_px_q": int(a), "enclosure": float(enc[m].mean()),
                          "contrast": float(g[ring].mean() - g[m].mean()), "solidity": solidity, "wall_coverage": coverage})
        comps.sort(key=lambda d: -d["area_px_q"])
        return {"components": comps[:4], "threshold": float(thr), "_enc": enc, "_material": material}


# ----------------------------------------------------------------------------- temporal persistence
def persistent_tracks(frame: np.ndarray, cx: np.ndarray, cy: np.ndarray, diam: np.ndarray, *, max_gap: int = 12,
                      max_step_mm: float = 6.0, rel_step: float = 0.35, diam_ratio: float = 1.7, min_len: int = 5,
                      min_diam_mm: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Link lumen components across nearby frames (greedy, nearest centroid in image mm) and return
    (track_id per component, keep mask). Speckle gaps appear in isolated frames; a real vessel cross-section
    moves smoothly through the image while the probe slides, so we keep tracks with >= min_len members."""
    n = len(frame)
    tid = -np.ones(n, int)
    order = np.argsort(frame, kind="stable")
    tracks: list[dict] = []          # each: last index, last frame
    for i in order:
        if diam[i] < min_diam_mm:
            continue
        best, bd = None, np.inf
        for k, t in enumerate(tracks):
            j = t["last"]
            gap = frame[i] - frame[j]
            if gap <= 0 or gap > max_gap:
                continue
            d = np.hypot(cx[i] - cx[j], cy[i] - cy[j])
            r = max(diam[i], diam[j]) / max(min(diam[i], diam[j]), 1e-6)
            if d <= max(max_step_mm, rel_step * diam[j]) and r <= diam_ratio and d < bd:
                best, bd = k, d
        if best is None:
            tracks.append({"last": i, "n": 1})
            tid[i] = len(tracks) - 1
        else:
            tracks[best]["last"] = i
            tracks[best]["n"] += 1
            tid[i] = best
        # drop stale tracks from the candidate list cheaply
    count = np.bincount(tid[tid >= 0], minlength=len(tracks))
    keep = (tid >= 0) & (count[np.maximum(tid, 0)] >= min_len)
    return tid, keep
