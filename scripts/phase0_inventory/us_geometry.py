"""Geometry of the US image on the captured screen (convex probe sector).

From the temporal standard deviation of the screen capture, the live sector is
segmented (static overlays such as text and rulers have ~zero variance).
Then:
  * the two lateral edges are fitted with lines -> their intersection is the
    virtual apex (centre of curvature of the convex array);
  * along rays from the apex, the first/last sector pixel give the radius of
    the transducer face (r_top) and of the maximum depth (r_bottom);
  * pixel size: (r_bottom - r_top) / depth_mm  (depth read from the scanner).
Distances are "scanner millimetres" (c = 1540 m/s); the factor
c_medium / c_scanner (stored as `speed_of_sound_scale`) converts radial
distances to true millimetres in the medium.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..common.config import Config
from ..common.io import save_json
from ..common.streams import Stream
from ..common.video import iter_frames


def temporal_stats(video: Path, max_frames: int = 240, every: int = 10) -> tuple[np.ndarray, np.ndarray]:
    mean = m2 = None
    n = 0
    vmax = None
    for _, _, img in iter_frames(video, gray=True, every=every):
        x = img.astype(np.float32)
        n += 1
        if mean is None:
            mean = np.zeros_like(x)
            m2 = np.zeros_like(x)
            vmax = x.copy()
        d = x - mean
        mean += d / n
        m2 += d * (x - mean)
        np.maximum(vmax, x, out=vmax)
        if n >= max_frames:
            break
    if n < 3:
        raise RuntimeError(f"Not enough frames in {video}")
    return np.sqrt(m2 / (n - 1)), vmax


def sector_mask(std: np.ndarray) -> np.ndarray:
    s8 = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    s8 = cv2.GaussianBlur(s8, (0, 0), 3)
    _, m = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise RuntimeError("Sector not found")
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8) * 255
    # fill holes (dark anechoic regions inside the sector)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    return filled > 0


def fit_sector(mask: np.ndarray, depth_mm: float) -> dict:
    ys = np.where(mask.any(axis=1))[0]
    xl = np.array([np.argmax(mask[y]) for y in ys])
    xr = np.array([mask.shape[1] - 1 - np.argmax(mask[y][::-1]) for y in ys])
    width = xr - xl
    y_top, y_maxw = ys[0], ys[int(np.argmax(width))]
    span = y_maxw - y_top
    sel = (ys > y_top + 0.10 * span) & (ys < y_top + 0.85 * span)
    if sel.sum() < 20:
        raise RuntimeError("Lateral edges too short to fit")

    def _line(xs):
        pts = np.stack([xs[sel], ys[sel]], 1).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        return np.array([x0, y0]), np.array([vx, vy])

    pl, dl = _line(xl)
    pr, dr = _line(xr)
    # intersection pl + a dl = pr + b dr
    A = np.stack([dl, -dr], 1)
    a, _ = np.linalg.solve(A, pr - pl)
    apex = pl + a * dl

    def _angle(d):  # angle from the downward vertical, positive to the right (+x)
        d = d if d[1] > 0 else -d
        return float(np.arctan2(d[0], d[1]))

    th_l, th_r = sorted([_angle(dl), _angle(dr)])
    margin = 0.08 * (th_r - th_l)
    thetas = np.linspace(th_l + margin, th_r - margin, 121)
    H, W = mask.shape
    rmax = float(np.hypot(H, W))
    rs = np.arange(0, rmax, 0.5)
    r_top, r_bot = [], []
    for th in thetas:
        x = apex[0] + rs * np.sin(th)
        y = apex[1] + rs * np.cos(th)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        inside = np.zeros_like(rs, bool)
        inside[ok] = mask[y[ok].astype(int), x[ok].astype(int)]
        idx = np.where(inside)[0]
        if len(idx):
            r_top.append(rs[idx[0]])
            r_bot.append(rs[idx[-1]])
    r_top_px = float(np.median(r_top))
    r_bot_px = float(np.median(r_bot))
    px_per_mm = (r_bot_px - r_top_px) / depth_mm
    return {
        "image_size": [int(W), int(H)],
        "apex_px": apex.tolist(),
        "theta_left_rad": th_l,
        "theta_right_rad": th_r,
        "fov_deg": float(np.degrees(th_r - th_l)),
        "r_top_px": r_top_px,
        "r_bottom_px": r_bot_px,
        "r_top_spread_px": float(np.std(r_top)),
        "r_bottom_spread_px": float(np.std(r_bot)),
        "depth_mm": depth_mm,
        "px_per_mm": float(px_per_mm),
        "mm_per_px": float(1.0 / px_per_mm),
        "probe_radius_mm": float(r_top_px / px_per_mm),
        "bbox_xywh": [int(xl.min()), int(y_top), int(xr.max() - xl.min()), int(ys[-1] - y_top)],
    }


def overlay(vmax: np.ndarray, mask: np.ndarray, g: dict) -> np.ndarray:
    img = cv2.cvtColor(np.clip(vmax, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (0, 255, 255), 1)
    ax, ay = g["apex_px"]
    for th in (g["theta_left_rad"], g["theta_right_rad"]):
        p2 = (int(ax + g["r_bottom_px"] * np.sin(th)), int(ay + g["r_bottom_px"] * np.cos(th)))
        cv2.line(img, (int(ax), int(ay)), p2, (0, 0, 255), 1)
    a0, a1 = np.degrees(-g["theta_right_rad"]) + 90, np.degrees(-g["theta_left_rad"]) + 90
    for r, col in ((g["r_top_px"], (0, 255, 0)), (g["r_bottom_px"], (255, 0, 0))):
        cv2.ellipse(img, (int(ax), int(ay)), (int(r), int(r)), 0, a0, a1, col, 2)
    # 1 cm depth ticks along the central ray
    for k in range(int(g["depth_mm"] // 10) + 1):
        r = g["r_top_px"] + k * 10 * g["px_per_mm"]
        p = (int(ax), int(ay + r))
        cv2.line(img, (p[0] - 8, p[1]), (p[0] + 8, p[1]), (255, 255, 255), 1)
    txt = f"{g['px_per_mm']:.3f} px/mm  probe R={g['probe_radius_mm']:.1f} mm  FOV={g['fov_deg']:.1f} deg"
    cv2.putText(img, txt, (20, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return img


def run(cfg: Config, stream: Stream, session: str) -> dict:
    us = cfg.section("us")
    depth = float(us.get("depth_mm", 160.0))
    std, vmax = temporal_stats(stream.video)
    mask = sector_mask(std)
    g = fit_sector(mask, depth)
    g["speed_of_sound_scale"] = float(us.get("speed_of_sound_medium", 1540.0)) / float(us.get("speed_of_sound_scanner", 1540.0))
    g["video"] = str(stream.video)
    out_dir = cfg.out("phase0_inventory", "us_geometry")
    cv2.imwrite(str(out_dir / f"{session}_mask.png"), mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out_dir / f"{session}_overlay.png"), overlay(vmax, mask, g))
    save_json(out_dir / f"{session}.json", g)
    return g


def load(cfg: Config, session: str) -> tuple[dict, np.ndarray] | None:
    d = cfg.out("phase0_inventory", "us_geometry", mkdir=False)
    j, m = d / f"{session}.json", d / f"{session}_mask.png"
    if not (j.exists() and m.exists()):
        return None
    from ..common.io import load_json

    return load_json(j), cv2.imread(str(m), cv2.IMREAD_GRAYSCALE) > 0
