"""Per-frame score components and rule-based explanations."""
from __future__ import annotations

import cv2
import numpy as np

from ..phase4_ct_calib import probe_geometry as PG


def clock(xy: np.ndarray, c: np.ndarray) -> int:
    """Clock position of a contour point around the centroid as seen on the screen (12 = towards the probe)."""
    a = np.degrees(np.arctan2(xy[0] - c[0], -(xy[1] - c[1]))) % 360
    h = int(round(a / 30)) % 12
    return 12 if h == 0 else h


def cnr(gray: np.ndarray, geo: dict, lumen_xy: np.ndarray, ring_mm=(1.0, 4.0), erode_mm: float = 0.0) -> float:
    """Contrast-to-noise ratio lumen vs wall ring: |mean_ring - mean_lumen| / sqrt(var_ring + var_lumen)."""
    px = PG.image_mm_to_pixels(np.c_[lumen_xy, np.zeros(len(lumen_xy))], geo)
    ppm = geo["px_per_mm"]
    pad = int((ring_mm[1] + 2) * ppm)
    x0, y0 = np.floor(px.min(0)).astype(int) - pad
    x1, y1 = np.ceil(px.max(0)).astype(int) + pad
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, gray.shape[1] - 1), min(y1, gray.shape[0] - 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return float("nan")
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(px - [x0, y0]).astype(np.int32)], 1)
    dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) / ppm
    din = cv2.distanceTransform(m, cv2.DIST_L2, 5) / ppm
    sub = gray[y0:y1, x0:x1].astype(np.float32)
    lum = sub[(m > 0) & (din >= erode_mm)]
    ring = sub[(m == 0) & (dout >= ring_mm[0]) & (dout <= ring_mm[1])]
    if len(lum) < 20 or len(ring) < 20:
        return float("nan")
    return float(abs(ring.mean() - lum.mean()) / np.sqrt(ring.var() + lum.var() + 1e-6))


def align_to_axis(R: np.ndarray, tangent: np.ndarray) -> tuple[float, float, float]:
    """Tilt / rotate (deg) that make the image normal parallel to the vessel axis, and the obliquity."""
    a = R.T @ tangent
    if a[2] < 0:
        a = -a
    return (float(np.degrees(np.arctan2(-a[1], a[2]))), float(np.degrees(np.arctan2(a[0], a[2]))),
            float(np.degrees(np.arccos(np.clip(a[2], -1, 1)))))


def explain(ctx: dict, dirs: dict, th: dict) -> list[tuple[int, str]]:
    """Rule-based messages (severity 1-3, text). ctx holds the per-frame quantities."""
    msgs = []
    side = lambda v, ax: dirs[("+" if v > 0 else "-") + ax]  # noqa: E731
    if ctx["weight"] < 0.5:
        msgs.append((3, "probe pose interpolated (tracking glitch): feedback unreliable for this frame"))
    if ctx.get("primary") is None:
        msgs.append((3, "no vessel expected in this plane: " + (ctx["guidance"][0] if ctx["guidance"] else "find the vessel")))
        return msgs
    if ctx["plane_angle"] > th["angle_deg"] or ctx["plane_dist"] > th["dist_mm"]:
        g = [s for s in ctx["guidance"] if not s.startswith("on target")]
        if g:
            msgs.append((2, f"to reach the target plane ({ctx['plane_angle']:.0f} deg, {ctx['plane_dist']:.0f} mm away): " + g[0]))
    if ctx["obliquity"] > th["obliquity_deg"]:
        t, r, a = ctx["axis_tilt"], ctx["axis_rotate"], ctx["obliquity"]
        fix = []
        if abs(t) > 5:
            fix.append(f"tilt {abs(t):.0f} deg (beam towards the {side(t, 'z')} side)")
        if abs(r) > 5:
            fix.append(f"rotate {abs(r):.0f} deg ({dirs['+z']} face towards the {side(r, 'x')} side)")
        msgs.append((2, f"the {ctx['primary'].label} shown here is cut obliquely ({a:.0f} deg): an axial caliper reads {100 * (ctx['chord_factor'] - 1):+.0f}%"
                        + (", the long axis " + f"{100 * (1 / np.cos(np.radians(a)) - 1):+.0f}%" if a < 80 else "")
                        + ("; " + " and ".join(fix) if fix else "")))
    for name, cp in ctx["caliper_points"].items():
        if cp["V"] < th["vis"]:
            reason = "beam is tangent to the wall" if cp["theta"] > 60 else "wall crosses the image plane obliquely"
            hint = (f"rock ~{min(25, max(10, cp['theta'] - 50)):.0f} deg (beam towards the {side(cp['rock_sign'], 'x')} side)"
                    if cp["theta"] > 60 else "align the plane with the vessel cross-section")
            msgs.append((2, f"edge at {cp['clock']} o'clock ({name} caliper point) predicted invisible: {reason} "
                            f"(incidence {cp['theta']:.0f} deg); {hint}"))
    if np.isfinite(ctx["cnr"]) and ctx["cnr"] < th["cnr"]:
        msgs.append((1, f"low lumen/wall contrast (CNR {ctx['cnr']:.1f}): raise the gain or move the focus to {ctx['focus_cm']:.1f} cm"))
    if np.isfinite(ctx["edge"]) and ctx["s_edge"] < th["edge"]:
        msgs.append((1, f"soft edges (sharpness {ctx['s_edge']:.0%} of the best frames): focus at {ctx['focus_cm']:.1f} cm or reduce the depth"))
    if not msgs:
        msgs.append((0, f"good image for measurement: freeze and measure (expected diameter {ctx['true_d']:.1f} mm)"))
    msgs.sort(key=lambda m: -m[0])
    return msgs
