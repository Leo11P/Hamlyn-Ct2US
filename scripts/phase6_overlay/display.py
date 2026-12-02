"""US-screen style composition used by the replay videos of phases 6-10.

Canvas 1920 x 1080:
  left   the captured US machine screen (crop x 240-1680) with the expected CT contours and labels
  right  480-px column: CT reslice in the same fan geometry, top view of the phantom with the probe
         footprint and the target plane, and a text area filled by the later phases
"""
from __future__ import annotations

import cv2
import numpy as np

from ..common.io import load_json
from ..phase4_ct_calib import probe_geometry as PG

COLORS = {"main vessel": (0, 255, 0), "trifurcation": (0, 190, 255), "trifurcation branch 1": (255, 255, 0),
          "trifurcation branch 2": (255, 120, 255), "side branch": (255, 200, 120), "wall": (120, 200, 120)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def wrap(text: str, scale: float, width_px: int) -> list[str]:
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if cv2.getTextSize(t, FONT, scale, 1)[0][0] > width_px and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    return lines + ([cur] if cur else [])


def dashed_polyline(img, pts, color, thick=1, dash=10, closed=True):
    P = np.vstack([pts, pts[:1]]) if closed else pts
    acc, on = 0.0, True
    for a, b in zip(P[:-1], P[1:]):
        d = float(np.hypot(*(b - a)))
        if on:
            cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, thick, cv2.LINE_AA)
        acc += d
        if acc > dash:
            acc, on = 0.0, not on


class Screen:
    W, H = 1920, 1080
    X0, X1 = 240, 1680            # crop of the captured machine screen
    COL = 1440                    # right column x

    def __init__(self, scene):
        self.s = scene
        g = scene.geo
        self.sector_mask = scene.mask[:, self.X0:self.X1] > 0
        # CT inset: sample the sector bbox at 1/3 resolution in screen pixels -> image mm
        bx, by, bw, bh = g["bbox_xywh"]
        step = 3
        u = np.arange(bx, bx + bw, step) + 0.5
        v = np.arange(by, by + bh, step) + 0.5
        U, Vv = np.meshgrid(u, v)
        mm = PG.pixels_to_image_mm(np.stack([U.ravel(), Vv.ravel()], 1), g)
        self.inset_X, self.inset_Y = mm[:, 0].reshape(U.shape), mm[:, 1].reshape(U.shape)
        self.inset_in = scene.sector.inside(self.inset_X, self.inset_Y)
        self.inset_bbox = (bx, by, bw, bh)
        self.inset_w = 460
        self.inset_h = int(self.inset_w * bh / bw)
        self._minimap_init()

    # -------------------------------------------------------------- coordinate helpers
    def mm_to_screen(self, xy: np.ndarray) -> np.ndarray:
        px = PG.image_mm_to_pixels(np.c_[xy, np.zeros(len(xy))], self.s.geo)
        return px - [self.X0, 0]

    def mm_to_inset(self, xy: np.ndarray) -> np.ndarray:
        px = PG.image_mm_to_pixels(np.c_[xy, np.zeros(len(xy))], self.s.geo)
        bx, by, bw, bh = self.inset_bbox
        return np.c_[(px[:, 0] - bx) * self.inset_w / bw, (px[:, 1] - by) * self.inset_h / bh]

    # -------------------------------------------------------------- top-view minimap
    def _minimap_init(self):
        s = self.s
        try:
            pl = load_json(s.cfg.out("phase5_registration", "ct_plate.json", mkdir=False))
            n = np.array(pl["normal_mm"])
        except FileNotFoundError:
            n = np.array([0.0, 1.0, 0.0])
        n /= np.linalg.norm(n)
        from ..phase4_ct_calib import ct_io

        P = ct_io.vox2mm(s.A, np.argwhere(s.lumen[::2, ::2, ::2]) * 2)
        Q = P - P.mean(0)
        Q -= np.outer(Q @ n, n)
        e1 = np.linalg.svd(Q[:: max(1, len(Q) // 20000)], full_matrices=False)[2][0]
        e2 = np.cross(n, e1)
        self.mm_c, self.mm_e1, self.mm_e2, self.mm_n = P.mean(0), e1, e2, n
        uv = np.c_[(P - self.mm_c) @ e1, (P - self.mm_c) @ e2]
        lo, hi = uv.min(0) - 25, uv.max(0) + 25
        self.mm_size = (460, 300)
        sc = min((self.mm_size[0] - 10) / (hi[0] - lo[0]), (self.mm_size[1] - 30) / (hi[1] - lo[1]))
        self.mm_lo, self.mm_sc = lo, sc
        base = np.zeros((self.mm_size[1], self.mm_size[0], 3), np.uint8)
        q = self._uv_to_px(uv).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < self.mm_size[0]) & (q[:, 1] >= 0) & (q[:, 1] < self.mm_size[1])
        base[q[ok, 1], q[ok, 0]] = (110, 110, 110)
        base = cv2.dilate(base, np.ones((3, 3), np.uint8))
        tp = s.targets.get("measurement_plane")
        if tp:
            p, nt = np.array(tp["point_mm"]), np.array(tp["normal"])
            d = np.cross(n, nt)
            d /= np.linalg.norm(d) + 1e-12
            seg = np.array([p - 35 * d, p + 35 * d])
            a = self._ct_to_px(seg).astype(int)
            cv2.line(base, tuple(a[0]), tuple(a[1]), (255, 0, 255), 2, cv2.LINE_AA)
            put(base, "target", tuple(a[1] + [4, 0]), 0.45, (255, 0, 255))
        if s.tri_centre is not None:
            c = self._ct_to_px(s.tri_centre[None])[0].astype(int)
            cv2.circle(base, tuple(c), 6, (0, 190, 255), 1, cv2.LINE_AA)
        self.mm_base = base

    def _uv_to_px(self, uv):
        return np.c_[5 + (uv[:, 0] - self.mm_lo[0]) * self.mm_sc, 25 + (uv[:, 1] - self.mm_lo[1]) * self.mm_sc]

    def _ct_to_px(self, P):
        return self._uv_to_px(np.c_[(P - self.mm_c) @ self.mm_e1, (P - self.mm_c) @ self.mm_e2])

    def minimap(self, k):
        img = self.mm_base.copy()
        if k is not None:
            outline = self.s.sector.outline(30)
            P = self.s.to_ct(k, outline)
            q = self._ct_to_px(P).astype(np.int32)
            cv2.polylines(img, [q], True, (0, 255, 255), 1, cv2.LINE_AA)
            o = self._ct_to_px(self.s.T[k][:3, 3][None])[0].astype(int)
            cv2.circle(img, tuple(o), 4, (0, 255, 255), -1)
        put(img, "top view (CT)", (8, 18), 0.5)
        return img

    # -------------------------------------------------------------- CT inset
    def ct_inset(self, k, contours):
        if self.s.cbct is None:
            self.s.load_cbct()
        sl = self.s.reslice(k, self.inset_X, self.inset_Y)
        sl[~self.inset_in] = 0
        img = cv2.cvtColor(cv2.resize(sl, (self.inset_w, self.inset_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
        for c in contours:
            if c.kind != "lumen":
                continue
            q = self.mm_to_inset(c.xy).astype(np.int32)
            cv2.polylines(img, [q], c.closed, COLORS.get(c.label, (0, 255, 0)), 1, cv2.LINE_AA)
        put(img, "CT reslice (registered)", (8, 18), 0.5)
        return img

    # -------------------------------------------------------------- main overlay
    def overlay_contours(self, img, contours, *, point_colors: dict | None = None, labels=True, thick=2):
        layer = np.zeros_like(img)
        texts = []
        for ci, c in enumerate(contours):
            q = self.mm_to_screen(c.xy)
            col = COLORS.get(c.label, (0, 255, 0))
            if c.kind == "wall":
                dashed_polyline(layer, q, col, 1, closed=c.closed)
                continue
            if point_colors is not None and ci in point_colors:
                pc = point_colors[ci]
                for j in range(len(q) - (0 if c.closed else 1)):
                    a, b = q[j], q[(j + 1) % len(q)]
                    cv2.line(layer, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), tuple(int(v) for v in pc[j]), thick + 1, cv2.LINE_AA)
            else:
                cv2.polylines(layer, [np.round(q).astype(np.int32)], c.closed, col, thick, cv2.LINE_AA)
            if labels and c.inside.any():
                qi = q[c.inside]
                j = int(np.argmin(qi[:, 1]))
                txt = c.label + (f"  CT {c.eq_diameter_mm:.1f} mm" if c.closed and c.inside.all() else "")
                texts.append((txt, (int(qi[j, 0]) + 12, max(20, int(qi[j, 1]) - 10)), col))
        m = self.sector_mask
        img[m] = np.where(layer[m].any(1, keepdims=True), layer[m], img[m])
        for txt, org, col in texts:
            put(img, txt, org, 0.75, col, 2)
        return img

    def compose(self, gray_full: np.ndarray, k: int | None, contours, *, point_colors=None, lines: list | None = None,
                extra=None, panels: list | None = None) -> np.ndarray:
        canvas = np.zeros((self.H, self.W, 3), np.uint8)
        scr = cv2.cvtColor(gray_full[:, self.X0:self.X1], cv2.COLOR_GRAY2BGR)
        if k is not None:
            scr = self.overlay_contours(scr, contours, point_colors=point_colors)
        else:
            put(scr, "no probe pose for this frame", (40, 1040), 0.8, (0, 0, 255), 2)
        if extra is not None:
            extra(scr)
        canvas[:, :self.COL] = scr
        x = self.COL + 10
        y = 10
        if k is not None:
            ins = self.ct_inset(k, contours)
            canvas[y:y + ins.shape[0], x:x + ins.shape[1]] = ins
        y += self.inset_h + 10
        for pnl in (panels if panels else [self.minimap(k)]):
            canvas[y:y + pnl.shape[0], x:x + pnl.shape[1]] = pnl
            y += pnl.shape[0] + 8
        y += 16
        for item in (lines or []):
            item = (item,) if isinstance(item, str) else tuple(item)
            txt = item[0]
            col = item[1] if len(item) > 1 else (255, 255, 255)
            sc = item[2] if len(item) > 2 else 0.6
            for j, ln in enumerate(wrap(txt, sc, 455)):
                put(canvas, ("   " if j else "") + ln, (x, y), sc, col)
                y += int(28 * sc / 0.6)
            if y > self.H - 10:
                break
        return canvas
