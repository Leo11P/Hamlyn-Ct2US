"""Guidance widgets for the right column of the US-screen display.

RotationWidget  3D view of the probe now (solid grey, markers coloured) and in the target orientation (green
                ghost), drawn at the same place so that only the rotation is shown. The view is attached to the
                resting plane and follows the probe's heading: screen right = lateral (+x), the camera looks
                along the elevation axis (+z) from 25 deg above the resting plane.
MoveWidget      top view of the probe footprint on the resting plane with up/down (elevation) and left/right
                (lateral) arrows; arrow length ~ distance, green when within tolerance.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..phase6_overlay.display import put
from .probe_model import ProbeRenderer


def _view(elev_deg: float = 30.0, azim_deg: float = 35.0) -> np.ndarray:
    """Camera rotation (rows = camera x right, y down, z into the screen) in the widget frame (right, forward, up):
    the camera stands behind-left of the probe (azimuth from the -forward direction) and looks down by elev_deg."""
    a, e = np.radians(azim_deg), np.radians(elev_deg)
    d = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)])      # viewing direction (into the screen)
    xr = np.cross(d, [0, 0, 1.0])
    xr /= np.linalg.norm(xr)
    yd = np.cross(d, xr)
    return np.array([xr, yd, d])


def widget_frame(R_cur: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Columns: right (lateral projected on the resting plane), forward (elevation projected), up."""
    f = R_cur[:, 2] - (R_cur[:, 2] @ up) * up
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    return np.c_[r, f, up]


class RotationWidget:
    def __init__(self, V, F, part, markers, dirs: dict, size=(460, 300)):
        ext = float(np.ptp(V[:, 1]))                                   # probe length (image-frame y)
        self.rend = ProbeRenderer(V, F, part, markers, size=size, scale=min(1.9, 0.72 * size[1] / max(ext, 1.0)))
        self.size, self.dirs = size, dirs
        self.view = _view()
        self.face_up = float(self.rend.centre[1])                       # face (y = 0) relative to the model centre, "up" positive

    def draw(self, R_cur: np.ndarray | None, R_tgt: np.ndarray | None, up: np.ndarray, mv: dict | None, tol_deg: float,
             held: bool = False) -> np.ndarray:
        W, H = self.size
        img = np.full((H, W, 3), 25, np.uint8)
        if R_cur is None:                                               # no pose yet
            put(img, "ROTATE", (8, 18), 0.5)
            put(img, "no probe tracking yet", (8, 44), 0.6, (0, 165, 255), 2)
            return img
        Wf = widget_frame(R_cur, up)
        # resting plane grid
        for gx in np.linspace(-90, 90, 7):
            for a, b in (((gx, -60), (gx, 60)), ((-90, gx * 0.66), (90, gx * 0.66))):
                P = np.array([[a[0], a[1], self.face_up], [b[0], b[1], self.face_up]])
                q = (P @ self.view.T)
                cv2.line(img, (int(W / 2 + self.rend.scale * q[0, 0]), int(H / 2 + 22 + self.rend.scale * q[0, 1])),
                         (int(W / 2 + self.rend.scale * q[1, 0]), int(H / 2 + 22 + self.rend.scale * q[1, 1])), (55, 55, 55), 1, cv2.LINE_AA)
        Rc = Wf.T @ R_cur
        self.rend.draw(img, Rc, self.view)
        ok = mv is None or mv["rot_total_deg"] <= tol_deg
        if R_tgt is not None and not ok:
            Rt = Wf.T @ R_tgt
            self.rend.draw(img, Rt, self.view, ghost=True, colour=(0, 255, 0), alpha=0.25)
            self._arc(img, Rc, Rt)
        if held:
            put(img, "PROBE", (8, 18), 0.5)
            put(img, "tracking lost: last tracked pose", (8, 44), 0.6, (0, 165, 255), 2)
        else:
            put(img, "ROTATE  grey = now, green = target", (8, 18), 0.5)
        if mv is not None:
            col = (0, 255, 0) if ok else (0, 200, 255)
            put(img, f"{mv['rot_total_deg']:.0f} deg" + ("  OK" if ok else ""), (8, 44), 0.8, col, 2)
            parts = []
            for key, name, ax in (("rot_tilt_deg", "tilt", "z"), ("rot_rotate_deg", "rotate", "x"), ("rot_rock_deg", "rock", "x")):
                v = mv[key]
                if abs(v) >= 3:
                    parts.append(f"{name} {abs(v):.0f}")
            put(img, "  ".join(parts), (8, H - 10), 0.5, (220, 220, 220))
        return img


    def _arc(self, img, Rc, Rt, radius=48.0):
        """Curved arrow around the rotation axis (now -> target), drawn around the handle top."""
        from scipy.spatial.transform import Rotation

        rv = Rotation.from_matrix(Rt @ Rc.T).as_rotvec()
        ang = np.linalg.norm(rv)
        if ang < np.radians(3):
            return
        ax = rv / ang
        top = self.rend._rot(self.rend.top[None], Rc)[0]                       # handle / cable end
        u = np.cross(ax, [0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.cross(ax, [1.0, 0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        t = np.linspace(0, min(ang, np.radians(300)), 30)
        P = top + radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))
        q, _ = self.rend.project(P, self.view)
        q = np.round(q).astype(np.int32)
        cv2.polylines(img, [q[:-1]], False, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.arrowedLine(img, tuple(q[-4]), tuple(q[-1]), (0, 255, 0), 3, cv2.LINE_AA, tipLength=1.0)


class MoveWidget:
    def __init__(self, dirs: dict, size=(460, 190), width_mm=45.0, thick_mm=24.0):
        self.dirs, self.size = dirs, size
        self.w, self.t = width_mm, thick_mm

    def draw(self, mv: dict | None, tol_mm: float, cap_mm: float = 60.0) -> np.ndarray:
        W, H = self.size
        img = np.full((H, W, 3), 25, np.uint8)
        put(img, "MOVE on the resting plane (top view)", (8, 18), 0.5)
        cx, cy = W // 2, H // 2 + 10
        sc = min(2.0, 150.0 / max(self.w, 1.0))
        hw, ht = int(self.w / 2 * sc), int(self.t / 2 * sc)
        cv2.rectangle(img, (cx - hw, cy - ht), (cx + hw, cy + ht), (170, 170, 170), -1)
        cv2.rectangle(img, (cx - hw, cy - ht), (cx + hw, cy + ht), (230, 230, 230), 1)
        # face labels (markers) around the footprint
        lab = lambda k: self.dirs[k].replace("marker ", "M")  # noqa: E731
        cv2.putText(img, lab("+x"), (cx + hw - 26, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(img, lab("-x"), (cx - hw + 3, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(img, lab("+z"), (cx - 11, cy - ht + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(img, lab("-z"), (cx - 11, cy + ht - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
        if mv is None:
            return img
        lat, fwd = mv["move_lateral_mm"], mv["move_elevation_mm"]
        ok = np.hypot(lat, fwd) <= tol_mm
        for val, vec, anchor in ((lat, (1, 0), (hw, 0)), (fwd, (0, -1), (0, ht))):
            if abs(val) < tol_mm:
                continue
            s = np.sign(val)
            n = min(abs(val), cap_mm) / cap_mm
            a = np.array([cx + s * vec[0] * (anchor[0] + 6), cy + s * vec[1] * (anchor[1] + 6)], float)
            room = (W / 2 - hw - 70) if vec[0] else ((cy - ht - 32) if s * vec[1] < 0 else (H - cy - ht - 22))
            L = max(16.0, room) * (0.25 + 0.75 * n)
            b = a + s * np.array(vec, float) * L
            col = (0, 200, 255) if abs(val) < 3 * tol_mm else (0, 90, 255)
            cv2.arrowedLine(img, tuple(a.astype(int)), tuple(b.astype(int)), col, 5, cv2.LINE_AA, tipLength=min(0.4, 18 / L))
            mid = (a + b) / 2
            org = (mid + [-28, -14]) if vec[0] else (mid + [12, 5])
            put(img, f"{abs(val):.0f} mm", tuple(org.astype(int)), 0.6, col, 2)
        if mv.get("lift_mm", 0.0) >= tol_mm:
            put(img, f"and lift the probe {mv['lift_mm']:.0f} mm", (8, H - 10), 0.55, (0, 200, 255))
        elif ok:
            put(img, "position OK", (cx - 55, H - 10), 0.6, (0, 255, 0), 2)
        return img
