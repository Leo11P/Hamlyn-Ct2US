"""Probe-marker detection: tuned ArUco + ROI up-sampled re-detection + KLT gap filling.

Per frame:
  1. full-frame detection (frames wider than `detect_max_width` are down-scaled
     for detection, corners are then refined with cornerSubPix at full resolution);
  2. if a marker seen recently is missing, re-detection in a ROI around the last
     probe position, up-sampled so that markers are >= `roi_min_side_px`;
  3. markers still missing but present in the previous frame are propagated with
     pyramidal Lucas-Kanade (forward-backward check, shape checks), at most
     `klt_max_gap` consecutive frames.
Output rows: frame, t_rel, marker id, source (0 det, 1 roi, 2 klt), 4 corners, side.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from tqdm import tqdm

from ..common.aruco import get_dictionary, marker_side_px
from ..common.streams import Stream
from ..common.video import iter_frames

SRC_DET, SRC_ROI, SRC_KLT = 0, 1, 2
SRC_NAMES = {SRC_DET: "det", SRC_ROI: "roi", SRC_KLT: "klt"}


@dataclass
class DetectParams:
    dictionary: str = "DICT_4X4_50"
    ids: tuple = (1, 2, 3, 4)
    detect_max_width: int = 1920
    roi_min_side_px: float = 40.0
    max_upsample: float = 3.0
    roi_memory_frames: int = 15
    klt_max_gap: int = 15
    klt_fb_max_px: float = 1.0
    min_side_px: float = 8.0
    extra: dict = field(default_factory=dict)


def tuned_params() -> cv2.aruco.DetectorParameters:
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin = 3
    p.adaptiveThreshWinSizeMax = 43
    p.adaptiveThreshWinSizeStep = 4
    p.minMarkerPerimeterRate = 0.01
    p.polygonalApproxAccuracyRate = 0.05
    p.minCornerDistanceRate = 0.03
    p.minDistanceToBorder = 2
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 4
    p.cornerRefinementMaxIterations = 50
    p.cornerRefinementMinAccuracy = 0.01
    return p


def _quad_ok(c: np.ndarray, ref: np.ndarray | None, min_side: float) -> bool:
    if not cv2.isContourConvex(c.reshape(-1, 1, 2).astype(np.float32)):
        return False
    sides = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
    if sides.min() < min_side or sides.max() / max(sides.min(), 1e-6) > 2.5:
        return False
    if ref is not None:
        a0 = cv2.contourArea(ref.astype(np.float32))
        a1 = cv2.contourArea(c.astype(np.float32))
        if a0 <= 0 or not (0.7 <= a1 / a0 <= 1.43):
            return False
    return True


class MarkerTracker:
    def __init__(self, params: DetectParams, width: int, height: int):
        self.p = params
        self.det = cv2.aruco.ArucoDetector(get_dictionary(params.dictionary), tuned_params())
        self.ids = set(params.ids)
        self.scale = min(1.0, params.detect_max_width / width)     # detection / KLT working scale
        self.prev_work = None
        self.prev = {}            # id -> corners (full-res) in the previous frame
        self.klt_count = {}
        self.last_seen = {}       # id -> (frame, corners)
        self.crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 0.01)

    def _detect(self, img, scale, offset=(0.0, 0.0)):
        corners, ids, _ = self.det.detectMarkers(img)
        out = {}
        if ids is None:
            return out
        for c, i in zip(corners, ids.ravel()):
            i = int(i)
            if i in self.ids:
                out[i] = c.reshape(4, 2).astype(np.float32) / scale + np.asarray(offset, np.float32)
        return out

    def _refine(self, gray, c):
        side = marker_side_px(c)
        w = int(np.clip(side / 8, 2, 6))
        pts = c.reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(gray, pts, (w, w), (-1, -1), self.crit)
        return pts.reshape(4, 2)

    def step(self, frame_idx: int, gray: np.ndarray) -> dict[int, tuple[np.ndarray, int]]:
        H, W = gray.shape
        work = gray if self.scale == 1.0 else cv2.resize(gray, (int(W * self.scale), int(H * self.scale)), interpolation=cv2.INTER_AREA)
        found = {i: (c, SRC_DET) for i, c in self._detect(work, self.scale).items()}
        if self.scale < 1.0:
            found = {i: (self._refine(gray, c), s) for i, (c, s) in found.items()}
        # ROI re-detection for recently seen but missing markers
        recent = {i for i, (f, _) in self.last_seen.items() if frame_idx - f <= self.p.roi_memory_frames}
        if recent - set(found):
            pts = np.concatenate([self.last_seen[i][1] for i in recent] + [c for c, _ in found.values()])
            side = np.median([marker_side_px(self.last_seen[i][1]) for i in recent])
            x0, y0 = pts.min(0) - 2.5 * side
            x1, y1 = pts.max(0) + 2.5 * side
            x0, y0 = int(max(0, x0)), int(max(0, y0))
            x1, y1 = int(min(W, x1)), int(min(H, y1))
            if x1 - x0 > 16 and y1 - y0 > 16:
                up = float(np.clip(self.p.roi_min_side_px / max(side, 1.0), 1.0, self.p.max_upsample))
                crop = gray[y0:y1, x0:x1]
                if up > 1.0:
                    crop = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
                for i, c in self._detect(crop, up, (x0, y0)).items():
                    if i not in found:
                        found[i] = (c, SRC_ROI)
        # KLT for markers present in the previous frame and still missing
        missing = [i for i in self.prev if i not in found and self.klt_count.get(i, 0) < self.p.klt_max_gap]
        if missing and self.prev_work is not None:
            p0 = np.concatenate([self.prev[i] for i in missing]).reshape(-1, 1, 2).astype(np.float32) * self.scale
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_work, work, p0, None, winSize=(21, 21), maxLevel=3)
            pb, stb, _ = cv2.calcOpticalFlowPyrLK(work, self.prev_work, p1, None, winSize=(21, 21), maxLevel=3)
            fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < self.p.klt_fb_max_px)
            for k, i in enumerate(missing):
                sl = slice(4 * k, 4 * k + 4)
                if ok[sl].all():
                    c = p1[sl].reshape(4, 2) / self.scale
                    if _quad_ok(c, self.prev[i], self.p.min_side_px):
                        found[i] = (c.astype(np.float32), SRC_KLT)
        # bookkeeping
        for i, (c, s) in found.items():
            self.klt_count[i] = self.klt_count.get(i, 0) + 1 if s == SRC_KLT else 0
            if s != SRC_KLT:
                self.last_seen[i] = (frame_idx, c)
        found = {i: v for i, v in found.items() if marker_side_px(v[0]) >= self.p.min_side_px}
        self.prev = {i: c for i, (c, _) in found.items()}
        self.prev_work = work
        return found


def detect_stream(st: Stream, params: DetectParams, t_start: float | None = None, t_end: float | None = None,
                  desc: str = "") -> dict:
    info = st.info
    tr = MarkerTracker(params, info.width, info.height)
    rows_f, rows_t, rows_id, rows_src, rows_c = [], [], [], [], []
    n_frames = 0
    first = last = None
    for i, t, g in tqdm(iter_frames(st.video, gray=True, t_start=t_start, t_end=t_end), total=info.n_frames,
                        desc=desc or st.name, unit="fr"):
        first = i if first is None else first
        last = i
        n_frames += 1
        for mid, (c, s) in tr.step(i, g).items():
            rows_f.append(i)
            rows_t.append(t)
            rows_id.append(mid)
            rows_src.append(s)
            rows_c.append(c)
    corners = np.asarray(rows_c, np.float32).reshape(-1, 4, 2)
    return {
        "frame": np.asarray(rows_f, np.int32), "t_rel": np.asarray(rows_t), "marker_id": np.asarray(rows_id, np.int16),
        "source": np.asarray(rows_src, np.int8), "corners": corners,
        "side_px": np.array([marker_side_px(c) for c in corners]) if len(corners) else np.zeros(0),
        "frame_range": np.array([first if first is not None else 0, last if last is not None else -1]),
        "image_size": np.array([info.width, info.height]),
    }


def merge_parts(parts: list[dict]) -> dict:
    parts = sorted(parts, key=lambda d: int(d["frame_range"][0]))
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("frame", "t_rel", "marker_id", "source", "corners", "side_px")}
    # drop duplicated (frame, id) from overlapping parts
    key = out["frame"].astype(np.int64) * 100 + out["marker_id"]
    _, idx = np.unique(key, return_index=True)
    idx.sort()
    out = {k: v[idx] for k, v in out.items()}
    out["frame_range"] = np.array([parts[0]["frame_range"][0], parts[-1]["frame_range"][1]])
    out["image_size"] = parts[0]["image_size"]
    return out


def summary(d: dict, n_frames_total: int) -> dict:
    frames_any = np.unique(d["frame"])
    s = {"frames_total": int(n_frames_total), "frames_with_marker": int(len(frames_any)),
         "coverage": float(len(frames_any) / max(n_frames_total, 1))}
    for src, name in SRC_NAMES.items():
        s[f"n_{name}"] = int((d["source"] == src).sum())
    s["per_id"] = {int(i): int((d["marker_id"] == i).sum()) for i in np.unique(d["marker_id"])}
    ids_per_frame = {}
    for f, i in zip(d["frame"], d["marker_id"]):
        ids_per_frame.setdefault(int(f), set()).add(int(i))
    pairs = {}
    for ids in ids_per_frame.values():
        ids = sorted(ids)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pairs[f"{ids[a]}-{ids[b]}"] = pairs.get(f"{ids[a]}-{ids[b]}", 0) + 1
    s["covisible_pairs"] = pairs
    s["median_side_px"] = float(np.median(d["side_px"])) if len(d["side_px"]) else None
    return s
