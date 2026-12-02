"""Infer the layout of a ChArUco board from a video (when its specs are unknown).

For every candidate layout (squares_x, squares_y, legacy) compatible with the
number of detected marker ids, and for a grid of marker/square ratios, the
detected marker corners are mapped to the board plane with a homography; the
layout + ratio with the smallest reprojection error (relative to the marker
size) is the board. The absolute square size cannot be recovered from images
(and is irrelevant for intrinsics): give --square-mm when known.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..common.aruco import charuco_detector, detect_markers, make_charuco_board, marker_detector, marker_side_px
from ..common.video import iter_frames, probe


def collect_frames(video: str, dictionary: str, n_samples: int = 40, top: int = 12):
    info = probe(video)
    step = info.duration_s / n_samples
    det = marker_detector(dictionary)
    frames = []
    for _, t, g in iter_frames(video, gray=True, keyframes_only=True, min_dt=step):
        c, ids = detect_markers(det, g)
        if len(ids) >= 4:
            frames.append((t, c, ids, g))
    frames.sort(key=lambda f: -len(f[2]))
    return frames[:top], info


def _layouts(n_markers: int):
    out = []
    for sx in range(3, 40):
        for sy in range(3, 40):
            if (sx * sy) // 2 == n_markers:
                out.append((sx, sy))
    return out


def _layout_error(frames, sx, sy, legacy, ratio, dictionary):
    board = make_charuco_board(sx, sy, 1.0, ratio, dictionary, legacy)
    obj = {int(i): p[:, :2].astype(np.float32) for i, p in zip(board.getIds().ravel(), board.getObjPoints())}
    errs = []
    for _, corners, ids, _ in frames:
        o, im, sides = [], [], []
        for c, i in zip(corners, ids):
            if int(i) in obj:
                o.append(obj[int(i)])
                im.append(c)
                sides.append(marker_side_px(c))
        if len(o) < 4:
            continue
        o = np.concatenate(o)
        im = np.concatenate(im)
        H, _ = cv2.findHomography(o, im, 0)
        if H is None:
            continue
        proj = cv2.perspectiveTransform(o.reshape(-1, 1, 2), H).reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((proj - im) ** 2, axis=1))))
        errs.append(rms / np.median(sides))
    return float(np.median(errs)) if errs else np.inf


def infer(video: str, dictionary: str, n_samples: int = 40, square_mm: float | None = None) -> dict:
    frames, info = collect_frames(video, dictionary, n_samples)
    if not frames:
        raise SystemExit(f"No {dictionary} markers found in {video}")
    all_ids = np.unique(np.concatenate([f[2] for f in frames]))
    n_markers = int(all_ids.max()) + 1
    ratios = np.round(np.arange(0.40, 0.901, 0.01), 3)
    results = []
    for sx, sy in _layouts(n_markers):
        for legacy in (False, True):
            errs = [_layout_error(frames, sx, sy, legacy, r, dictionary) for r in ratios]
            k = int(np.argmin(errs))
            results.append({"squares_x": sx, "squares_y": sy, "legacy": legacy, "ratio": float(ratios[k]), "rel_error": errs[k]})
    results.sort(key=lambda r: r["rel_error"])
    best = results[0]
    # validation: how many chessboard corners the ChArUco detector interpolates
    board = make_charuco_board(best["squares_x"], best["squares_y"], 1.0, best["ratio"], dictionary, best["legacy"])
    cd = charuco_detector(board)
    counts = []
    for _, _, _, g in frames:
        cc, ci, _, _ = cd.detectBoard(g)
        counts.append(0 if ci is None else len(ci))
    max_corners = (best["squares_x"] - 1) * (best["squares_y"] - 1)
    out = {
        "video": video,
        "dictionary": dictionary,
        "n_marker_ids": n_markers,
        "squares_x": best["squares_x"],
        "squares_y": best["squares_y"],
        "legacy": best["legacy"],
        "marker_to_square_ratio": best["ratio"],
        "rel_error": best["rel_error"],
        "charuco_corners_detected_median": float(np.median(counts)),
        "charuco_corners_max": max_corners,
        "candidates": results[:8],
        "frames_used": len(frames),
        "image_size": [info.width, info.height],
    }
    if square_mm:
        out["square_mm"] = float(square_mm)
        out["marker_mm"] = float(square_mm * best["ratio"])
        out["units"] = "mm"
    else:
        out["square_mm"] = 1.0
        out["marker_mm"] = best["ratio"]
        out["units"] = "arbitrary (square = 1): fine for intrinsics, NOT for metric board poses"
    return out
