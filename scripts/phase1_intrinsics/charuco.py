"""ChArUco video calibration (one or more videos, possibly different boards)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from tqdm import tqdm

from ..common.aruco import board_from_cfg, charuco_detector
from ..common.video import iter_frames, probe

MODELS = {
    "standard": 0,                                   # k1 k2 p1 p2 k3
    "k3-fixed": cv2.CALIB_FIX_K3,                    # k1 k2 p1 p2
    "radial": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    "rational": cv2.CALIB_RATIONAL_MODEL,            # k1..k6 p1 p2
}


@dataclass
class View:
    video: str
    t: float
    obj: np.ndarray   # (N,3)
    img: np.ndarray   # (N,2)


def detect_views(video: str, board_cfg: dict, step_s: float, min_corners: int, max_frames: int | None,
                 keyframes: bool = True) -> tuple[list[View], tuple[int, int]]:
    info = probe(video)
    board = board_from_cfg(board_cfg)
    det = charuco_detector(board)
    views = []
    total = int(info.duration_s / step_s)
    # keyframes: decode I-frames only (~1.2 fps on iPhone, >10x faster, best image quality);
    # otherwise decode everything and keep one frame every step_s seconds
    for k, (_, t, g) in enumerate(tqdm(iter_frames(video, gray=True, keyframes_only=keyframes, min_dt=step_s), total=total,
                                       desc=f"charuco {board_cfg['name']}", unit="fr")):
        if max_frames and k >= max_frames:
            break
        cc, ci, _, _ = det.detectBoard(g)
        if ci is None or len(ci) < min_corners:
            continue
        obj, img = board.matchImagePoints(cc, ci)
        if obj is None or len(obj) < min_corners:
            continue
        obj = obj.reshape(-1, 3).astype(np.float32)
        img = img.reshape(-1, 2).astype(np.float32)
        # reject (near) collinear sets
        if np.linalg.matrix_rank(obj[:, :2] - obj[:, :2].mean(0), tol=1e-6) < 2:
            continue
        views.append(View(video=video, t=t, obj=obj, img=img))
    return views, (info.width, info.height)


def _calibrate(views: list[View], size, flags):
    rms, K, dist, rvecs, tvecs, _, _, per_view = cv2.calibrateCameraExtended(
        [v.obj for v in views], [v.img for v in views], size, None, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-9))
    return rms, K, dist, rvecs, tvecs, per_view.ravel()


def _select_diverse(views: list[View], size, max_views: int, flags) -> list[View]:
    """Farthest-point sampling on (image position, scale, board orientation)."""
    if len(views) <= max_views:
        return views
    idx0 = np.linspace(0, len(views) - 1, min(40, len(views))).astype(int)
    _, K, dist, _, _, _ = _calibrate([views[i] for i in idx0], size, flags)
    W, H = size
    feats = []
    for v in views:
        ok, rvec, _ = cv2.solvePnP(v.obj, v.img, K, dist)
        R = cv2.Rodrigues(rvec)[0] if ok else np.eye(3)
        n = R[:, 2]
        c = v.img.mean(0)
        scale = np.sqrt(cv2.contourArea(cv2.convexHull(v.img)) / (W * H))
        feats.append([c[0] / W, c[1] / H, 2 * scale, n[0], n[1]])
    F = np.asarray(feats)
    chosen = [int(np.argmax(F[:, 2]))]
    d = np.linalg.norm(F - F[chosen[0]], axis=1)
    while len(chosen) < max_views:
        k = int(np.argmax(d))
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(F - F[k], axis=1))
    return [views[i] for i in sorted(chosen)]


def calibrate(items: list[tuple[str, dict]], *, step_s: float = 0.2, min_corners: int = 10, max_views: int = 80,
              model: str = "radial", max_frames: int | None = None, keyframes: bool = True) -> dict:
    flags = MODELS[model]
    views, size = [], None
    per_video = {}
    for video, board_cfg in items:
        v, s = detect_views(video, board_cfg, step_s, min_corners, max_frames, keyframes)
        if size is not None and s != size:
            raise SystemExit(f"Image size mismatch: {video} is {s}, previous videos {size}")
        size = s
        per_video[video] = {"board": board_cfg["name"], "views_detected": len(v)}
        views += v
    if len(views) < 8:
        raise SystemExit(f"Only {len(views)} usable views: cannot calibrate")
    sel = _select_diverse(views, size, max_views, flags)
    rms, K, dist, rvecs, tvecs, pv = _calibrate(sel, size, flags)
    removed = 0
    for _ in range(3):
        thr = max(3.0 * np.median(pv), 1.0)
        keep = pv <= thr
        if keep.all():
            break
        removed += int((~keep).sum())
        sel = [v for v, k in zip(sel, keep) if k]
        rms, K, dist, rvecs, tvecs, pv = _calibrate(sel, size, flags)
    for v in sel:
        per_video[v.video]["views_used"] = per_video[v.video].get("views_used", 0) + 1
    cov = coverage_fraction(sel, size)
    if cov < 0.5:
        print(f"[warn] corners cover only {cov:.0%} of the image (8x6 grid): distortion is extrapolated near the "
              f"borders: keep a low-order model (radial / k3-fixed) and, if possible, add videos with the board near the edges.")
    return {
        "coverage_fraction": cov,
        "K": K, "dist": dist.ravel(), "image_size": size, "rms_px": float(rms),
        "n_views": len(sel), "n_views_detected": len(views), "n_views_removed_outliers": removed,
        "per_view_rms_px": {"median": float(np.median(pv)), "max": float(pv.max())},
        "model": model, "per_video": per_video, "_views": sel,
    }


def coverage_fraction(views: list[View], size, nx: int = 8, ny: int = 6) -> float:
    W, H = size
    occ = np.zeros((ny, nx), bool)
    for v in views:
        ix = np.clip((v.img[:, 0] / W * nx).astype(int), 0, nx - 1)
        iy = np.clip((v.img[:, 1] / H * ny).astype(int), 0, ny - 1)
        occ[iy, ix] = True
    return float(occ.mean())


def coverage_image(views: list[View], size, K, dist, width: int = 1280) -> np.ndarray:
    W, H = size
    s = width / W
    img = np.full((int(H * s), width, 3), 255, np.uint8)
    for v in views:
        for p in v.img:
            cv2.circle(img, (int(p[0] * s), int(p[1] * s)), 2, (200, 80, 0), -1)
    # distortion field: arrows from distorted to undistorted positions on a grid
    xs, ys = np.meshgrid(np.linspace(0, W - 1, 17), np.linspace(0, H - 1, 10))
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, dist, P=K).reshape(-1, 2)
    for p, q in zip(pts.reshape(-1, 2), und):
        cv2.arrowedLine(img, (int(p[0] * s), int(p[1] * s)), (int(q[0] * s), int(q[1] * s)), (0, 0, 255), 1, tipLength=0.3)
    cv2.putText(img, "corners used (blue), distortion displacement (red)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return img
