"""ArUco / ChArUco helpers (OpenCV >= 4.7 API)."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

try:  # silence OpenCV board-geometry warnings (e.g. while scanning candidate layouts)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass


def get_dictionary(name: str):
    if not hasattr(cv2.aruco, name):
        raise SystemExit(f"Unknown ArUco dictionary: {name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def detector_params(subpix: bool = True):
    p = cv2.aruco.DetectorParameters()
    if subpix:
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = 5
    return p


def marker_detector(dictionary: str, subpix: bool = True):
    return cv2.aruco.ArucoDetector(get_dictionary(dictionary), detector_params(subpix))


def detect_markers(det, gray: np.ndarray, ids_filter: set[int] | None = None):
    """Return (list of (4,2) float32 corner arrays, int array of ids)."""
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return [], np.zeros(0, int)
    ids = ids.ravel().astype(int)
    out_c, out_i = [], []
    for c, i in zip(corners, ids):
        if ids_filter is None or i in ids_filter:
            out_c.append(c.reshape(4, 2).astype(np.float32))
            out_i.append(i)
    return out_c, np.asarray(out_i, int)


def marker_side_px(c: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)))


def marker_object_points(length: float) -> np.ndarray:
    """Marker corners in the marker frame (OpenCV order: TL, TR, BR, BL), z = 0."""
    h = length / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)


def make_charuco_board(squares_x: int, squares_y: int, square: float, marker: float, dictionary: str, legacy: bool = False):
    board = cv2.aruco.CharucoBoard((int(squares_x), int(squares_y)), float(square), float(marker), get_dictionary(dictionary))
    if legacy:
        board.setLegacyPattern(True)
    return board


def charuco_detector(board, subpix: bool = True):
    cp = cv2.aruco.CharucoParameters()
    try:
        cp.tryRefineMarkers = True
    except Exception:
        pass
    return cv2.aruco.CharucoDetector(board, cp, detector_params(subpix))


def board_from_cfg(cfg: dict[str, Any]):
    return make_charuco_board(cfg["squares_x"], cfg["squares_y"], cfg["square_mm"], cfg["marker_mm"], cfg["dictionary"], cfg.get("legacy", False))
