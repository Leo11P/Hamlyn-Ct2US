"""Import intrinsics from files written by other tools (e.g. scripts/acquisition/realsense_calibrate.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common.io import load_json


def read_file(path: str | Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int] | None, dict]:
    path = Path(path)
    if path.suffix == ".npz":
        d = np.load(path)
        K = d["camera_matrix"]
        dist = d["dist_coeffs"] if "dist_coeffs" in d else np.zeros(5)
        size = tuple(int(x) for x in d["image_size"]) if "image_size" in d else None
        return K, dist.ravel(), size, {"source": str(path)}
    j = load_json(path)
    if "K" in j or "camera_matrix" in j:
        K = np.array(j.get("K", j.get("camera_matrix")), float)
    else:
        K = np.array([[j["fx"], 0, j["cx"]], [0, j["fy"], j["cy"]], [0, 0, 1]], float)
    dist = np.array(j.get("dist", j.get("dist_coeffs", j.get("coeffs", [0, 0, 0, 0, 0]))), float).ravel()
    size = None
    for k in ("image_size", "size", "resolution"):
        if k in j:
            size = tuple(int(x) for x in j[k])
    if size is None and "width" in j and "height" in j:
        size = (int(j["width"]), int(j["height"]))
    return K, dist, size, {"source": str(path)}
