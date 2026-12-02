"""Save / load intrinsics in a single JSON format used by all later phases."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from ..common.config import Config
from ..common.io import load_json, save_json

PHASE_DIR = "phase1_intrinsics"


def make_result(camera: str, method: str, K: np.ndarray, dist, image_size, **extra) -> dict:
    K = np.asarray(K, float)
    return {
        "camera": camera,
        "method": method,
        "created": datetime.now().isoformat(timespec="seconds"),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "K": K.tolist(),
        "dist": np.asarray(dist, float).ravel().tolist(),
        "convention": "pixel coords of frames as decoded from the file (no display rotation)",
        **extra,
    }


def save(cfg: Config, result: dict, activate: bool = True) -> list[Path]:
    cam, method = result["camera"], result["method"]
    paths = [save_json(cfg.out(PHASE_DIR, f"{cam}__{method}.json"), result)]
    if activate:
        paths.append(save_json(cfg.out(PHASE_DIR, f"{cam}.json"), result))
    return paths


def load(cfg: Config, camera: str, method: str | None = None) -> dict:
    name = f"{camera}__{method}.json" if method else f"{camera}.json"
    p = cfg.out(PHASE_DIR, name, mkdir=False)
    if not p.exists():
        raise SystemExit(f"No intrinsics for '{camera}' ({p}). Run `uv run intrinsics ...` first.")
    return load_json(p)


def load_K_dist(cfg: Config, camera: str) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    r = load(cfg, camera)
    return np.array(r["K"], float), np.array(r["dist"], float), tuple(r["image_size"])


def summary_line(r: dict) -> str:
    rms = r.get("rms_px")
    s = (f"{r['camera']:<12} {r['method']:<15} {r['image_size'][0]}x{r['image_size'][1]}  "
         f"fx={r['fx']:.1f} fy={r['fy']:.1f} cx={r['cx']:.1f} cy={r['cy']:.1f}  "
         f"dist={[round(d, 4) for d in r['dist'][:5]]}")
    if rms is not None:
        s += f"  rms={rms:.3f}px"
    if r.get("fx_std") is not None:
        s += f"  fx_std={r['fx_std']:.1f}"
    if r.get("n_views") is not None:
        s += f"  views={r['n_views']}"
    return s
