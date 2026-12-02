"""EXPERIMENTAL — self-calibration of the focal length from single ArUco markers.

VALIDATION (iPhone, ground truth = ChArUco calibration, fx = 3460 px):
  * planar ChArUco markers (~68 px): f = 2160 px  (-37 %)
  * probe markers (~54 px, glued on a curved probe): f = 1570 px  (-55 %)
=> the estimator is strongly biased low (corner-localisation biases that mimic
perspective, plus non-planar markers on the probe). Kept for documentation;
do NOT use it as the active intrinsics.

Used for the RealSense colour camera, whose factory intrinsics were not saved.
Model: principal point at the image centre, square pixels, no distortion ->
a single unknown f. Every marker detection is a view of a known 14 mm square;
for a candidate f, the marker pose is fitted (IPPE + LM) and the residual
reprojection error is what is left. The *profile* of the total robust error
over a grid of f is minimised (ML estimate under this model), and a block
bootstrap over time chunks gives its uncertainty.

WARNING: with ~35 px markers the profile is shallow (corner noise ~0.2 px), so
f is only weakly determined (typically ±5–15 %). Treat the result as a prior to
be refined later (multi-camera joint calibration, CT/US registration).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from tqdm import tqdm

from ..common.aruco import detect_markers, marker_detector, marker_object_points, marker_side_px
from ..common.video import iter_frames, probe


@dataclass
class MView:
    video: str
    frame: int
    marker_id: int
    img: np.ndarray   # (4,2)
    side_px: float


def collect(videos: list[str], dictionary: str, ids: set[int], every: int, min_side: float) -> tuple[list[MView], tuple[int, int]]:
    det = marker_detector(dictionary)
    views, size = [], None
    for v in videos:
        info = probe(v)
        if size is None:
            size = (info.width, info.height)
        elif size != (info.width, info.height):
            raise SystemExit(f"Image size mismatch in {v}")
        n = 0
        for i, _, g in tqdm(iter_frames(v, gray=True, every=every), total=info.n_frames // every,
                            desc=f"markers {str(v).replace(chr(92), '/').split('/')[-1]}", unit="fr"):
            cs, ms = detect_markers(det, g, ids)
            for c, m in zip(cs, ms):
                s = marker_side_px(c)
                if s >= min_side:
                    views.append(MView(v, i, int(m), c, s))
                    n += 1
        print(f"  {v}: {n} marker detections")
    return views, size


def residual_matrix(views: list[MView], size, length: float, fs: np.ndarray) -> np.ndarray:
    """R[i, j] = RMS reprojection error [px] of view i with focal fs[j]."""
    W, H = size
    obj = marker_object_points(length)
    R = np.zeros((len(views), len(fs)))
    for j, f in enumerate(tqdm(fs, desc="focal profile", unit="f")):
        K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
        for i, v in enumerate(views):
            ok, rv, tv = cv2.solvePnP(obj, v.img, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            ok, rv, tv = cv2.solvePnP(obj, v.img, K, None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            pr = cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2)
            R[i, j] = np.sqrt(np.mean(np.sum((pr - v.img) ** 2, axis=1)))
    return R


def _huber(R: np.ndarray, k: float) -> np.ndarray:
    return np.where(R <= k, R ** 2, 2 * k * R - k ** 2)


def _argmin_refined(fs: np.ndarray, score: np.ndarray) -> float:
    j = int(np.argmin(score))
    if 0 < j < len(fs) - 1:  # parabola in log f
        x = np.log(fs[j - 1 : j + 2])
        y = score[j - 1 : j + 2]
        a, b, _ = np.polyfit(x, y, 2)
        if a > 0:
            return float(np.exp(-b / (2 * a)))
    return float(fs[j])


def selfcal(videos: list[str], *, dictionary: str, ids: set[int], length_mm: float, every: int = 2, min_side: float = 14.0,
            f_min_rel: float = 0.3, f_max_rel: float = 2.5, n_grid: int = 80, bootstrap: int = 200, block_s: float = 2.0,
            seed: int = 0) -> dict:
    """See the module docstring: biased, experimental."""
    rng = np.random.default_rng(seed)
    views, size = collect(videos, dictionary, ids, every, min_side)
    if len(views) < 30:
        raise SystemExit(f"Only {len(views)} marker detections: not enough for self-calibration")
    W, H = size
    fs = np.geomspace(f_min_rel * W, f_max_rel * W, n_grid)
    R = residual_matrix(views, size, length_mm, fs)
    k = 2.0 * float(np.median(R))                       # Huber threshold ~ 2x typical residual
    # drop gross outliers (bad detections): views whose best residual is huge
    good = R.min(axis=1) < 5 * np.median(R.min(axis=1)) + 0.5
    Rg = R[good]
    score = _huber(Rg, k).mean(axis=0)
    f_hat = _argmin_refined(fs, score)
    # block bootstrap: views grouped by (video, time chunk) to respect temporal correlation
    gv = [v for v, g in zip(views, good) if g]
    keys = np.array([hash((v.video, v.frame // max(1, int(block_s * 30)))) for v in gv])
    uk, inv = np.unique(keys, return_inverse=True)
    S = np.zeros((len(uk), len(fs)))
    np.add.at(S, inv, _huber(Rg, k))
    counts = np.bincount(inv)
    boots = []
    for _ in range(bootstrap):
        b = rng.integers(0, len(uk), len(uk))
        boots.append(_argmin_refined(fs, S[b].sum(0) / counts[b].sum()))
    boots = np.asarray(boots)
    K = np.array([[f_hat, 0, (W - 1) / 2], [0, f_hat, (H - 1) / 2], [0, 0, 1.0]])
    j = int(np.argmin(np.abs(fs - f_hat)))
    return {
        "K": K, "dist": np.zeros(5), "image_size": size,
        "rms_px": float(np.sqrt(np.mean(Rg[:, j] ** 2))),
        "n_views": int(good.sum()), "n_detections": len(views), "n_views_removed_outliers": int((~good).sum()),
        "fx_std": float(boots.std()),
        "bootstrap": {"n": int(len(boots)), "block_s": block_s, "f_p05_p95": np.percentile(boots, [5, 95]).tolist()},
        "hfov_deg": float(2 * np.degrees(np.arctan(W / 2 / f_hat))),
        "profile": {"f": fs.tolist(), "score": score.tolist(), "median_rms": np.median(Rg, 0).tolist()},
        "marker_ids_used": {int(a): int(b) for a, b in zip(*np.unique([v.marker_id for v in gv], return_counts=True))},
        "model": "pinhole, principal point at image centre, fx = fy, no distortion",
        "options": {"every": every, "min_side_px": min_side, "huber_k_px": k},
        "warning": "weakly constrained by small markers: use as prior, refine later",
    }


def plot_profile(res: dict, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = np.array(res["profile"]["f"])
    s = np.array(res["profile"]["score"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(f, s, "-", color="tab:blue")
    ax.axvline(res["fx"], color="k", lw=1, label=f"f = {res['fx']:.0f} px (HFOV {res['hfov_deg']:.1f}°)")
    lo, hi = res["bootstrap"]["f_p05_p95"]
    ax.axvspan(lo, hi, color="tab:orange", alpha=0.25, label=f"bootstrap 5–95 %: {lo:.0f}–{hi:.0f}")
    ax.set_xlabel("focal length [px]")
    ax.set_ylabel("mean robust reprojection cost [px²]")
    ax.set_title(f"{res['camera']}: focal profile from probe markers ({res['n_views']} views)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
