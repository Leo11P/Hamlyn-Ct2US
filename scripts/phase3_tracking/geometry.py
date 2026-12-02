"""Rigid-transform helpers (4x4 homogeneous matrices, mm)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def to_T(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def to_rt(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()


def inv(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    R = T[:3, :3]
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ T[:3, 3]
    return Ti


def apply(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def quat(T: np.ndarray) -> np.ndarray:
    """(x, y, z, w)"""
    return Rotation.from_matrix(T[:3, :3]).as_quat()


def from_quat(q, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q).as_matrix()
    T[:3, 3] = t
    return T


def robust_mean(Ts: list[np.ndarray], weights=None, rot_thr_deg: float = 10.0, trans_thr_mm: float = 15.0,
                n_iter: int = 3) -> tuple[np.ndarray | None, dict]:
    """Robust average of rigid transforms: weighted chordal rotation mean + weighted
    translation mean, with iterative rejection (> max(thr, 3*MAD) from the estimate)."""
    if not Ts:
        return None, {"n": 0}
    Ts = np.asarray(Ts)
    w = np.ones(len(Ts)) if weights is None else np.asarray(weights, float)
    keep = np.ones(len(Ts), bool)
    T = None
    for _ in range(n_iter):
        if keep.sum() == 0:
            break
        R = Rotation.from_matrix(Ts[keep, :3, :3]).mean(weights=w[keep]).as_matrix()
        t = np.average(Ts[keep, :3, 3], axis=0, weights=w[keep])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        da = np.array([rot_angle_deg(R, Ti[:3, :3]) for Ti in Ts])
        dt = np.linalg.norm(Ts[:, :3, 3] - t, axis=1)
        ma = np.median(da[keep]) + 1e-9
        mt = np.median(dt[keep]) + 1e-9
        new = (da <= max(rot_thr_deg, 3 * 1.4826 * ma)) & (dt <= max(trans_thr_mm, 3 * 1.4826 * mt))
        if (new == keep).all():
            break
        keep = new
    if T is None:
        return None, {"n": int(len(Ts)), "inliers": 0}
    da = np.array([rot_angle_deg(T[:3, :3], Ti[:3, :3]) for Ti in Ts[keep]])
    dt = np.linalg.norm(Ts[keep, :3, 3] - T[:3, 3], axis=1)
    return T, {"n": int(len(Ts)), "inliers": int(keep.sum()), "rot_spread_deg": float(np.median(da)) if len(da) else None,
               "trans_spread_mm": float(np.median(dt)) if len(dt) else None, "weight": float(w[keep].sum())}
