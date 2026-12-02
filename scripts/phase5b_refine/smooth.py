"""Robust temporal smoothing of a pose track (outlier-rejecting local-linear regression on SE(3)).

For every frame k the neighbours within the kernel are expressed relative to frame k (rotation as
log map of R_k^T R_j, translation as t_j - t_k), a weighted local-linear fit in time is evaluated at
t_k, and the result is mapped back. Weights = Gaussian kernel x Tukey biweight on the residual of the
previous pass, so single-frame glitches (marker flips, bad PnP, camera dropouts) are rejected instead of
being smeared into their neighbours.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _local_linear(dt: np.ndarray, Y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted LS fit Y ~ a + b dt, returns a (value at dt = 0)."""
    sw = w.sum()
    if sw <= 0:
        return np.zeros(Y.shape[1])
    m = (w @ dt) / sw
    v = (w @ (dt - m) ** 2) / sw
    ym = (w @ Y) / sw
    if v < 1e-9:
        return ym
    b = (w * (dt - m)) @ (Y - ym) / (sw * v)
    return ym - b * m


def robust_smooth(t: np.ndarray, T: np.ndarray, h: float, *, rot_scale_mm_per_deg: float = 1.5, n_iter: int = 3,
                  c_biweight: float = 4.685) -> tuple[np.ndarray, np.ndarray]:
    """t (K,), T (K,4,4) -> (smoothed poses, final robust weight per frame in [0,1])."""
    K = len(t)
    if h <= 0 or K < 3:
        return T.copy(), np.ones(K)
    R = Rotation.from_matrix(T[:, :3, :3])
    tr = T[:, :3, 3]
    rw = np.ones(K)                                   # robustness weights
    out = T.copy()
    for it in range(n_iter + 1):
        for k in range(K):
            dt = t - t[k]
            s = np.abs(dt) < 3 * h
            j = np.flatnonzero(s)
            w = np.exp(-0.5 * (dt[j] / h) ** 2) * rw[j]
            rot = (R[k].inv() * R[j]).as_rotvec()
            a = _local_linear(dt[j], np.c_[rot, tr[j] - tr[k]], w)
            out[k, :3, :3] = (R[k] * Rotation.from_rotvec(a[:3])).as_matrix()
            out[k, :3, 3] = tr[k] + a[3:]
        if it == n_iter:
            break
        e_t = np.linalg.norm(out[:, :3, 3] - tr, axis=1)
        e_r = np.degrees((Rotation.from_matrix(out[:, :3, :3]).inv() * R).magnitude())
        e = e_t + rot_scale_mm_per_deg * e_r
        s = 1.4826 * np.median(e) + 1e-6
        u = e / (c_biweight * s)
        rw = np.where(u < 1, (1 - u ** 2) ** 2, 0.0)
    return out, rw
