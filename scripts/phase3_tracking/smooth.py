"""Temporal processing of raw probe poses: outlier rejection, gap segmentation,
weighted local-linear kernel smoothing (translation + rotation in the tangent
space of a local reference), resampling at arbitrary query times (US frames)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .probe_pose import F_AMBIG, F_HIGH_REPROJ, F_JUMP, F_KLT, F_MULTI, F_OUTLIER, F_SMALL, F_UNTRACKED


def base_weight(flags: np.ndarray) -> np.ndarray:
    w = np.ones(len(flags))
    w[(flags & F_KLT) > 0] *= 0.5
    w[(flags & F_MULTI) > 0] *= 2.0
    w[(flags & F_SMALL) > 0] *= 0.5
    w[(flags & F_AMBIG) > 0] *= 0.3
    return w


def usable(flags: np.ndarray) -> np.ndarray:
    return ((flags & F_UNTRACKED) == 0) & ((flags & F_HIGH_REPROJ) == 0)


def reject_outliers(t: np.ndarray, T: np.ndarray, flags: np.ndarray, window_s: float = 0.25,
                    trans_min_mm: float = 4.0, rot_min_deg: float = 4.0) -> np.ndarray:
    """Hampel-like test against the local median (translation) / local mean rotation."""
    flags = flags.copy()
    ok = np.where(usable(flags))[0]
    if len(ok) < 5:
        return flags
    tt = t[ok]
    pos = T[ok, :3, 3]
    rots = Rotation.from_matrix(T[ok, :3, :3])
    dev_t = np.zeros(len(ok))
    dev_r = np.zeros(len(ok))
    for k in range(len(ok)):
        nb = np.where(np.abs(tt - tt[k]) <= window_s)[0]
        nb = nb[nb != k]
        if len(nb) < 3:
            dev_t[k] = dev_r[k] = np.nan
            continue
        dev_t[k] = np.linalg.norm(pos[k] - np.median(pos[nb], axis=0))
        Rm = rots[nb].mean()
        dev_r[k] = np.degrees((rots[k] * Rm.inv()).magnitude())
    mt = np.nanmedian(dev_t)
    mr = np.nanmedian(dev_r)
    bad = (dev_t > max(trans_min_mm, 4 * 1.4826 * mt)) | (dev_r > max(rot_min_deg, 4 * 1.4826 * mr))
    flags[ok[bad]] |= F_OUTLIER
    return flags


def segments(t: np.ndarray, max_gap_s: float) -> list[np.ndarray]:
    if len(t) == 0:
        return []
    cut = np.where(np.diff(t) > max_gap_s)[0]
    return np.split(np.arange(len(t)), cut + 1)


def kernel_smooth(t_obs: np.ndarray, T_obs: np.ndarray, w_obs: np.ndarray, t_query: np.ndarray, *, sigma_s: float,
                  max_gap_s: float, min_support: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local-linear weighted regression. Returns (T_query, valid, dt_nearest)."""
    nq = len(t_query)
    Tq = np.full((nq, 4, 4), np.nan)
    valid = np.zeros(nq, bool)
    dtn = np.full(nq, np.nan)
    if len(t_obs) == 0:
        return Tq, valid, dtn
    segs = segments(t_obs, max_gap_s)
    seg_of = np.empty(len(t_obs), int)
    for s, idx in enumerate(segs):
        seg_of[idx] = s
    rots = Rotation.from_matrix(T_obs[:, :3, :3])
    for q, tq in enumerate(t_query):
        j = int(np.argmin(np.abs(t_obs - tq)))
        dtn[q] = t_obs[j] - tq
        idx = segs[seg_of[j]]
        if tq < t_obs[idx[0]] - max_gap_s / 2 or tq > t_obs[idx[-1]] + max_gap_s / 2:
            continue
        sel = idx[np.abs(t_obs[idx] - tq) <= 3 * sigma_s]
        if len(sel) == 0:
            continue
        k = w_obs[sel] * np.exp(-0.5 * ((t_obs[sel] - tq) / sigma_s) ** 2)
        if k.sum() <= 0 or (k.sum() / max(k.max(), 1e-12)) < min_support:
            continue
        R_ref = rots[j]
        rv = (rots[sel] * R_ref.inv()).as_rotvec()
        X = np.stack([np.ones(len(sel)), t_obs[sel] - tq], 1)
        Y = np.concatenate([T_obs[sel, :3, 3], rv], 1)
        Wm = X.T * k
        A = Wm @ X
        if np.linalg.cond(A) > 1e8:  # degenerate (single time): local constant
            beta0 = (k[:, None] * Y).sum(0) / k.sum()
        else:
            beta0 = np.linalg.solve(A, Wm @ Y)[0]
        T = np.eye(4)
        T[:3, :3] = (Rotation.from_rotvec(beta0[3:]) * R_ref).as_matrix()
        T[:3, 3] = beta0[:3]
        Tq[q] = T
        valid[q] = True
    return Tq, valid, dtn


def process(raw: dict, *, sigma_s: float = 0.06, max_gap_s: float = 0.25, outlier_window_s: float = 0.25) -> dict:
    t = raw["t_ref"]
    flags = reject_outliers(t, raw["T"], raw["flags"], outlier_window_s)
    good = usable(flags) & ((flags & F_OUTLIER) == 0)
    idx = np.where(good)[0]
    Ts, valid, dtn = kernel_smooth(t[idx], raw["T"][idx], base_weight(flags[idx]), t, sigma_s=sigma_s, max_gap_s=max_gap_s)
    # a smoothed pose far from its raw pose marks a jump the smoother could not follow
    for f in idx:
        if valid[f]:
            d = np.linalg.norm(Ts[f, :3, 3] - raw["T"][f, :3, 3])
            if d > 10.0:
                flags[f] |= F_JUMP
    return {"flags": flags, "good_raw": good, "T_smooth": Ts, "valid_smooth": valid, "dt_nearest_obs": dtn,
            "_obs": (t[idx], raw["T"][idx], base_weight(flags[idx]))}


def resample(proc: dict, t_query: np.ndarray, *, sigma_s: float = 0.06, max_gap_s: float = 0.25):
    t_obs, T_obs, w = proc["_obs"]
    return kernel_smooth(t_obs, T_obs, w, t_query, sigma_s=sigma_s, max_gap_s=max_gap_s)
