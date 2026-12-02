"""Offset estimation by normalised cross-correlation of activity signals."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

FS = 30.0  # common resampling rate [Hz]


def preprocess(t: np.ndarray, x: np.ndarray, highpass_s: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Uniform resampling at FS, log compression, high-pass (moving median), z-score."""
    ok = np.isfinite(x) & np.isfinite(t)
    t, x = t[ok], x[ok]
    if len(t) < 10:
        raise ValueError("signal too short")
    order = np.argsort(t)
    t, x = t[order], x[order]
    tg = np.arange(t[0], t[-1], 1.0 / FS)
    # gaps > 0.5 s are left as NaN
    xg = np.interp(tg, t, x)
    gap = np.diff(t) > 0.5
    if gap.any():
        for a, b in zip(t[:-1][gap], t[1:][gap]):
            xg[(tg > a) & (tg < b)] = np.nan
    med = np.nanmedian(xg)
    y = np.log1p(np.maximum(xg, 0) / (med + 1e-9))
    if highpass_s and highpass_s > 0:
        w = max(3, int(highpass_s * FS) | 1)
        filled = np.where(np.isfinite(y), y, np.nanmedian(y))
        y = y - median_filter(filled, size=w, mode="nearest")
    y = (y - np.nanmean(y)) / (np.nanstd(y) + 1e-12)
    return tg, y


def ncc_offsets(ref: tuple[np.ndarray, np.ndarray], oth: tuple[np.ndarray, np.ndarray], max_lag: float,
                center: float = 0.0, min_overlap_s: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """NCC(o) between ref(t) and other(t - o) for offsets o in center ± max_lag.
    Convention: t_ref = t_other + o."""
    tr, yr = ref
    to, yo = oth
    offs = np.arange(center - max_lag, center + max_lag + 1e-9, 1.0 / FS)
    out = np.full(len(offs), np.nan)
    valid_o = np.isfinite(yo)
    for k, o in enumerate(offs):
        q = tr - o                                   # other-clock times of the ref samples
        inside = (q >= to[0]) & (q <= to[-1]) & np.isfinite(yr)
        if inside.sum() < min_overlap_s * FS:
            continue
        idx = np.clip(np.round((q[inside] - to[0]) * FS).astype(int), 0, len(to) - 1)
        b = yo[idx]
        good = valid_o[idx] & np.isfinite(b)
        a = yr[inside][good]
        b = b[good]
        if len(a) < min_overlap_s * FS:
            continue
        a = a - a.mean()
        b = b - b.mean()
        out[k] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return offs, out


def peak(offs: np.ndarray, c: np.ndarray, exclusion_s: float = 0.5) -> dict:
    if not np.isfinite(c).any():
        return {"offset_s": None, "peak_ncc": None, "peak_ratio": None}
    k = int(np.nanargmax(c))
    o = offs[k]
    if 0 < k < len(c) - 1 and np.isfinite(c[k - 1]) and np.isfinite(c[k + 1]):
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        if den < 0:
            o = offs[k] + 0.5 * (c[k - 1] - c[k + 1]) / den / FS
    far = np.abs(offs - offs[k]) > exclusion_s
    second = np.nanmax(c[far]) if np.isfinite(c[far]).any() else np.nan
    return {"offset_s": float(o), "peak_ncc": float(c[k]), "second_peak_ncc": float(second),
            "peak_ratio": float(second / c[k]) if c[k] > 0 and np.isfinite(second) else None}


def estimate(ref_sig: tuple[np.ndarray, np.ndarray], oth_sig: tuple[np.ndarray, np.ndarray], max_lag: float,
             highpass_s: float = 4.0, center: float = 0.0) -> dict:
    r = preprocess(*ref_sig, highpass_s=highpass_s)
    o = preprocess(*oth_sig, highpass_s=highpass_s)
    offs, c = ncc_offsets(r, o, max_lag, center)
    res = peak(offs, c)
    res["curve"] = {"offset_s": offs, "ncc": c}
    res["_pre"] = (r, o)
    return res
