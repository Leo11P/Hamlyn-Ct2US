"""Support-platform face in the CBCT.

The phantom is held on rods above a large flat box (~38 x 21 cm face). Its face towards the phantom
is a strong, flat interface that the US also sees (the bright "floor" band). We find, for every column
along the voxel axis closest to the plate normal, the uppermost half-maximum crossing of the plate
skin, and fit a plane robustly.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def detect_plate(V: np.ndarray, A: np.ndarray, lumen: np.ndarray | None = None, *, axis: int | None = None,
                 search_mm: float = 40.0, min_rise: float = 400.0) -> dict:
    """V: CBCT volume, A: voxel->mm affine. The plate normal is assumed to be roughly along one voxel axis:
    `axis` (auto: the axis whose mean profile has the sharpest isolated peak) and to point towards the lumen."""
    if axis is None:
        best = None
        for ax in range(3):
            m = V.mean(axis=tuple(k for k in range(3) if k != ax))
            pk = (m - ndi.median_filter(m, 31)).max() / (np.median(m) + 1e-6)
            if best is None or pk > best[0]:
                best = (pk, ax)
        axis = best[1]
    Vt = np.moveaxis(V, axis, 2)
    m = Vt.mean(axis=(0, 1))
    kpk = int(np.argmax(m - ndi.median_filter(m, 31)))
    vox = float(np.linalg.norm(A[:3, axis]))
    half = int(search_mm / vox / 2)
    k0, k1 = max(0, kpk - half), min(Vt.shape[2], kpk + half)
    # side of the phantom (direction of increasing k if the lumen lies at higher k)
    up = 1
    if lumen is not None:
        lk = np.nonzero(np.moveaxis(lumen, axis, 2).any(axis=(0, 1)))[0]
        up = 1 if lk.mean() > kpk else -1
    W = ndi.gaussian_filter1d(Vt[:, :, k0:k1].astype(np.float32), 1.0, axis=2)
    if up < 0:
        W = W[:, :, ::-1]
    mx = W.max(2)
    base = float(np.median(Vt[:, :, min(Vt.shape[2] - 1, kpk + up * 3 * half)]))
    ok = mx > base + min_rise
    above = W > ((mx + base) / 2)[..., None]
    kk = W.shape[2] - 1 - np.argmax(above[:, :, ::-1], axis=2)          # uppermost crossing (towards the phantom)
    ii, jj = np.nonzero(ok & above.any(2))
    kv = kk[ii, jj].astype(float)
    kv = (k0 + kv) if up > 0 else (k1 - 1 - kv)
    X = np.c_[ii, jj, np.ones(len(ii))]
    w = np.ones(len(kv), bool)
    for _ in range(8):
        c, *_ = np.linalg.lstsq(X[w], kv[w], rcond=None)
        r = kv - X @ c
        mad = 1.4826 * np.median(np.abs(r[w]))
        w = np.abs(r) < 3 * mad
    # back to original voxel axes
    nv_t = np.array([-c[0], -c[1], 1.0]) * up                               # normal in transposed voxel axes, towards phantom
    order = [a for a in range(3) if a != axis] + [axis]
    nv = np.zeros(3)
    nv[order] = nv_t
    n_mm = np.linalg.inv(A[:3, :3]).T @ nv
    n_mm /= np.linalg.norm(n_mm)
    ic, jc = np.median(ii[w]), np.median(jj[w])
    pv = np.zeros(3)
    pv[order] = [ic, jc, c[0] * ic + c[1] * jc + c[2]]
    p_mm = A[:3, :3] @ pv + A[:3, 3]
    inl = np.zeros((w.sum(), 3))
    inl[:, order] = np.c_[ii[w], jj[w], kv[w]]
    P = inl @ A[:3, :3].T + A[:3, 3]
    return {"normal_mm": n_mm.tolist(), "point_mm": p_mm.tolist(), "offset_mm": float(n_mm @ p_mm), "voxel_axis": int(axis),
            "inlier_frac": float(w.mean()), "residual_sd_mm": float(r[w].std() * vox),
            "extent_min_mm": P.min(0).tolist(), "extent_max_mm": P.max(0).tolist(), "n_columns": int(len(kv))}
