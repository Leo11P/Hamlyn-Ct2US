"""Joint per-frame pose refinement against the CT.

Model, for every posed US frame k:
    T_ct<-image,k = G . T0_k . se3(delta_k)
  T0_k     = phase-5 registration x phase-3/4 tracked pose (T_ct<-world . T_world<-image,k)
  delta_k  = small correction in the *image* frame (rotation about the transducer face centre,
             translation along lateral / depth / elevation) - absorbs tracking jitter / dropouts
  G        = one global correction (about the data centroid, CT frame), unpenalised

Residuals (all in sigma units, robust soft-L1 with f_scale = 1):
  lumen  distance of US lumen-boundary points to the CT lumen surface / sigma_lumen
  floor  distance of US platform points to the CT plate plane / sigma_floor
  prior  delta_k / sigma_abs  - quadratic, NOT robust (corrections are small)
  smooth (delta_k - delta_{k-1}) / (sigma_rw sqrt(dt))   (random walk in time; soft-L1 lets real
         tracking glitches through as steps)
Frames without observations are carried by the smoothness term (interpolation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


@dataclass
class Sigmas:
    lumen_mm: float = 1.5
    floor_mm: float = 2.0
    abs_deg: float = 4.0
    abs_mm: float = 8.0
    rw_deg: float = 15.0     # per sqrt(second)
    rw_mm: float = 30.0      # per sqrt(second)

    def scaled(self, prior: float = 1.0, rw: float = 1.0) -> "Sigmas":
        return Sigmas(self.lumen_mm, self.floor_mm, self.abs_deg * prior, self.abs_mm * prior, self.rw_deg * rw, self.rw_mm * rw)


def _quadratic(r: np.ndarray) -> np.ndarray:
    """Pre-transform so that soft-L1 (f_scale=1) applied to the output gives the plain quadratic r^2:
    2(sqrt(1+q^2)-1) = r^2  <=>  q = sign(r) sqrt((1+r^2/2)^2-1). Used for the size prior, which must not be robust."""
    return np.sign(r) * np.sqrt((1 + 0.5 * r * r) ** 2 - 1)


def _subsample(idx: np.ndarray, per_frame: int, rng) -> np.ndarray:
    keep = []
    for k in np.unique(idx):
        j = np.flatnonzero(idx == k)
        keep.append(j if len(j) <= per_frame else np.sort(rng.choice(j, per_frame, replace=False)))
    return np.concatenate(keep) if keep else np.zeros(0, int)


class PoseRefiner:
    def __init__(self, frames: np.ndarray, t: np.ndarray, T0: np.ndarray, dist, plane,
                 lumen_img: np.ndarray, lumen_frame: np.ndarray, floor_img: np.ndarray, floor_frame: np.ndarray,
                 sig: Sigmas = Sigmas(), lumen_per_frame: int = 60, floor_per_frame: int = 30, seed: int = 0):
        self.frames, self.t, self.T0 = np.asarray(frames), np.asarray(t, float), np.asarray(T0, float)
        self.K = len(frames)
        self.dist, self.plane, self.sig = dist, plane, sig
        pos = {int(f): k for k, f in enumerate(frames)}
        rng = np.random.default_rng(seed)

        def prep(P, F, per_frame):
            F = np.asarray(F)
            m = np.array([int(f) in pos for f in F], bool) if len(F) else np.zeros(0, bool)
            P, idx = np.asarray(P)[m][:, :3], np.array([pos[int(f)] for f in F[m]], int)
            s = _subsample(idx, per_frame, rng) if len(idx) else idx
            return P[s], idx[s]

        self.lp, self.li = prep(lumen_img, lumen_frame, lumen_per_frame)
        self.fp, self.fi = (prep(floor_img, floor_frame, floor_per_frame) if plane is not None else (np.zeros((0, 3)), np.zeros(0, int)))
        # global correction pivots about the data centroid (well conditioned)
        self.c = np.zeros(3)
        P0 = self._apply(np.zeros(6), np.zeros((self.K, 6)), self.lp, self.li)
        self.c = P0.mean(0) if len(P0) else self.T0[:, :3, 3].mean(0)
        dt = np.diff(self.t)
        self.sq = np.sqrt(np.clip(dt, 1e-3, None))

    # ------------------------------------------------------------------ geometry
    def poses(self, g: np.ndarray, D: np.ndarray) -> np.ndarray:
        Rg = Rotation.from_rotvec(g[:3]).as_matrix()
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = Rg, self.c - Rg @ self.c + g[3:]
        Dm = np.repeat(np.eye(4)[None], self.K, 0)
        Dm[:, :3, :3] = Rotation.from_rotvec(D[:, :3]).as_matrix()
        Dm[:, :3, 3] = D[:, 3:]
        return G[None] @ self.T0 @ Dm

    def _apply(self, g, D, P, idx):
        if len(P) == 0:
            return np.zeros((0, 3))
        T = self.poses(g, D)
        return np.einsum("nij,nj->ni", T[idx, :3, :3], P) + T[idx, :3, 3]

    # ------------------------------------------------------------------ residuals
    def _unpack(self, x):
        return x[:6], x[6:].reshape(self.K, 6)

    def residuals(self, x):
        g, D = self._unpack(x)
        s = self.sig
        T = self.poses(g, D)
        out = []
        if len(self.lp):
            P = np.einsum("nij,nj->ni", T[self.li, :3, :3], self.lp) + T[self.li, :3, 3]
            out.append(self.dist(P) / s.lumen_mm)
        if len(self.fp):
            P = np.einsum("nij,nj->ni", T[self.fi, :3, :3], self.fp) + T[self.fi, :3, 3]
            out.append(self.plane(P) / s.floor_mm)
        w_abs = np.r_[np.full(3, 1 / np.radians(s.abs_deg)), np.full(3, 1 / s.abs_mm)]
        out.append(_quadratic((D * w_abs).ravel()))
        w_rw = np.r_[np.full(3, 1 / np.radians(s.rw_deg)), np.full(3, 1 / s.rw_mm)]
        out.append(((D[1:] - D[:-1]) * w_rw / self.sq[:, None]).ravel())
        return np.concatenate(out)

    def sparsity(self):
        nL, nF, K = len(self.lp), len(self.fp), self.K
        n = nL + nF + 6 * K + 6 * (K - 1)
        S = lil_matrix((n, 6 + 6 * K), dtype=np.int8)
        r = 0
        for idx in (self.li, self.fi):
            for k in idx:
                S[r, :6] = 1
                S[r, 6 + 6 * k: 12 + 6 * k] = 1
                r += 1
        for k in range(K):
            for j in range(6):
                S[r, 6 + 6 * k + j] = 1
                r += 1
        for k in range(1, K):
            for j in range(6):
                S[r, 6 + 6 * k + j] = 1
                S[r, 6 + 6 * (k - 1) + j] = 1
                r += 1
        return S.tocsr()

    def solve(self, max_nfev: int = 60, fix_global: bool = False) -> dict:
        x0 = np.zeros(6 + 6 * self.K)
        xs = np.r_[np.full(3, 0.02), np.full(3, 2.0)]
        x_scale = np.tile(xs, self.K + 1)
        S = self.sparsity()
        if fix_global:
            S = S[:, 6:]
            f = lambda y: self.residuals(np.r_[np.zeros(6), y])  # noqa: E731
            sol = least_squares(f, x0[6:], jac_sparsity=S, loss="soft_l1", f_scale=1.0, diff_step=1e-3, x_scale=x_scale[6:], max_nfev=max_nfev, tr_solver="lsmr")
            x = np.r_[np.zeros(6), sol.x]
        else:
            sol = least_squares(self.residuals, x0, jac_sparsity=S, loss="soft_l1", f_scale=1.0, diff_step=1e-3, x_scale=x_scale, max_nfev=max_nfev, tr_solver="lsmr")
            x = sol.x
        g, D = self._unpack(x)
        return {"global": g, "delta": D, "T": self.poses(g, D), "cost": float(sol.cost), "nfev": int(sol.nfev), "status": int(sol.status)}


def lumen_distance(dist, T: np.ndarray, frames: np.ndarray, P_img: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Distance (mm) of US lumen points to the CT lumen surface for per-frame poses T (aligned with frames)."""
    pos = {int(f): k for k, f in enumerate(frames)}
    m = np.array([int(f) in pos for f in F], bool)
    idx = np.array([pos[int(f)] for f in F[m]], int)
    P = np.einsum("nij,nj->ni", T[idx, :3, :3], P_img[m, :3]) + T[idx, :3, 3]
    return dist(P)
