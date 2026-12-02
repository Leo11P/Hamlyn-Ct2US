"""CT <-> world registration with joint refinement of the probe calibration.

Model: a US lumen boundary point p (image-frame mm) of frame f maps into the CT as
    p_ct = T_ct<-world · T_world<-probe(f) · T_probe<-image · ΔT(δ) · p
and should lie on the CT lumen surface. The cost is the (robust) distance to that
surface, read from a distance map of the CT lumen boundary. Unknowns: T_ct<-world (6),
the calibration correction δ (6, with a Gaussian prior around the phase-4 guess), and
the discrete image left/right hypothesis.

Initialisation (no fiducials): the probe looks down into the tank, so the mean US depth
direction in the world is ~ "down"; the phantom lies flat on its platform, so the CT
"up" is the smallest principal axis of the lumen (sign unknown). Candidates: 2 signs ×
yaw grid × anchor positions along the CT centerline × 2 left/right hypotheses; each is
scored by a truncated surface distance, the best ones are locally optimised.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

FLIP = np.diag([-1.0, 1.0, -1.0, 1.0])   # image left/right mirror (rotation of 180° about the depth axis)


class SurfaceDistance:
    """Unsigned distance (mm) to the CT lumen surface, trilinear lookup in CT mm."""

    def __init__(self, lumen: np.ndarray, A: np.ndarray, margin_mm: float = 60.0):
        vox = float(np.linalg.norm(A[:3, :3], axis=0).mean())
        sl = ndi.find_objects(lumen.astype(np.uint8))[0]
        m = int(margin_mm / vox)
        sl = tuple(slice(max(0, s.start - m), min(lumen.shape[k], s.stop + m)) for k, s in enumerate(sl))
        L = lumen[sl]
        d_out = ndi.distance_transform_edt(~L).astype(np.float32)
        d_in = ndi.distance_transform_edt(L).astype(np.float32)
        self.D = np.where(L, d_in, d_out) * vox
        S = np.eye(4)
        S[:3, 3] = [s.start for s in sl]
        self.A = A @ S
        self.Ainv = np.linalg.inv(self.A)
        self.shape = np.array(self.D.shape)
        self.inside = L
        self.cap = float(self.D.max())

    def __call__(self, P: np.ndarray) -> np.ndarray:
        ijk = P @ self.Ainv[:3, :3].T + self.Ainv[:3, 3]
        cl = np.clip(ijk, 0, self.shape - 1)
        d = ndi.map_coordinates(self.D, cl.T, order=1, mode="nearest")
        out = np.linalg.norm(ijk - cl, axis=1) * float(np.linalg.norm(self.A[:3, :3], axis=0).mean())
        return d + out


def se3(x: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    T[:3, 3] = x[3:6]
    return T


class Problem:
    """Points + per-frame probe poses; maps everything to the CT for given parameters."""

    def __init__(self, img_pts: np.ndarray, frame_of_pt: np.ndarray, T_world_probe: dict[int, np.ndarray], T_probe_image0: np.ndarray):
        frames = np.array(sorted(set(frame_of_pt.tolist()) & set(T_world_probe)))
        keep = np.isin(frame_of_pt, frames)
        self.p = np.c_[img_pts[keep][:, :3], np.ones(keep.sum())]
        self.f = frame_of_pt[keep]
        self.frames = frames
        self.idx = np.searchsorted(frames, self.f)
        self.Twp = np.stack([T_world_probe[int(f)] for f in frames])
        self.Tpi0 = T_probe_image0

    def subset(self, mask: np.ndarray) -> "Problem":
        q = Problem.__new__(Problem)
        q.p, q.f, q.frames, q.Twp, q.Tpi0 = self.p[mask], self.f[mask], self.frames, self.Twp, self.Tpi0
        q.idx = self.idx[mask]
        return q

    def to_world(self, flip: bool, delta: np.ndarray | None = None) -> np.ndarray:
        Tpi = self.Tpi0 @ (FLIP if flip else np.eye(4)) @ (se3(delta) if delta is not None else np.eye(4))
        q = self.p @ Tpi.T                                   # probe frame
        return np.einsum("nij,nj->ni", self.Twp[self.idx], q)[:, :3]


def _yaw_rotations(up_world: np.ndarray, up_ct: np.ndarray, yaws: np.ndarray) -> list[np.ndarray]:
    """Rotations world->CT mapping up_world onto up_ct, for every yaw about up_ct."""
    a, b = up_world / np.linalg.norm(up_world), up_ct / np.linalg.norm(up_ct)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        R0 = np.eye(3) if c > 0 else Rotation.from_rotvec(np.pi * np.cross(a, [1, 0, 0]) / np.linalg.norm(np.cross(a, [1, 0, 0]))).as_matrix()
    else:
        R0 = Rotation.from_rotvec(v / np.linalg.norm(v) * np.arctan2(np.linalg.norm(v), c)).as_matrix()
    return [Rotation.from_rotvec(b * y).as_matrix() @ R0 for y in yaws]


def initial_search(prob: Problem, dist: SurfaceDistance, ct_lumen_pts: np.ndarray, anchors: np.ndarray, *,
                   yaw_step_deg: float = 10.0, n_eval: int = 1500, trunc_mm: float = 15.0, top: int = 25, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(prob.p), min(n_eval, len(prob.p)), replace=False)
    ps = prob.subset(np.isin(np.arange(len(prob.p)), sub))
    # world "down" = mean US depth direction; CT "up" = smallest principal axis of the lumen
    dirs = np.einsum("nij,j->ni", prob.Twp[:, :3, :3], prob.Tpi0[:3, 1])
    down_w = dirs.mean(0)
    C = ct_lumen_pts - ct_lumen_pts.mean(0)
    _, _, Vt = np.linalg.svd(C[rng.choice(len(C), min(20000, len(C)), replace=False)], full_matrices=False)
    up_ct = Vt[-1]
    yaws = np.radians(np.arange(0, 360, yaw_step_deg))
    cands = []
    for flip in (False, True):
        Pw = ps.to_world(flip)
        cw = Pw.mean(0)
        for sgn in (+1, -1):
            for R in _yaw_rotations(-down_w, sgn * up_ct, yaws):
                Q = (Pw - cw) @ R.T
                for a in anchors:
                    d = dist(Q + a)
                    score = float(np.mean(np.minimum(d, trunc_mm)))
                    cands.append((score, flip, R, a - R @ cw))
    cands.sort(key=lambda c: c[0])
    return [{"score": c[0], "flip": c[1], "R": c[2], "t": c[3]} for c in cands[:top]]


def initial_search_so3(prob: Problem, dist: SurfaceDistance, anchors: np.ndarray, *, n_rot: int = 4000, n_eval: int = 400,
                       trunc_mm: float = 10.0, top: int = 40, seed: int = 0, flips=(False, True)) -> list[dict]:
    """Global search without any up/down prior (the phantom may be tilted in the tank): uniformly random
    rotations x centre-on-anchor translations, scored by the truncated mean point-to-surface distance."""
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(prob.p), min(n_eval, len(prob.p)), replace=False)
    ps = prob.subset(np.isin(np.arange(len(prob.p)), sub))
    Rs = Rotation.random(n_rot, random_state=seed).as_matrix()
    cands = []
    for flip in flips:
        Pw = ps.to_world(flip)
        cw = Pw.mean(0)
        Q0 = Pw - cw
        for R in Rs:
            Q = Q0 @ R.T
            d = dist((Q[None] + anchors[:, None]).reshape(-1, 3)).reshape(len(anchors), -1)
            sc = np.minimum(d, trunc_mm).mean(1)
            k = int(np.argmin(sc))
            cands.append((float(sc[k]), flip, R, anchors[k] - R @ cw))
    cands.sort(key=lambda c: c[0])
    return [{"score": c[0], "flip": c[1], "R": c[2], "t": c[3]} for c in cands[:top]]


class Plane:
    """CT plate face: unit normal n (pointing towards the phantom) and offset, n.x = offset."""

    def __init__(self, normal: np.ndarray, offset: float):
        self.n = np.asarray(normal, float) / np.linalg.norm(normal)
        self.off = float(offset)

    def __call__(self, P: np.ndarray) -> np.ndarray:
        return P @ self.n - self.off


def initial_search_plane(prob: Problem, dist: SurfaceDistance, floor: Problem, plane: Plane, anchors: np.ndarray, *,
                         yaw_step_deg: float = 2.0, n_eval: int = 600, trunc_mm: float = 10.0, top: int = 40, seed: int = 0,
                         flips=(False, True)) -> list[dict]:
    """Search constrained by the support platform: the US floor plane (world) must coincide with the CT plate
    face. This fixes tilt and height; we scan the yaw about the plate normal and the horizontal position
    (vessel point centroid placed on CT centreline anchors, projected on the plate)."""
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(prob.p), min(n_eval, len(prob.p)), replace=False)
    ps = prob.subset(np.isin(np.arange(len(prob.p)), sub))
    yaws = np.radians(np.arange(0, 360, yaw_step_deg))
    n = plane.n
    cands = []
    for flip in flips:
        F = floor.to_world(flip)
        cF = F.mean(0)
        _, _, vt = np.linalg.svd(F - cF, full_matrices=False)
        nw = vt[2]
        down = np.einsum("nij,j->ni", floor.Twp[floor.idx][:, :3, :3], floor.Tpi0[:3, 1]).mean(0)
        nw = nw * np.sign(nw @ down)                                 # world normal pointing down (to the floor)
        Pw = ps.to_world(flip)
        cw = Pw.mean(0)
        for R in _yaw_rotations(nw, -n, yaws):
            Q = (Pw - cw) @ R.T
            # height: floor centroid onto the plate face
            h = plane.off - n @ (R @ cF - R @ cw)                    # n.(R cF + t) = off with t = a - R cw
            A = anchors - np.outer(anchors @ n - h, n)               # anchors moved onto the right height
            d = dist((Q[None] + A[:, None]).reshape(-1, 3)).reshape(len(A), -1)
            sc = np.minimum(d, trunc_mm).mean(1)
            k = int(np.argmin(sc))
            cands.append((float(sc[k]), flip, R, A[k] - R @ cw))
    cands.sort(key=lambda c: c[0])
    return [{"score": c[0], "flip": c[1], "R": c[2], "t": c[3]} for c in cands[:top]]


def refine(prob: Problem, dist: SurfaceDistance, T_ct_world0: np.ndarray, flip: bool, *, calib: bool = True,
           loss_scale: float = 1.5, prior_mm: float = 10.0, prior_deg: float = 8.0, max_pts: int = 6000, seed: int = 0,
           max_nfev: int = 200, floor: Problem | None = None, plane: Plane | None = None, floor_weight: float = 1.0,
           floor_pts: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(len(prob.p), min(max_pts, len(prob.p)), replace=False))
    ps = prob.subset(np.isin(np.arange(len(prob.p)), sel))
    use_floor = floor is not None and plane is not None
    if use_floor:
        fs = floor.subset(np.isin(np.arange(len(floor.p)), rng.choice(len(floor.p), min(floor_pts, len(floor.p)), replace=False)))
        # balance the two terms by point count, then scale by floor_weight
        wf = floor_weight * np.sqrt(len(ps.p) / max(len(fs.p), 1))
    x0 = np.r_[Rotation.from_matrix(T_ct_world0[:3, :3]).as_rotvec(), T_ct_world0[:3, 3], np.zeros(6 if calib else 0)]
    w_prior = np.r_[np.full(3, 1 / np.radians(prior_deg)), np.full(3, 1 / prior_mm)] * np.sqrt(len(ps.p)) * 0.05

    def resid(x):
        T = se3(x[:6])
        delta = x[6:12] if calib else None
        Pw = ps.to_world(flip, delta)
        r = dist(Pw @ T[:3, :3].T + T[:3, 3])
        if use_floor:
            Fw = fs.to_world(flip, delta)
            r = np.r_[r, wf * plane(Fw @ T[:3, :3].T + T[:3, 3])]
        if calib:
            r = np.r_[r, w_prior * x[6:12]]
        return r

    sol = least_squares(resid, x0, loss="soft_l1", f_scale=loss_scale, max_nfev=max_nfev, diff_step=1e-3, x_scale=np.r_[np.full(3, 0.05), np.full(3, 5.0), np.full(3, 0.05), np.full(3, 5.0)][: len(x0)])
    T = se3(sol.x[:6])
    delta = sol.x[6:12] if calib else np.zeros(6)
    d = dist(prob.to_world(flip, delta) @ T[:3, :3].T + T[:3, 3])
    out_floor = {}
    if use_floor:
        e = plane(floor.to_world(flip, delta) @ T[:3, :3].T + T[:3, 3])
        out_floor = {"floor_residual_mm": e, "floor_median_abs_mm": float(np.median(np.abs(e))),
                     "floor_mean_mm": float(np.median(e))}
    return {**out_floor, "T_ct_world": T, "delta": delta, "flip": flip, "residual_mm": d,
            "median_mm": float(np.median(d)), "p90_mm": float(np.percentile(d, 90)), "inlier_3mm": float((d < 3).mean()),
            "cost": float(sol.cost)}
