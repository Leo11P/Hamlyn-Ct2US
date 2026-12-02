"""Phase 3b — multi-camera fusion and triangulation.

World frame = frame of the reference camera (default: RealSense; all cameras are static).

1. Instants: union of the frame times (phase-2 clock) of all calibrated cameras with
   detections, merged within `merge_s`. At each instant every camera contributes the
   marker corners of its nearest frame; when the marker is seen in the two frames
   bracketing the instant, corners are linearly interpolated in time.
2. Extrinsics T_world<-cam: initialised from the single-camera tracks, then refined by
   bundle adjustment over instants seen by >= 2 cameras. The same adjustment refines
   the marker map (multi-view links make weak co-visibility links strong) and,
   optionally, the focal length of the reference camera (RealSense: nominal intrinsics).
3. Fused probe pose at every instant: multi-camera PnP (all corners of all cameras,
   robust loss), initialised from the best single-view IPPE candidate.
4. Triangulation diagnostics: markers seen by >= 2 cameras are triangulated (DLT on
   undistorted points); edge lengths are compared with the true 14 mm, and every
   camera's monocular track is compared with the fused one (depth vs lateral error).
All multi-camera reprojection errors are expressed in pixels of a virtual camera with
f = 1000 px (i.e. angular errors), so that a 4K camera does not dominate a 720p one.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from ..common.aruco import marker_object_points
from .geometry import apply, inv, robust_mean, rot_angle_deg, to_rt, to_T
from .observations import StreamObs, ippe_candidates
from .probe_pose import F_AMBIG, F_DET, F_HIGH_REPROJ, F_KLT, F_MULTI, F_UNTRACKED


@dataclass
class Obs:
    cam: int
    marker: int
    corners: np.ndarray   # (4,2)
    klt: bool


# ------------------------------------------------------------------ instants
def build_instants(streams: list[StreamObs], merge_s: float = 0.008) -> tuple[np.ndarray, list[list[Obs]]]:
    per_cam = []
    times = []
    for c, o in enumerate(streams):
        bf = o.by_frame()
        frames = np.array(sorted(bf), int)
        per_cam.append((bf, frames, o.t_ref(frames)))
        times.append(o.t_ref(frames))
    t_all = np.sort(np.concatenate(times))
    inst = []
    for t in t_all:
        if not inst or t - inst[-1] > merge_s:
            inst.append(t)
    inst = np.asarray(inst)
    out = []
    for t in inst:
        obs = []
        for c, (o, (bf, frames, tf)) in enumerate(zip(streams, per_cam)):
            if len(frames) == 0:
                continue
            period = float(np.median(np.diff(o.t_ref_frames)))
            j = int(np.searchsorted(tf, t))
            cand = []
            if j > 0:
                cand.append(j - 1)
            if j < len(frames):
                cand.append(j)
            # bracketing consecutive frames -> interpolation
            done = set()
            if j > 0 and j < len(frames) and frames[j] - frames[j - 1] == 1 and tf[j - 1] <= t <= tf[j]:
                a, b = bf[int(frames[j - 1])], bf[int(frames[j])]
                w = (t - tf[j - 1]) / max(tf[j] - tf[j - 1], 1e-9)
                for m in set(a) & set(b):
                    obs.append(Obs(c, m, (1 - w) * a[m][0] + w * b[m][0], a[m][1] == 2 or b[m][1] == 2))
                    done.add(m)
            k = min(cand, key=lambda i: abs(tf[i] - t))
            if abs(tf[k] - t) <= 0.5 * period:
                for m, (cc, s) in bf[int(frames[k])].items():
                    if m not in done:
                        obs.append(Obs(c, m, cc, s == 2))
        out.append(obs)
    return inst, out


# ------------------------------------------------------------------ helpers
def _K(streams, c, f_scale):
    K = streams[c].K.copy()
    if c == 0 and f_scale != 1.0:
        K[0, 0] *= f_scale
        K[1, 1] *= f_scale
    return K


def _project(P, T_cam_world, K, dist):
    r, t = to_rt(T_cam_world)
    p, _ = cv2.projectPoints(P, r, t, K, dist)
    return p.reshape(-1, 2)


def _interp_pose(t_obs: np.ndarray, T_obs: np.ndarray, t: float, max_dt: float = 0.05):
    """Pose at time t by linear (translation) / slerp (rotation) interpolation of the two
    bracketing observations, if both are within max_dt."""
    from scipy.spatial.transform import Rotation

    j = int(np.searchsorted(t_obs, t))
    if j == 0 or j >= len(t_obs) or t_obs[j] - t_obs[j - 1] > max_dt:
        return None
    w = (t - t_obs[j - 1]) / max(t_obs[j] - t_obs[j - 1], 1e-9)
    R0 = T_obs[j - 1, :3, :3]
    dR = Rotation.from_matrix(R0.T @ T_obs[j, :3, :3]).as_rotvec()
    R = R0 @ Rotation.from_rotvec(w * dR).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (1 - w) * T_obs[j - 1, :3, 3] + w * T_obs[j, :3, 3]
    return T


def _relative_samples(tr0: dict, trc: dict, delta: float) -> list[np.ndarray]:
    v0 = np.where(tr0["valid_smooth"])[0]
    t0, T0 = tr0["t_ref"][v0], tr0["T_smooth"][v0]
    out = []
    for f in np.where(trc["valid_smooth"])[0]:
        T = _interp_pose(t0, T0, trc["t_ref"][f] + delta)
        if T is not None:
            out.append(T @ inv(trc["T_smooth"][f]))      # T_ref<-c
    return out


def _consensus(samples: list[np.ndarray], rot_thr: float = 5.0, trans_thr: float = 30.0, n_hyp: int = 300, seed: int = 0,
               mean: bool = True):
    """RANSAC-like mode of a set of rigid transforms: the hypothesis with the most inliers,
    then the robust mean of its inliers. Returns (T, inlier_fraction, stats)."""
    if len(samples) < 5:
        return None, 0.0, {"n": len(samples)}
    from scipy.spatial.transform import Rotation

    S = np.asarray(samples)
    q = Rotation.from_matrix(S[:, :3, :3]).as_quat()
    t = S[:, :3, 3]
    rng = np.random.default_rng(seed)
    hyp = rng.choice(len(S), min(n_hyp, len(S)), replace=False)
    # vectorised: angle between rotations = 2 acos(|<q_h, q_i>|)
    da = np.degrees(2 * np.arccos(np.clip(np.abs(q[hyp] @ q.T), 0, 1)))          # (H, N)
    dt = np.linalg.norm(t[hyp][:, None, :] - t[None], axis=2)
    n_in = ((da < rot_thr) & (dt < trans_thr)).sum(1)
    best = int(hyp[int(np.argmax(n_in))])
    da = np.degrees(2 * np.arccos(np.clip(np.abs(q @ q[best]), 0, 1)))
    dt = np.linalg.norm(t - t[best], axis=1)
    inl = (da < rot_thr) & (dt < trans_thr)
    if not mean:
        return None, float(inl.mean()), {}
    T, stats = robust_mean(list(S[inl]), rot_thr_deg=rot_thr, trans_thr_mm=trans_thr)
    return T, float(inl.mean()), stats


def refine_time_offsets(tracks: list[dict | None], names: list[str], search_s: float = 0.15) -> dict[str, float]:
    """Residual clock offset of every camera w.r.t. the reference camera, chosen so that the
    relative pose T_ref<-cam (constant: static cameras) is most consistent over time."""
    out = {}
    for c in range(1, len(tracks)):
        if tracks[0] is None or tracks[c] is None:
            continue

        def cost(d):
            S = _relative_samples(tracks[0], tracks[c], d)
            if len(S) < 20:
                return np.inf, 0
            _, frac, _ = _consensus(S, n_hyp=80, mean=False)
            return -frac, len(S)

        grid = np.arange(-search_s, search_s + 1e-9, 0.01)
        costs = [cost(d)[0] for d in grid]
        d0 = grid[int(np.argmin(costs))]
        fine = np.arange(d0 - 0.01, d0 + 0.0101, 0.002)
        costs_f = [cost(d)[0] for d in fine]
        out[names[c]] = float(fine[int(np.argmin(costs_f))])
        print(f"[fuse] time offset refinement {names[c]}: {out[names[c]] * 1000:+.0f} ms "
              f"(inlier fraction {-min(costs_f):.2f} vs {-cost(0.0)[0]:.2f} at 0 ms)")
    return out


def pair_correspondences(ref: StreamObs, oth: StreamObs, delta: float = 0.0, ref_bf=None, oth_bf=None,
                         max_motion_px: float = 4.0):
    """Corner correspondences (same marker id, same corner) between the reference camera and
    another camera at the same instant. Times of `oth` are shifted by `delta`; reference
    corners are linearly interpolated between the two frames bracketing that time.
    Returns (pts_ref (N,2), pts_oth (N,2), marker ids (N,), instant times (N,))."""
    ref_bf = ref_bf if ref_bf is not None else ref.by_frame((0, 1))
    oth_bf = oth_bf if oth_bf is not None else oth.by_frame((0, 1))
    fr = np.array(sorted(ref_bf), int)
    tr = ref.t_ref(fr)
    A, B, M, T = [], [], [], []
    for f, mk in oth_bf.items():
        t = oth.t_ref_frames[f] + delta
        j = int(np.searchsorted(tr, t))
        if j == 0 or j >= len(fr) or fr[j] - fr[j - 1] != 1:
            continue
        a, b = ref_bf[int(fr[j - 1])], ref_bf[int(fr[j])]
        w = (t - tr[j - 1]) / max(tr[j] - tr[j - 1], 1e-9)
        for m, (c, _) in mk.items():
            if m in a and m in b:
                # keep only slow instants: sync / rolling-shutter errors scale with image motion
                if np.abs(b[m][0] - a[m][0]).max() > max_motion_px:
                    continue
                A.append((1 - w) * a[m][0] + w * b[m][0])
                B.append(c)
                M += [m] * 4
                T += [t] * 4
    if not A:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, int), np.zeros(0)
    return np.concatenate(A), np.concatenate(B), np.asarray(M), np.asarray(T)


def _essential(ref: StreamObs, oth: StreamObs, pa, pb, thr_px: float = 2.5):
    na = cv2.undistortPoints(pa.reshape(-1, 1, 2).astype(np.float64), ref.K, ref.dist).reshape(-1, 2)
    nb = cv2.undistortPoints(pb.reshape(-1, 1, 2).astype(np.float64), oth.K, oth.dist).reshape(-1, 2)
    f = 0.5 * (ref.K[0, 0] + oth.K[0, 0])
    E, mask = cv2.findEssentialMat(na, nb, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=thr_px / f)
    if E is None:
        return None, None, None, None, 0.0
    if E.shape[0] > 3:
        E = E[:3]
    _, R, t, mask2 = cv2.recoverPose(E, na, nb, np.eye(3), mask=mask.copy())
    inl = mask2.ravel() > 0
    _essential.last_inliers = inl
    return R, t.ravel(), na, nb, float(inl.mean()) if len(inl) else 0.0


def refine_time_offsets_epipolar(streams: list[StreamObs], search_s: float = 0.15) -> dict[str, float]:
    """Residual clock offset of each camera w.r.t. the reference camera: the shift that maximises
    the fraction of corner correspondences consistent with one epipolar geometry
    (static cameras -> a single essential matrix for the whole sweep)."""
    out = {}
    ref = streams[0]
    ref_bf = ref.by_frame((0, 1))
    for c in range(1, len(streams)):
        oth_bf = streams[c].by_frame((0, 1))

        def score(d):
            pa, pb, _, _ = pair_correspondences(ref, streams[c], d, ref_bf, oth_bf)
            if len(pa) < 40:
                return 0.0, len(pa)
            return _essential(ref, streams[c], pa, pb)[4], len(pa)

        grid = np.arange(-search_s, search_s + 1e-9, 0.01)
        sc = [score(d)[0] for d in grid]
        d0 = grid[int(np.argmax(sc))]
        fine = np.arange(d0 - 0.01, d0 + 0.0101, 0.002)
        scf = [score(d)[0] for d in fine]
        out[streams[c].name] = float(fine[int(np.argmax(scf))])
        print(f"[fuse] epipolar time-offset refinement {streams[c].name}: {out[streams[c].name] * 1000:+.0f} ms "
              f"(inlier fraction {max(scf):.2f}; {score(0.0)[0]:.2f} at 0 ms; {score(out[streams[c].name])[1]} correspondences)")
    return out


def extrinsics_epipolar(streams: list[StreamObs], length: float) -> tuple[list[np.ndarray | None], dict]:
    """T_world<-cam from the essential matrix of corner correspondences with the reference
    camera; metric scale from the triangulated marker edges (true length `length`)."""
    ext = [np.eye(4)] + [None] * (len(streams) - 1)
    info = {}
    ref = streams[0]
    for c in range(1, len(streams)):
        pa, pb, M, T = pair_correspondences(ref, streams[c])
        if len(pa) < 40:
            print(f"[fuse] {streams[c].name}: only {len(pa)} correspondences with {ref.name}")
            continue
        R, t, na, nb, frac = _essential(ref, streams[c], pa, pb)
        if R is None:
            continue
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([R, t.reshape(3, 1)])
        X = cv2.triangulatePoints(P1, P2, na.T, nb.T)
        X = (X[:3] / X[3]).T
        # marker edges: consecutive corners of the same (instant, marker) block of 4
        inl = _essential.last_inliers
        edges = []
        for k in range(0, len(X) - 3, 4):
            Q = X[k:k + 4]
            if inl[k:k + 4].all() and Q[:, 2].min() > 0:     # whole marker consistent with the epipolar geometry
                edges += list(np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1))
        if len(edges) < 8:
            print(f"[fuse] {streams[c].name}: too few consistent markers for the scale")
            continue
        scale = length / float(np.median(edges))
        T_c_ref = np.eye(4)
        T_c_ref[:3, :3] = R
        T_c_ref[:3, 3] = t * scale
        ext[c] = inv(T_c_ref)
        info[streams[c].name] = {"correspondences": int(len(pa)), "inlier_fraction": frac, "scale_mm": scale,
                                 "baseline_mm": float(np.linalg.norm(t * scale))}
        print(f"[fuse] epipolar extrinsics {ref.name}<-{streams[c].name}: {info[streams[c].name]}")
    return ext, info


def init_extrinsics(streams: list[StreamObs], tracks: list[dict | None]) -> tuple[list[np.ndarray | None], dict]:
    """T_world<-cam as the consensus of simultaneous single-camera smoothed poses."""
    ext = [np.eye(4)] + [None] * (len(streams) - 1)
    quality = {}
    for c in range(1, len(streams)):
        if tracks[0] is None or tracks[c] is None:
            continue
        T, frac, stats = _consensus(_relative_samples(tracks[0], tracks[c], 0.0))
        ext[c] = T
        quality[streams[c].name] = frac
        print(f"[fuse] initial extrinsics {streams[0].name}<-{streams[c].name}: inlier fraction {frac:.2f}, {stats}")
    return ext, quality


def resection(cam: int, inst_obs, fused: dict, streams, mmap, L) -> tuple[np.ndarray | None, dict]:
    """Camera pose from 2D detections of camera `cam` vs 3D marker corners predicted by
    the fused probe poses of the other cameras (PnP-RANSAC over all instants)."""
    obj = marker_object_points(L).astype(float)
    X, x = [], []
    for k, obs in enumerate(inst_obs):
        if not np.isfinite(fused["T"][k]).all() or cam in fused["cams_idx"][k]:
            continue
        for o in obs:
            if o.cam == cam and not o.klt and o.marker in mmap:
                X.append(apply(fused["T"][k] @ mmap[o.marker], obj))
                x.append(o.corners)
    if len(X) < 10:
        return None, {"points": 4 * len(X)}
    X = np.concatenate(X)
    x = np.concatenate(x).astype(np.float64)
    ok, r, t, inl = cv2.solvePnPRansac(X, x, streams[cam].K, streams[cam].dist, reprojectionError=6.0,
                                       iterationsCount=5000, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None:
        return None, {"points": len(X)}
    inl = inl.ravel()
    r, t = cv2.solvePnPRefineLM(X[inl], x[inl], streams[cam].K, streams[cam].dist, r, t)
    pr, _ = cv2.projectPoints(X[inl], r, t, streams[cam].K, streams[cam].dist)
    err = np.linalg.norm(pr.reshape(-1, 2) - x[inl], axis=1)
    return inv(to_T(r, t)), {"points": int(len(X)), "inliers": int(len(inl)), "inlier_fraction": float(len(inl) / len(X)),
                             "median_reproj_px": float(np.median(err))}


def _candidates_world(obs: list[Obs], streams, ext, mmap, L, f_scale):
    cands = []
    for o in obs:
        if o.marker not in mmap or ext[o.cam] is None:
            continue
        sols, _ = ippe_candidates(o.corners, _K(streams, o.cam, f_scale), streams[o.cam].dist, L)
        for T, _ in sols:
            cands.append(ext[o.cam] @ T @ inv(mmap[o.marker]))
    return cands


F_NORM = 1000.0   # residuals are expressed in pixels of a virtual camera with f = 1000 px (angular units)


def _resid_instant(T_wp, obs, streams, ext, mmap, obj, f_scale):
    res = []
    for o in obs:
        K = _K(streams, o.cam, f_scale)
        P = apply(T_wp @ mmap[o.marker], obj)
        pr = _project(P, inv(ext[o.cam]), K, streams[o.cam].dist)
        res.append((pr - o.corners).ravel() * (F_NORM / K[0, 0]) * (0.5 if o.klt else 1.0))
    return np.concatenate(res)


def solve_instant(obs, streams, ext, mmap, L, f_scale=1.0, T_prev=None, reject_px: float | None = 6.0):
    """Multi-camera PnP. If a camera disagrees with the others (its reprojection error is
    above max(reject_px, 3x the best camera)), it is dropped and the pose re-estimated."""
    obs = [o for o in obs if o.marker in mmap and ext[o.cam] is not None]
    if not obs:
        return None
    s = _solve_instant(obs, streams, ext, mmap, L, f_scale, T_prev)
    rejected = []
    while reject_px is not None and len(s["cams"]) >= 2:
        pc = s["per_cam"]
        worst = max(pc, key=pc.get)
        best = min(pc.values())
        if pc[worst] <= max(reject_px, 3 * best):
            break
        rejected.append(worst)
        obs = [o for o in obs if o.cam != worst]
        s = _solve_instant(obs, streams, ext, mmap, L, f_scale, T_prev)
    s["rejected_cams"] = rejected
    return s


def _solve_instant(obs, streams, ext, mmap, L, f_scale=1.0, T_prev=None):
    obj = marker_object_points(L).astype(float)
    cands = _candidates_world(obs, streams, ext, mmap, L, f_scale)
    if T_prev is not None:
        cands.append(T_prev)
    errs = [np.sqrt(np.mean(_resid_instant(T, obs, streams, ext, mmap, obj, f_scale) ** 2)) for T in cands]
    T0 = cands[int(np.argmin(errs))]
    r0, t0 = to_rt(T0)

    def f(x):
        return _resid_instant(to_T(x[:3], x[3:]), obs, streams, ext, mmap, obj, f_scale)

    sol = least_squares(f, np.concatenate([r0, t0]), loss="huber", f_scale=1.5, max_nfev=50)
    T = to_T(sol.x[:3], sol.x[3:])
    res = f(sol.x).reshape(-1, 2)
    per_cam = {}
    k = 0
    for o in obs:
        e = res[k:k + 4]
        per_cam.setdefault(o.cam, []).append(np.sqrt(np.mean(np.sum(e ** 2, 1))))
        k += 4
    sides = [float(np.mean(np.linalg.norm(np.roll(o.corners, -1, 0) - o.corners, axis=1))) for o in obs]
    single_amb = False
    if len({o.cam for o in obs}) == 1 and len(obs) == 1:
        _, ratio = ippe_candidates(obs[0].corners, _K(streams, obs[0].cam, f_scale), streams[obs[0].cam].dist, L)
        single_amb = ratio > 0.6
    return {"T": T, "rms": float(np.sqrt(np.mean(np.sum(res ** 2, 1)))), "per_cam": {c: float(np.mean(v)) for c, v in per_cam.items()},
            "cams": sorted({o.cam for o in obs}), "n_markers": len(obs), "all_klt": all(o.klt for o in obs),
            "ambiguous": single_amb, "min_side": min(sides)}


# ------------------------------------------------------------------ bundle adjustment
def bundle_adjust(inst_obs: list[list[Obs]], streams, ext, mmap, L, *, ref_marker: int, refine_map: bool = True,
                  refine_focal: bool = True, max_instants: int = 200, outlier_px: float = 15.0) -> tuple[list, dict, float, dict]:
    multi = [k for k, obs in enumerate(inst_obs)
             if len({o.cam for o in obs if o.marker in mmap and ext[o.cam] is not None and not o.klt}) >= 2]
    if len(multi) < 10:
        print(f"[fuse] only {len(multi)} multi-camera instants: bundle adjustment skipped")
        return ext, mmap, 1.0, {"instants": len(multi)}
    sel = [multi[i] for i in np.linspace(0, len(multi) - 1, min(max_instants, len(multi))).astype(int)]
    obj = marker_object_points(L).astype(float)
    cams_free = [c for c in range(1, len(streams)) if ext[c] is not None]
    markers_free = [m for m in mmap if m != ref_marker] if refine_map else []
    n_glob = 6 * len(cams_free) + 6 * len(markers_free) + (1 if refine_focal else 0)
    # initial poses
    poses0 = []
    data = []
    dropped = 0
    for k in sel:
        obs = [o for o in inst_obs[k] if o.marker in mmap and ext[o.cam] is not None and not o.klt]
        s = solve_instant(obs, streams, ext, mmap, L, reject_px=None)
        # drop gross outliers (wrong ambiguity / fast motion) before the joint adjustment
        keep = []
        for o in obs:
            r = _resid_instant(s["T"], [o], streams, ext, mmap, obj, 1.0).reshape(-1, 2)
            if np.sqrt(np.mean(np.sum(r ** 2, 1))) <= outlier_px:
                keep.append(o)
        dropped += len(obs) - len(keep)
        if len({o.cam for o in keep}) < 2:
            continue
        poses0.append(s["T"])
        data.append(keep)
    if len(data) < 10:
        print(f"[fuse] only {len(data)} usable multi-camera instants after outlier removal: bundle adjustment skipped")
        return ext, mmap, 1.0, {"instants": len(data)}
    x0 = []
    for c in cams_free:
        r, t = to_rt(ext[c])
        x0 += list(r) + list(t)
    for m in markers_free:
        r, t = to_rt(mmap[m])
        x0 += list(r) + list(t)
    if refine_focal:
        x0 += [0.0]
    for T in poses0:
        r, t = to_rt(T)
        x0 += list(r) + list(t)
    x0 = np.asarray(x0)

    def unpack(x):
        e = list(ext)
        mm = dict(mmap)
        k = 0
        for c in cams_free:
            e[c] = to_T(x[k:k + 3], x[k + 3:k + 6])
            k += 6
        for m in markers_free:
            mm[m] = to_T(x[k:k + 3], x[k + 3:k + 6])
            k += 6
        fs = float(np.exp(x[k])) if refine_focal else 1.0
        return e, mm, fs

    rows = []
    for i, obs in enumerate(data):
        for o in obs:
            rows.append((i, o))
    n_res = 8 * len(rows)

    def resid(x):
        e, mm, fs = unpack(x)
        out = np.empty(n_res)
        for r, (i, o) in enumerate(rows):
            p = x[n_glob + 6 * i:n_glob + 6 * i + 6]
            T_wp = to_T(p[:3], p[3:])
            P = apply(T_wp @ mm[o.marker], obj)
            K = _K(streams, o.cam, fs)
            pr = _project(P, inv(e[o.cam]), K, streams[o.cam].dist)
            out[8 * r:8 * r + 8] = (pr - o.corners).ravel() * (F_NORM / K[0, 0])
        return out

    J = lil_matrix((n_res, len(x0)), dtype=int)
    for r, (i, o) in enumerate(rows):
        sl = slice(8 * r, 8 * r + 8)
        J[sl, n_glob + 6 * i:n_glob + 6 * i + 6] = 1
        if o.cam in cams_free:
            k = 6 * cams_free.index(o.cam)
            J[sl, k:k + 6] = 1
        if o.marker in markers_free:
            k = 6 * len(cams_free) + 6 * markers_free.index(o.marker)
            J[sl, k:k + 6] = 1
        if refine_focal and o.cam == 0:
            J[sl, n_glob - 1] = 1
    r0 = resid(x0)
    # explicit variable scaling: rotation vectors ~0.05 rad, translations ~10 mm, log-focal ~0.01
    xs = np.empty(len(x0))
    for k in range(0, n_glob - (1 if refine_focal else 0), 6):
        xs[k:k + 3], xs[k + 3:k + 6] = 0.05, 10.0
    if refine_focal:
        xs[n_glob - 1] = 0.01
    for k in range(n_glob, len(x0), 6):
        xs[k:k + 3], xs[k + 3:k + 6] = 0.05, 10.0
    sol = least_squares(resid, x0, jac_sparsity=J, loss="soft_l1", f_scale=2.0, x_scale=xs, max_nfev=80)
    e, mm, fs = unpack(sol.x)
    res = sol.fun.reshape(-1, 4, 2)
    per_cam = {}
    for (i, o), rr in zip(rows, res):
        per_cam.setdefault(streams[o.cam].name, []).append(np.sqrt(np.mean(np.sum(rr ** 2, 1))))
    stats = {"instants": len(data), "observations": len(rows), "observations_dropped_as_outliers": int(dropped), "rms_before_px": float(np.sqrt(np.mean(r0 ** 2))),
             "rms_after_px": float(np.sqrt(np.mean(sol.fun ** 2))),
             "median_rms_per_camera_px": {k: float(np.median(v)) for k, v in per_cam.items()},
             "focal_scale_ref_camera": fs,
             "map_change": {int(m): {"deg": rot_angle_deg(mmap[m][:3, :3], mm[m][:3, :3]),
                                     "mm": float(np.linalg.norm(mmap[m][:3, 3] - mm[m][:3, 3]))} for m in markers_free}}
    return e, mm, fs, stats


# ------------------------------------------------------------------ fused track
def fuse_track(inst: np.ndarray, inst_obs, streams, ext, mmap, L, f_scale, reproj_max_px: float = 3.0) -> dict:
    n = len(inst)
    T = np.full((n, 4, 4), np.nan)
    flags = np.full(n, F_UNTRACKED, np.int32)
    rms = np.full(n, np.nan)
    ncam = np.zeros(n, np.int8)
    nmk = np.zeros(n, np.int8)
    cams_str = np.array([""] * n, dtype=object)
    cams_idx = [()] * n
    per_cam_rms = np.full((n, len(streams)), np.nan)
    rejected = np.zeros((n, len(streams)), bool)
    T_prev, t_prev = None, -np.inf
    for k in range(n):
        s = solve_instant(inst_obs[k], streams, ext, mmap, L, f_scale, T_prev if inst[k] - t_prev < 0.2 else None)
        if s is None:
            continue
        fl = F_DET
        if len(s["cams"]) >= 2:
            fl |= F_MULTI
        if s["all_klt"]:
            fl |= F_KLT
        if s["ambiguous"]:
            fl |= F_AMBIG
        if s["rms"] > reproj_max_px:
            fl |= F_HIGH_REPROJ
        T[k], flags[k], rms[k], ncam[k], nmk[k] = s["T"], fl, s["rms"], len(s["cams"]), s["n_markers"]
        cams_str[k] = ",".join(streams[c].name for c in s["cams"])
        cams_idx[k] = tuple(s["cams"])
        for c, v in s["per_cam"].items():
            per_cam_rms[k, c] = v
        for c in s.get("rejected_cams", []):
            rejected[k, c] = True
        T_prev, t_prev = s["T"], inst[k]
    return {"t_ref": inst, "T": T, "flags": flags, "rms_px": rms, "n_cameras": ncam, "n_markers": nmk,
            "cameras": cams_str.astype(str), "per_cam_rms_px": per_cam_rms, "cams_idx": cams_idx, "rejected_cam": rejected}


# ------------------------------------------------------------------ triangulation diagnostics
def triangulate(inst_obs, streams, ext, f_scale, L) -> dict:
    """DLT triangulation of markers seen (detected, not KLT) by >= 2 cameras at the same instant."""
    edges, reproj, n = [], {s.name: [] for s in streams}, 0
    for obs in inst_obs:
        by_m: dict[int, list[Obs]] = {}
        for o in obs:
            if not o.klt and ext[o.cam] is not None:
                by_m.setdefault(o.marker, []).append(o)
        for m, lst in by_m.items():
            if len({o.cam for o in lst}) < 2:
                continue
            n += 1
            Ps, pts = [], []
            for o in lst:
                K = _K(streams, o.cam, f_scale)
                und = cv2.undistortPoints(o.corners.reshape(-1, 1, 2).astype(np.float64), K, streams[o.cam].dist).reshape(-1, 2)
                Ps.append(inv(ext[o.cam])[:3, :])
                pts.append(und)
            X = []
            for k in range(4):
                A = []
                for P, u in zip(Ps, pts):
                    A.append(u[k, 0] * P[2] - P[0])
                    A.append(u[k, 1] * P[2] - P[1])
                _, _, Vt = np.linalg.svd(np.asarray(A))
                X.append(Vt[-1, :3] / Vt[-1, 3])
            X = np.asarray(X)
            edges += list(np.linalg.norm(np.roll(X, -1, 0) - X, axis=1))
            for o in lst:
                pr = _project(X, inv(ext[o.cam]), _K(streams, o.cam, f_scale), streams[o.cam].dist)
                reproj[streams[o.cam].name].append(float(np.sqrt(np.mean(np.sum((pr - o.corners) ** 2, 1)))))
    edges = np.asarray(edges)
    return {"markers_triangulated": n, "edge_mm": edges.tolist(),
            "edge_mm_median": float(np.median(edges)) if len(edges) else None,
            "edge_mm_iqr": np.percentile(edges, [25, 75]).tolist() if len(edges) else None,
            "edge_true_mm": L,
            "reproj_px_median": {k: float(np.median(v)) for k, v in reproj.items() if v}}


def mono_vs_fused(streams, tracks, ext, fused_t, fused_T, fused_valid) -> dict:
    """Position difference between each camera's monocular track (mapped to world) and
    the fused track, split into depth (along that camera's viewing ray) and lateral."""
    out = {}
    tv = fused_t[fused_valid]
    Tv = fused_T[fused_valid]
    for c, (o, tr) in enumerate(zip(streams, tracks)):
        if tr is None or ext[c] is None or not len(tv):
            continue
        d_depth, d_lat, d_rot = [], [], []
        for f in np.where(tr["valid_smooth"])[0]:
            j = int(np.argmin(np.abs(tv - tr["t_ref"][f])))
            if abs(tv[j] - tr["t_ref"][f]) > 0.01:
                continue
            Tm = ext[c] @ tr["T_smooth"][f]
            d = Tm[:3, 3] - Tv[j][:3, 3]
            ray = Tv[j][:3, 3] - ext[c][:3, 3]
            ray /= np.linalg.norm(ray)
            d_depth.append(float(d @ ray))
            d_lat.append(float(np.linalg.norm(d - (d @ ray) * ray)))
            d_rot.append(rot_angle_deg(Tm[:3, :3], Tv[j][:3, :3]))
        if d_depth:
            out[o.name] = {"n": len(d_depth), "depth_mm_median_abs": float(np.median(np.abs(d_depth))),
                           "depth_mm_p90_abs": float(np.percentile(np.abs(d_depth), 90)),
                           "lateral_mm_median": float(np.median(d_lat)), "rot_deg_median": float(np.median(d_rot))}
    return out
