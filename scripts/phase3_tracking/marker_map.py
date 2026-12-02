"""Marker map: pose of each probe marker in the frame of the reference marker.

Links between markers a, b (T_a<-b) are collected from three kinds of evidence:
  * co-visible   : a and b detected in the same frame of one calibrated camera
                   (lower weight when one of them is a KLT-propagated marker);
  * cross-camera : at the same synchronised instant camera A sees a and camera B
                   sees b; the A<-B extrinsics (both cameras are static) are first
                   estimated from instants where both see the same marker;
  * hand-over    : a in frame f and b in frame f+1 of the same camera while the
                   probe is almost still (weak, low weight).
Per pair, samples are robustly averaged; a maximum-support spanning tree from
the reference marker gives T_ref<-k; links observed in co-visible frames are
then refined by bundle adjustment (multi-frame reprojection). The four-sided
probe geometry is used as a consistency check (angles between marker normals
should be close to multiples of 90°).
Only unambiguous single-marker poses (IPPE error ratio below threshold) are used.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from ..common.aruco import marker_object_points
from .geometry import apply, inv, robust_mean, rot_angle_deg, to_rt, to_T
from .observations import StreamObs, ippe_candidates

WEIGHTS = {"covisible": 1.0, "covisible_klt": 0.3, "cross_camera": 0.5, "handover": 0.2}


def _poses(obs: StreamObs, length: float, amb_ratio: float, min_side: float, sources=(0, 1, 2)):
    """frame -> {id: [T_cam<-marker candidates]}: one candidate if unambiguous, both IPPE
    solutions otherwise (the right one is chosen later by consistency)."""
    out, klt = {}, {}
    for f, markers in obs.by_frame(sources).items():
        for mid, (c, src) in markers.items():
            side = float(np.mean(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)))
            if side < min_side:
                continue
            sols, ratio = ippe_candidates(c, obs.K, obs.dist, length)
            out.setdefault(f, {})[mid] = [sols[0][0]] if ratio <= amb_ratio else [T for T, _ in sols]
            if src == 2:
                klt.setdefault(f, set()).add(mid)
    return out, klt


def _dist(Ta, Tb) -> float:
    return rot_angle_deg(Ta[:3, :3], Tb[:3, :3]) + np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) / 2.0


def resolve(samples: list[tuple[list[np.ndarray], str]]) -> tuple[np.ndarray | None, dict]:
    """Robust consensus over samples that may carry 2-4 candidate transforms each."""
    singles = [c[0] for c, _ in samples if len(c) == 1]
    if len(singles) >= 3:
        init, _ = robust_mean(singles)
    else:
        allc = [T for c, _ in samples for T in c]
        if not allc:
            return None, {"n": 0}
        support = [sum(1 for U in allc if _dist(T, U) < 15.0) for T in allc]
        init = allc[int(np.argmax(support))]
    est = init
    for _ in range(2):
        chosen, w = [], []
        for c, kind in samples:
            k = int(np.argmin([_dist(T, est) for T in c]))
            chosen.append(c[k])
            w.append(WEIGHTS[kind] * (1.0 if len(c) == 1 else 0.5))
        est, stats = robust_mean(chosen, w)
        if est is None:
            return None, stats
    stats["ambiguous_samples"] = int(sum(1 for c, _ in samples if len(c) > 1))
    return est, stats


def collect_links(obs_list: list[StreamObs], *, length: float, amb_ratio: float = 0.6, min_side: float = 15.0,
                  sync_tol_s: float = 0.010, handover_max_dt: float = 0.040, handover_still_mm: float = 2.0) -> tuple[dict, dict, dict]:
    poses, klt = {}, {}
    for o in obs_list:
        allp, k = _poses(o, length, amb_ratio, min_side)
        klt[(o.session, o.name)] = k
        # detections only (no KLT) for hand-over, extrinsics, cross-camera and bundle adjustment
        poses[(o.session, o.name)] = {f: {m: v for m, v in mk.items() if m not in k.get(f, set())} for f, mk in allp.items()}
        poses[(o.session, o.name)] = {f: mk for f, mk in poses[(o.session, o.name)].items() if mk}
        poses[("klt",) + (o.session, o.name)] = allp
    samples: dict[tuple[int, int], list] = {}

    def add(a, b, Ta_list, Tb_list, kind, mid=None):
        """Ta_list: candidates T_X<-a, Tb_list: candidates T_X<-b (same frame X); mid: optional T between frames."""
        M = np.eye(4) if mid is None else mid
        cands = [inv(Ta) @ M @ Tb for Ta in Ta_list for Tb in Tb_list]
        if len(cands) > 4:
            return
        if a > b:
            a, b, cands = b, a, [inv(T) for T in cands]
        samples.setdefault((a, b), []).append((cands, kind))

    # co-visible (including KLT-propagated markers, with lower weight)
    for o in obs_list:
        fr = poses[("klt", o.session, o.name)]
        kf = klt[(o.session, o.name)]
        for f, mk in fr.items():
            for a, b in combinations(sorted(mk), 2):
                kind = "covisible_klt" if ({a, b} & kf.get(f, set())) else "covisible"
                add(a, b, mk[a], mk[b], kind)
    # hand-over (same camera, consecutive frames, probe nearly still)
    for o in obs_list:
        fr = poses[(o.session, o.name)]
        frames = sorted(fr)
        for f0, f1 in zip(frames[:-1], frames[1:]):
            if f1 - f0 != 1 or abs(o.t_ref_frames[f1] - o.t_ref_frames[f0]) > handover_max_dt:
                continue
            m0, m1 = fr[f0], fr[f1]
            common = set(m0) & set(m1)
            only0, only1 = set(m0) - set(m1), set(m1) - set(m0)
            if not only0 or not only1:
                continue
            # stillness: if a common marker exists, require small motion; otherwise use frame f0-1
            still = True
            if common:
                c = next(iter(common))
                still = np.linalg.norm(m0[c][0][:3, 3] - m1[c][0][:3, 3]) < handover_still_mm
            elif f0 - 1 in fr and set(fr[f0 - 1]) & only0:
                a = next(iter(set(fr[f0 - 1]) & only0))
                still = np.linalg.norm(fr[f0 - 1][a][0][:3, 3] - m0[a][0][:3, 3]) < handover_still_mm
            else:
                still = False
            if still:
                for a in only0:
                    for b in only1:
                        add(a, b, m0[a], m1[b], "handover")
    # cross-camera: extrinsics per session and camera pair, then simultaneous links
    extrinsics = {}
    by_session: dict[str, list[StreamObs]] = {}
    for o in obs_list:
        by_session.setdefault(o.session, []).append(o)
    for ses, lst in by_session.items():
        for A, B in combinations(lst, 2):
            if not (A.synced and B.synced):
                continue
            pa, pb = poses[(ses, A.name)], poses[(ses, B.name)]
            fa = np.array(sorted(pa))
            fb = np.array(sorted(pb))
            if not len(fa) or not len(fb):
                continue
            ta, tb = A.t_ref(fa), B.t_ref(fb)
            j = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
            j = np.where(np.abs(tb[j - 1] - ta) < np.abs(tb[j] - ta), j - 1, j)
            ok = np.abs(tb[j] - ta) <= sync_tol_s
            matches = [(int(fa[k]), int(fb[j[k]])) for k in np.where(ok)[0]]
            ext_samples = []
            for f_a, f_b in matches:
                for m in set(pa[f_a]) & set(pb[f_b]):
                    if len(pa[f_a][m]) == 1 and len(pb[f_b][m]) == 1:     # unambiguous only
                        ext_samples.append(pa[f_a][m][0] @ inv(pb[f_b][m][0]))   # T_A<-B
            T_AB, stats = robust_mean(ext_samples, rot_thr_deg=8.0, trans_thr_mm=30.0)
            if T_AB is None or stats.get("inliers", 0) < 10:
                continue
            extrinsics[f"{ses}:{A.name}<-{B.name}"] = {"T": T_AB.tolist(), **stats, "matched_instants": len(matches)}
            for f_a, f_b in matches:
                for a in pa[f_a]:
                    for b in pb[f_b]:
                        if a != b:
                            add(a, b, pa[f_a][a], pb[f_b][b], "cross_camera", mid=T_AB)
    # average per pair
    links = {}
    for (a, b), lst in samples.items():
        T, stats = resolve(lst)
        if T is None:
            continue
        kinds = {k: sum(1 for _, kk in lst if kk == k) for k in WEIGHTS}
        links[(a, b)] = {"T": T, **stats, "samples": kinds}
    return links, extrinsics, poses


def spanning_tree(links: dict, ids: list[int], ref: int, min_weight: float = 3.0) -> dict[int, dict]:
    """Prim's algorithm on -support: T_ref<-k for every reachable marker."""
    def link(a, b):
        if (a, b) in links:
            return links[(a, b)]["T"], links[(a, b)]
        if (b, a) in links:
            return inv(links[(b, a)]["T"]), links[(b, a)]
        return None, None

    placed = {ref: {"T": np.eye(4), "path": [ref], "weight": np.inf}}
    while True:
        best = None
        for a in placed:
            for b in ids:
                if b in placed:
                    continue
                T, L = link(a, b)
                if T is None or L.get("weight", 0) < min_weight:
                    continue
                if best is None or L["weight"] > best[3]["weight"]:
                    best = (a, b, T, L)
        if best is None:
            break
        a, b, T, L = best
        placed[b] = {"T": placed[a]["T"] @ T, "path": placed[a]["path"] + [b], "weight": min(placed[a]["weight"], L["weight"])}
    return placed


def bundle_adjust(placed: dict, obs_list: list[StreamObs], poses: dict, *, length: float, ref: int,
                  max_frames: int = 400) -> tuple[dict, dict]:
    """Refine T_ref<-k (k != ref) using every co-visible frame of calibrated cameras."""
    movable = [k for k in placed if k != ref]
    frames = []
    for o in obs_list:
        fr = poses[(o.session, o.name)]
        for f, mk in fr.items():
            ids = [m for m in mk if m in placed]
            if len(ids) >= 2:
                frames.append((o, f, ids))
    if not movable or not frames:
        return placed, {"frames": 0}
    if len(frames) > max_frames:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, max_frames).astype(int)]
    obj = marker_object_points(length).astype(float)
    corners = {}
    for o, f, ids in frames:
        bf = o.by_frame((0, 1)).get(f, {})
        corners[(o.session, o.name, f)] = {m: bf[m][0].astype(float) for m in ids if m in bf}

    def unpack(x):
        maps = {ref: np.eye(4)}
        for k, m in enumerate(movable):
            maps[m] = to_T(x[6 * k:6 * k + 3], x[6 * k + 3:6 * k + 6])
        off = 6 * len(movable)
        cams = [to_T(x[off + 6 * i:off + 6 * i + 3], x[off + 6 * i + 3:off + 6 * i + 6]) for i in range(len(frames))]
        return maps, cams

    x0 = []
    for m in movable:
        r, t = to_rt(placed[m]["T"])
        x0 += list(r) + list(t)
    for o, f, ids in frames:
        m0 = ids[0]
        cands = [T @ inv(placed[m0]["T"]) for T in poses[(o.session, o.name)][f][m0]]
        # pick the candidate that best explains the other markers of the frame
        others = [m for m in ids if m != m0]
        T_cam_ref = min(cands, key=lambda C: sum(min(_dist(C @ placed[m]["T"], P) for P in poses[(o.session, o.name)][f][m]) for m in others))
        r, t = to_rt(T_cam_ref)
        x0 += list(r) + list(t)
    import cv2

    def resid(x):
        maps, cams = unpack(x)
        res = []
        for (o, f, ids), Tc in zip(frames, cams):
            cs = corners[(o.session, o.name, f)]
            for m, c in cs.items():
                P = apply(Tc @ maps[m], obj)
                proj, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), o.K, o.dist)
                res.append((proj.reshape(-1, 2) - c).ravel())
        return np.concatenate(res)

    r0 = resid(np.array(x0))
    sol = least_squares(resid, np.array(x0), loss="huber", f_scale=1.0, max_nfev=200)
    maps, _ = unpack(sol.x)
    out = dict(placed)
    for m in movable:
        moved_deg = rot_angle_deg(placed[m]["T"][:3, :3], maps[m][:3, :3])
        moved_mm = float(np.linalg.norm(placed[m]["T"][:3, 3] - maps[m][:3, 3]))
        out[m] = {**placed[m], "T": maps[m], "ba_change_deg": moved_deg, "ba_change_mm": moved_mm}
    return out, {"frames": len(frames), "rms_before_px": float(np.sqrt(np.mean(r0 ** 2))),
                 "rms_after_px": float(np.sqrt(np.mean(sol.fun ** 2)))}


def cross_section(geo: dict) -> dict:
    """Rough probe cross-section from the marker centres (four-sided probe)."""
    adj = [g["centre_in_ref_mm"] for g in geo.values() if g["relation"] == "adjacent face"]
    opp = [g["centre_in_ref_mm"] for g in geo.values() if g["relation"] == "opposite face"]
    out = {}
    if len(adj) >= 2:
        out["width_between_adjacent_faces_mm"] = float(abs(adj[0][0] - adj[1][0]))
    if opp:
        out["depth_ref_to_opposite_face_mm"] = float(abs(opp[0][2]))
    return out


def geometry_check(placed: dict, ref: int) -> dict:
    """Angle between each marker normal and the reference normal (expect ~90° or ~180°
    on a four-sided probe) and marker centre positions in the reference frame."""
    out = {}
    for k, v in placed.items():
        if k == ref:
            continue
        T = v["T"]
        ang = float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))  # z_ref . z_k
        nearest = min((90.0, 180.0), key=lambda a: abs(a - ang))
        out[int(k)] = {"normal_angle_deg": ang, "expected_deg": nearest, "deviation_deg": abs(ang - nearest),
                       "relation": "adjacent face" if nearest == 90.0 else "opposite face",
                       "centre_in_ref_mm": T[:3, 3].tolist()}
    return out
