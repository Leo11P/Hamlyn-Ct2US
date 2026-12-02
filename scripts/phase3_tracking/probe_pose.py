"""Per-frame probe pose (frame of the reference marker) from all visible mapped markers."""
from __future__ import annotations

import cv2
import numpy as np

from ..common.aruco import marker_object_points
from .geometry import apply, inv, rot_angle_deg, to_rt, to_T
from .observations import StreamObs, ippe_candidates

# quality flags (bitmask)
F_DET, F_ROI, F_KLT, F_MULTI, F_AMBIG, F_HIGH_REPROJ, F_SMALL, F_OUTLIER, F_UNMAPPED, F_UNTRACKED, F_JUMP = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
FLAG_NAMES = {F_DET: "det", F_ROI: "roi", F_KLT: "klt", F_MULTI: "multi", F_AMBIG: "ambiguous", F_HIGH_REPROJ: "high_reproj",
              F_SMALL: "small", F_OUTLIER: "outlier", F_UNMAPPED: "unmapped_only", F_UNTRACKED: "untracked", F_JUMP: "jump"}


def flag_str(f: int) -> str:
    return "|".join(n for b, n in FLAG_NAMES.items() if f & b) or "-"


def estimate(obs: StreamObs, marker_map: dict[int, np.ndarray], *, length: float, amb_ratio: float = 0.6,
             reproj_max_px: float = 2.0, small_px: float = 15.0, continuity_s: float = 0.2) -> dict:
    """Returns per-frame arrays (length = number of frames of the stream)."""
    n = len(obs.t_ref_frames)
    obj = marker_object_points(length).astype(float)
    T_out = np.full((n, 4, 4), np.nan)
    flags = np.full(n, F_UNTRACKED, np.int32)
    rms = np.full(n, np.nan)
    amb = np.full(n, np.nan)
    nmk = np.zeros(n, np.int8)
    side = np.full(n, np.nan)
    ids_str = np.array([""] * n, dtype=object)
    bf = obs.by_frame()
    prev_T, prev_t = None, -np.inf
    for f in sorted(bf):
        if f >= n:
            continue
        mk = bf[f]
        mapped = {m: v for m, v in mk.items() if m in marker_map}
        if not mapped:
            flags[f] = F_UNTRACKED | F_UNMAPPED
            continue
        fl = 0
        srcs = {s for _, s in mapped.values()}
        fl |= (F_DET if 0 in srcs else 0) | (F_ROI if 1 in srcs else 0) | (F_KLT if srcs == {2} else 0)
        if len(mapped) > 1:
            fl |= F_MULTI
        # candidates from every marker (both IPPE solutions), expressed as T_cam<-probe
        cands = []
        best_ratio = 1.0
        for m, (c, s) in mapped.items():
            sols, ratio = ippe_candidates(c, obs.K, obs.dist, length)
            best_ratio = min(best_ratio, ratio)
            for T, e in sols:
                cands.append(T @ inv(marker_map[m]))
        # all object/image points through the map
        P = np.concatenate([apply(marker_map[m], obj) for m in mapped])
        I = np.concatenate([c for c, _ in mapped.values()]).astype(float)

        def reproj(T):
            r, t = to_rt(T)
            pr, _ = cv2.projectPoints(P, r, t, obs.K, obs.dist)
            return float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - I) ** 2, axis=1))))

        errs = np.array([reproj(T) for T in cands])
        if prev_T is not None and obs.t_ref_frames[f] - prev_t <= continuity_s and best_ratio > amb_ratio:
            # ambiguous: choose the candidate closest in rotation to the previous pose among the plausible ones
            plausible = np.where(errs <= max(errs.min() * 3, reproj_max_px))[0]
            k = min(plausible, key=lambda i: rot_angle_deg(cands[i][:3, :3], prev_T[:3, :3]))
        else:
            k = int(np.argmin(errs))
        r0, t0 = to_rt(cands[k])
        ok, r, t = cv2.solvePnP(P, I, obs.K, obs.dist, r0.reshape(3, 1), t0.reshape(3, 1), useExtrinsicGuess=True,
                                flags=cv2.SOLVEPNP_ITERATIVE)
        T = to_T(r, t) if ok else cands[k]
        e = reproj(T)
        if best_ratio > amb_ratio and len(mapped) == 1:
            fl |= F_AMBIG
        if e > reproj_max_px:
            fl |= F_HIGH_REPROJ
        sides = [float(np.mean(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1))) for c, _ in mapped.values()]
        if max(sides) < small_px:
            fl |= F_SMALL
        T_out[f], flags[f], rms[f], amb[f], nmk[f], side[f] = T, fl, e, best_ratio, len(mapped), max(sides)
        ids_str[f] = ",".join(str(m) for m in sorted(mapped))
        prev_T, prev_t = T, obs.t_ref_frames[f]
    return {"T": T_out, "flags": flags, "rms_px": rms, "ambiguity": amb, "n_markers": nmk, "side_px": side,
            "ids": ids_str, "t_ref": obs.t_ref_frames.copy()}
