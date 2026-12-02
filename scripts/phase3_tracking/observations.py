"""Load detections + intrinsics + synchronised clock of a (session, camera) stream,
and compute single-marker pose candidates (IPPE, both solutions)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..common.aruco import marker_object_points
from ..common.config import Config
from ..common.io import load_json
from ..common.streams import Stream, session_streams
from ..phase1_intrinsics import store as intr_store
from .detect import merge_parts

PHASE_DIR = "phase3_tracking"


def stream_dir(cfg: Config, session: str, name: str) -> Path:
    return cfg.out(PHASE_DIR, session, name)


def load_detections(cfg: Config, session: str, name: str) -> dict | None:
    d = stream_dir(cfg, session, name)
    full = d / "detections.npz"
    if full.exists():
        z = np.load(full)
        return {k: z[k] for k in z.files}
    parts = sorted(d.glob("detections_part_*.npz"))
    if parts:
        return merge_parts([{k: np.load(p)[k] for k in np.load(p).files} for p in parts])
    return None


def sync_offset(cfg: Config, session: str, name: str) -> tuple[float, bool]:
    p = cfg.out("phase2_temporal_sync", session, "sync.json", mkdir=False)
    if p.exists():
        o = load_json(p)["offsets"].get(name, {})
        if o.get("offset_s") is not None:
            return float(o["offset_s"]), True
    return 0.0, False


def intrinsics(cfg: Config, camera: str):
    p = cfg.out(intr_store.PHASE_DIR, f"{camera}.json", mkdir=False)
    if not p.exists():
        return None
    r = load_json(p)
    return np.array(r["K"], float), np.array(r["dist"], float), r


@dataclass
class StreamObs:
    session: str
    name: str
    stream: Stream
    det: dict
    K: np.ndarray | None
    dist: np.ndarray | None
    t_ref_frames: np.ndarray       # synchronised time of every frame (reference clock)
    synced: bool

    @property
    def calibrated(self) -> bool:
        return self.K is not None

    def t_ref(self, frames: np.ndarray) -> np.ndarray:
        f = np.clip(frames, 0, len(self.t_ref_frames) - 1)
        return self.t_ref_frames[f]

    def by_frame(self, sources=(0, 1, 2)) -> dict[int, dict[int, tuple[np.ndarray, int]]]:
        out: dict[int, dict] = {}
        m = np.isin(self.det["source"], sources)
        for f, i, c, s in zip(self.det["frame"][m], self.det["marker_id"][m], self.det["corners"][m], self.det["source"][m]):
            out.setdefault(int(f), {})[int(i)] = (c, int(s))
        return out


def load_stream_obs(cfg: Config, session: str, name: str, require_intrinsics: bool = False) -> StreamObs | None:
    st = session_streams(cfg, session, [name]).get(name)
    if st is None or st.kind == "us":
        return None
    det = load_detections(cfg, session, name)
    if det is None:
        return None
    intr = intrinsics(cfg, name)
    if intr is None and require_intrinsics:
        return None
    off, synced = sync_offset(cfg, session, name)
    return StreamObs(session, name, st, det, intr[0] if intr else None, intr[1] if intr else None,
                     st.abs_times + off, synced)


def ippe_candidates(corners: np.ndarray, K, dist, length: float):
    """Both IPPE solutions sorted by reprojection error: list of (T_cam<-marker, err_px), ratio e0/e1."""
    from .geometry import to_T

    obj = marker_object_points(length)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, corners.reshape(4, 1, 2).astype(np.float64), K, dist,
                                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
    errs = np.asarray(errs).ravel() if errs is not None else np.zeros(n)
    sols = sorted([(to_T(r, t), float(e)) for r, t, e in zip(rvecs, tvecs, errs)], key=lambda x: x[1])
    ratio = sols[0][1] / max(sols[1][1], 1e-9) if len(sols) > 1 else 0.0
    return sols, float(ratio)
