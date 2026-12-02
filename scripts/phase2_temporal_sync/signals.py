"""Per-stream 1-D activity signals used for synchronisation."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ..common.aruco import detect_markers, marker_detector, marker_side_px
from ..common.config import Config
from ..common.io import read_csv_columns
from ..common.streams import Stream
from ..common.video import iter_frames

DIFF_WIDTH = 320


def _out(cfg: Config, session: str, stream: str) -> Path:
    return cfg.out("phase2_temporal_sync", session, f"signal_{stream}.npz")


def us_signal(cfg: Config, st: Stream, session: str) -> dict:
    """Mean |ΔI| between consecutive *unique* US frames, inside the sector."""
    from ..phase0_inventory import us_frames, us_geometry

    geo = us_geometry.load(cfg, session)
    if geo is None:
        us_geometry.run(cfg, st, session)
        geo = us_geometry.load(cfg, session)
    _, mask = geo
    csv = cfg.out("phase0_inventory", "us_frames", f"{session}.csv", mkdir=False)
    if not csv.exists():
        us_frames.run(cfg, st, session)
    is_new = read_csv_columns(csv)["is_new"].astype(bool)
    t_abs = st.abs_times
    m = None
    prev = None
    t_out, v_out, inten = [], [], []
    for i, _, img in tqdm(iter_frames(st.video, gray=True, width=480), total=len(t_abs), desc=f"{session}/us", unit="fr"):
        if i >= len(is_new) or i >= len(t_abs):
            break
        if not is_new[i]:
            continue
        if m is None:
            m = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        x = cv2.GaussianBlur(img, (0, 0), 1.5).astype(np.float32)
        inten.append(float(x[m].mean()))
        if prev is not None:
            t_out.append(t_abs[i])
            v_out.append(float(np.abs(x - prev)[m].mean()))
        prev = x
    return {"t": np.asarray(t_out), "motion": np.asarray(v_out), "intensity": np.asarray(inten[1:])}


def camera_signal(st: Stream, session: str, *, markers: bool = False, marker_cfg: dict | None = None,
                  marker_width: int | None = None) -> dict:
    """Frame-difference rate (|ΔI|/Δt on a 320 px wide grey image) and, optionally,
    probe-marker centroid speed in marker-lengths per second (scale invariant)."""
    t_abs = st.abs_times
    use_csv = st.csv is not None
    W = st.info.width
    dec_w = None
    if markers:
        dec_w = min(W, marker_width or (1920 if W > 1920 else W))
    else:
        dec_w = DIFF_WIDTH
    det = marker_detector(marker_cfg["dictionary"]) if markers else None
    ids = set(marker_cfg["ids"]) if markers else None
    t0_abs = t_abs[0] if len(t_abs) else 0.0
    prev = None
    prev_t = None
    t_out, v_out = [], []
    mk_t, mk_c, mk_s = [], [], []
    for i, tr, img in tqdm(iter_frames(st.video, gray=True, width=dec_w), total=st.info.n_frames,
                           desc=f"{session}/{st.name}", unit="fr"):
        t = t_abs[i] if use_csv else t0_abs + tr
        if use_csv and i >= len(t_abs):
            break
        small = img if img.shape[1] == DIFF_WIDTH else cv2.resize(img, (DIFF_WIDTH, int(round(img.shape[0] * DIFF_WIDTH / img.shape[1]))), interpolation=cv2.INTER_AREA)
        x = cv2.GaussianBlur(small, (0, 0), 1.0).astype(np.float32)
        if prev is not None and t > prev_t:
            t_out.append(t)
            v_out.append(float(np.abs(x - prev).mean()) / (t - prev_t))
        prev, prev_t = x, t
        if markers:
            cs, _ = detect_markers(det, img, ids)
            if cs:
                scale = W / img.shape[1]
                mk_t.append(t)
                mk_c.append(np.mean([c.mean(0) for c in cs], axis=0) * scale)
                mk_s.append(np.mean([marker_side_px(c) for c in cs]) * scale)
    out = {"t": np.asarray(t_out), "motion": np.asarray(v_out)}
    if markers:
        mk_t, mk_c, mk_s = np.asarray(mk_t), np.asarray(mk_c), np.asarray(mk_s)
        if len(mk_t) > 2:
            dt = np.diff(mk_t)
            sp = np.linalg.norm(np.diff(mk_c, axis=0), axis=1) / (0.5 * (mk_s[1:] + mk_s[:-1])) / np.maximum(dt, 1e-6)
            ok = dt < 0.25
            out["marker_t"] = 0.5 * (mk_t[1:] + mk_t[:-1])[ok]
            out["marker_speed"] = sp[ok]
        out["marker_detect_t"] = mk_t
        out["marker_centroid"] = mk_c
    return out


def compute(cfg: Config, session: str, streams: dict[str, Stream], *, markers: bool = False) -> dict[str, Path]:
    paths = {}
    mcfg = cfg.section("probe_markers")
    for name, st in streams.items():
        if st.kind == "us":
            sig = us_signal(cfg, st, session)
        else:
            sig = camera_signal(st, session, markers=markers, marker_cfg=mcfg)
        p = _out(cfg, session, name)
        np.savez(p, **sig, stream=name, kind=st.kind, video=str(st.video))
        msg = f"[{session}/{name}] {len(sig['t'])} samples"
        if "marker_t" in sig:
            msg += f", {len(sig['marker_detect_t'])} marker detections"
        print(msg + f" -> {p}")
        paths[name] = p
    return paths


def load(cfg: Config, session: str, stream: str) -> dict | None:
    p = _out(cfg, session, stream)
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in d.files}
