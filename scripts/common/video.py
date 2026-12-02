"""Video reading with PyAV: exact per-frame timestamps (iPhone clips are VFR),
container metadata (creation date, device model) and fast down-scaled decoding.

Frames are returned exactly as stored in the file, i.e. WITHOUT applying the
display rotation (iPhone clips carry a 180° display matrix). All pixel
coordinates in the project (intrinsics, detections, ...) use this convention.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import av
import numpy as np


@dataclass
class VideoInfo:
    path: str
    codec: str
    width: int
    height: int
    n_frames: int
    duration_s: float
    avg_fps: float
    variable_frame_rate: bool | None
    creation_time_unix: float | None   # start of recording (QuickTime creationdate), 1 s resolution
    creation_time_iso: str | None
    device_model: str | None
    rotation_deg: float | None
    pix_fmt: str | None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _parse_creation(meta: dict) -> tuple[float | None, str | None]:
    for key, fmts in (
        ("com.apple.quicktime.creationdate", ("%Y-%m-%dT%H:%M:%S%z",)),
        ("creation_time", ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ")),
    ):
        s = meta.get(key)
        if not s:
            continue
        for fmt in fmts:
            try:
                dt = datetime.strptime(s, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.timestamp(), s
            except ValueError:
                pass
    return None, None


def _rotation(stream) -> float | None:
    try:  # PyAV >= 14 exposes side data on the stream
        sd = getattr(stream, "side_data", None)
        if sd:
            for k, v in dict(sd).items():
                if "DISPLAY" in str(k).upper():
                    m = np.frombuffer(bytes(v), dtype="<i4")[:9].reshape(3, 3) / 65536.0
                    return float(np.degrees(np.arctan2(m[0, 1], m[0, 0])))
    except Exception:
        pass
    return None


def probe(path: str | Path, count_frames: bool = True) -> VideoInfo:
    """Read container/stream metadata. If `count_frames`, packets are demuxed
    (no decoding) to get the exact frame count and detect VFR."""
    path = str(path)
    with av.open(path) as c:
        s = c.streams.video[0]
        meta = {**dict(c.metadata), **dict(s.metadata)}
        t_unix, t_iso = _parse_creation(meta)
        n = s.frames or 0
        vfr = None
        dur = float(c.duration / av.time_base) if c.duration else 0.0
        if count_frames:
            pts = packet_times(path)
            n = len(pts)
            if n > 2:
                d = np.diff(pts)
                vfr = bool(np.std(d) > 0.05 * np.median(d))
                dur = float(pts[-1] - pts[0] + np.median(d))
        fps = float(s.average_rate) if s.average_rate else (n / dur if dur else 0.0)
        return VideoInfo(
            path=path,
            codec=s.codec_context.name,
            width=s.codec_context.width,
            height=s.codec_context.height,
            n_frames=int(n),
            duration_s=dur,
            avg_fps=fps,
            variable_frame_rate=vfr,
            creation_time_unix=t_unix,
            creation_time_iso=t_iso,
            device_model=meta.get("com.apple.quicktime.model"),
            rotation_deg=_rotation(s),
            pix_fmt=getattr(s.codec_context, "pix_fmt", None),
        )


def packet_pts_abs(path: str | Path) -> np.ndarray:
    """Absolute presentation times (s, stream time base) of all video frames, sorted."""
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        pts = [p.pts for p in c.demux(s) if p.pts is not None and p.size > 0]
    return np.sort(np.asarray(pts, dtype=np.float64)) * tb


def packet_times(path: str | Path) -> np.ndarray:
    """Presentation times (s, relative to the first frame) of all video frames,
    obtained by demuxing only (fast, no decoding)."""
    pts = packet_pts_abs(path)
    return pts - pts[0] if len(pts) else pts


def iter_frames(
    path: str | Path,
    *,
    gray: bool = True,
    width: int | None = None,
    every: int = 1,
    t_start: float | None = None,
    t_end: float | None = None,
    keyframes_only: bool = False,
    min_dt: float | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, t_rel_seconds, image) in presentation order.

    frame_index counts decoded frames from the start of the file (it matches
    the row of the per-frame CSV for the US / RealSense recordings).
    width: if given, frames are rescaled (keeping aspect) during conversion.
    every: yield one frame out of `every` (all frames are still decoded).
    keyframes_only: decode key frames only (≈1 per 0.8 s on iPhone clips,
        >10× faster; good for calibration). Indices then refer to the decoded
        subset and must not be matched to CSV rows — use the timestamps.
    min_dt: time-based sub-sampling: yield a frame only if at least min_dt
        seconds after the previously yielded one (no pixel conversion otherwise).
    """
    fmt = "gray" if gray else "bgr24"
    seek_pts = None
    if t_start is not None and t_start > 2.0:
        # jump to the key frame before t_start instead of decoding from the beginning;
        # frame indices are recovered from the demuxed presentation times
        seek_pts = packet_pts_abs(path)
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        if seek_pts is not None and len(seek_pts):
            target = seek_pts[0] + t_start - 1.0
            c.seek(int(target / float(s.time_base)), stream=s, backward=True, any_frame=False)
        if keyframes_only:
            s.codec_context.skip_frame = "NONKEY"
        W, H = s.codec_context.width, s.codec_context.height
        out_w = out_h = None
        if width and width < W:
            out_w = int(width)
            out_h = int(round(H * width / W / 2) * 2)
        t0 = None
        last = -np.inf
        for i, frame in enumerate(c.decode(s)):
            t = float(frame.time) if frame.time is not None else i / float(s.average_rate or 30)
            if seek_pts is not None and len(seek_pts):
                t0 = seek_pts[0]
                i = int(np.argmin(np.abs(seek_pts - t)))
            elif t0 is None:
                t0 = t
            tr = t - t0
            if t_start is not None and tr < t_start:
                continue
            if t_end is not None and tr > t_end:
                break
            if i % every:
                continue
            if min_dt is not None:
                if tr - last < min_dt:
                    continue
                last = tr
            if out_w:
                img = frame.reformat(width=out_w, height=out_h, format=fmt).to_ndarray()
            else:
                img = frame.to_ndarray(format=fmt)
            yield i, tr, img


def read_frame_at(path: str | Path, t_rel: float, gray: bool = False, width: int | None = None) -> np.ndarray | None:
    """Decode the first frame at or after t_rel seconds (slow, decodes from start)."""
    for _, _, img in iter_frames(path, gray=gray, width=width, t_start=t_rel):
        return img
    return None
