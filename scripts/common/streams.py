"""A *stream* is one recording inside a session (US screen, RealSense, iPhone).

Absolute time model (seconds, unix epoch):
  * us / realsense : per-frame `unix_time` column of the companion CSV
                     (written by the recording PC; the two PCs are NOT synced).
  * iphone         : QuickTime creationdate (1 s resolution) + per-frame PTS.
Phase 2 estimates the residual clock offset of every stream w.r.t. a reference.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .config import Config
from .io import read_csv_columns
from .video import packet_times, probe


@dataclass
class Stream:
    name: str          # "us" or a camera name
    kind: str          # "us" | "realsense" | "iphone"
    video: Path
    csv: Path | None

    @cached_property
    def info(self):
        return probe(self.video)

    @cached_property
    def abs_times(self) -> np.ndarray:
        """Absolute (nominal) time of every frame, in decode order."""
        if self.csv is not None:
            cols = read_csv_columns(self.csv)
            t = cols["unix_time"].astype(float)
            n = self.info.n_frames
            if n and len(t) != n:
                print(f"[warn] {self.video.name}: {n} video frames but {len(t)} CSV rows; truncating to the shorter")
                t = t[: min(n, len(t))]
            return t
        rel = packet_times(self.video)
        t0 = self.info.creation_time_unix
        if t0 is None:
            print(f"[warn] {self.video.name}: no creation date in metadata, absolute time starts at 0")
            t0 = 0.0
        return t0 + rel


def entry_paths(cfg: Config, entry) -> tuple[Path, Path | None]:
    """A session stream entry is either a path (video file, or stem shared by .mp4 + .csv)
    or a table {video = "...", csv = "..."}."""
    if isinstance(entry, dict):
        video = cfg.data_path(entry["video"])
        csv = cfg.data_path(entry["csv"]) if entry.get("csv") else None
        return video, csv
    p = cfg.data_path(entry)
    if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
        return p, p.with_suffix(".csv")
    return p.with_suffix(".mp4"), p.with_suffix(".csv")


def stream_from_entry(cfg: Config, name: str, entry) -> Stream:
    kind = "us" if name == "us" else cfg.camera(name).get("kind", "camera")
    video, csv = entry_paths(cfg, entry)
    if csv is not None and not csv.exists():
        if isinstance(entry, dict):
            raise SystemExit(f"Missing CSV for stream '{name}': {csv}")
        csv = None
    if not video.exists():
        raise SystemExit(f"Missing video for stream '{name}': {video}")
    return Stream(name=name, kind=kind, video=video, csv=csv)


def session_streams(cfg: Config, session: str, only: list[str] | None = None) -> dict[str, Stream]:
    entries = cfg.session(session).get("streams", {})
    out = {}
    for name, entry in entries.items():
        if only and name not in only:
            continue
        out[name] = stream_from_entry(cfg, name, entry)
    return out
