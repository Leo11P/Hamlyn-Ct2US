"""Scan DATA/: metadata of every video/CSV/volume, absolute time intervals and a timeline plot."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..common.config import Config
from ..common.io import read_csv_columns, save_json
from ..common.streams import entry_paths
from ..common.video import probe

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}
MIN_BYTES = 10_000  # smaller files are failed/empty recordings


def _fmt(t: float | None) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M:%S.%f")[:-3] if t else "-"


def _session_lookup(cfg: Config) -> dict[str, tuple[str, str]]:
    lut = {}
    for sname, s in cfg.sessions.items():
        for stream, entry in s.get("streams", {}).items():
            video, _ = entry_paths(cfg, entry)
            lut[str(video.resolve())] = (sname, stream)
    return lut


def scan(cfg: Config) -> dict:
    root = cfg.data_dir
    if not root.exists():
        raise SystemExit(f"DATA folder not found: {root}")
    lut = _session_lookup(cfg)
    csv_lut = {}
    for s in cfg.sessions.values():
        for entry in s.get("streams", {}).values():
            v, c = entry_paths(cfg, entry)
            if c is not None:
                csv_lut[str(v.resolve())] = c
    items = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "_preview" in str(p):
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        ext = p.suffix.lower()
        size = p.stat().st_size
        entry: dict = {"file": rel, "bytes": size}
        if ext in VIDEO_EXT:
            entry["type"] = "video"
            if size < MIN_BYTES:
                entry["status"] = "empty"
            else:
                try:
                    info = probe(p)
                    entry.update(info.as_dict())
                    entry.pop("path", None)
                    csv = csv_lut.get(str(p.resolve()), p.with_suffix(".csv"))
                    if csv.exists():
                        cols = read_csv_columns(csv)
                        t = cols.get("unix_time")
                        if t is not None and len(t):
                            entry["csv_rows"] = int(len(t))
                            entry["t_start"] = float(t[0])
                            entry["t_end"] = float(t[-1])
                            entry["csv_rate_hz"] = float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 else None
                            entry["clock"] = "csv unix_time"
                    elif info.creation_time_unix:
                        entry["t_start"] = info.creation_time_unix
                        entry["t_end"] = info.creation_time_unix + info.duration_s
                        entry["clock"] = "quicktime creationdate (1 s resolution)"
                    entry["status"] = "ok"
                except Exception as e:  # unreadable / still syncing
                    entry["status"] = f"error: {e}"
            s = lut.get(str(p.resolve()))
            if s:
                entry["session"], entry["stream"] = s
        elif ext == ".csv":
            continue  # reported with its video
        elif rel.endswith(".nii.gz") or ext in (".nii", ".nrrd"):
            entry["type"] = "volume"
            entry.update(_nifti_header(p))
        else:
            entry["type"] = "other"
        items.append(entry)
    return {"data_dir": str(root), "generated": datetime.now().isoformat(timespec="seconds"), "files": items}


def _nifti_header(p: Path) -> dict:
    import gzip
    import struct

    try:
        op = gzip.open if p.name.endswith(".gz") else open
        with op(p, "rb") as f:
            h = f.read(352)
        dim = struct.unpack("<8h", h[40:56])
        pix = struct.unpack("<8f", h[76:108])
        dtype = struct.unpack("<h", h[70:72])[0]
        n = dim[0]
        return {"shape": list(dim[1 : 1 + n]), "spacing_mm": [round(x, 4) for x in pix[1 : 1 + n]], "nifti_datatype": dtype}
    except Exception as e:
        return {"status": f"error: {e}"}


def write_reports(cfg: Config, inv: dict) -> list[Path]:
    out_json = save_json(cfg.out("phase0_inventory", "inventory.json"), inv)
    lines = [
        "# Data inventory",
        "",
        f"Data folder: `{inv['data_dir']}`  ",
        f"Generated: {inv['generated']}",
        "",
        "| file | status | session/stream | res | frames | dur [s] | fps | VFR | start (UTC) | end (UTC) | clock |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in inv["files"]:
        if e.get("type") != "video":
            continue
        ses = f"{e.get('session', '')}/{e.get('stream', '')}" if e.get("session") else ""
        res = f"{e.get('width', '')}x{e.get('height', '')}" if e.get("width") else ""
        lines.append(
            f"| {e['file']} | {e.get('status', '')} | {ses} | {res} | {e.get('n_frames', '')} | "
            f"{e.get('duration_s', 0):.1f} | {e.get('avg_fps', 0):.2f} | {e.get('variable_frame_rate', '')} | "
            f"{_fmt(e.get('t_start'))} | {_fmt(e.get('t_end'))} | {e.get('clock', '')} |"
        )
    vols = [e for e in inv["files"] if e.get("type") == "volume"]
    if vols:
        lines += ["", "## Volumes", ""]
        for v in vols:
            lines.append(f"- `{v['file']}`: shape {v.get('shape')}, spacing {v.get('spacing_mm')} mm")
    out_md = cfg.out("phase0_inventory", "inventory.md")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_png = _timeline(cfg, inv)
    return [out_json, out_md, out_png]


def _timeline(cfg: Config, inv: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vids = [e for e in inv["files"] if e.get("type") == "video" and e.get("t_start")]
    vids.sort(key=lambda e: e["t_start"])
    t0 = min(e["t_start"] for e in vids)
    colors = {"Ultrasound": "tab:red", "realsense": "tab:blue", "iOS": "tab:green"}
    fig, ax = plt.subplots(figsize=(12, 0.35 * len(vids) + 1.5))
    for k, e in enumerate(vids):
        c = next((v for key, v in colors.items() if key in e["file"]), "tab:gray")
        ax.barh(k, e["t_end"] - e["t_start"], left=e["t_start"] - t0, color=c, alpha=0.8)
        label = Path(e["file"]).name + (f"  [{e['session']}/{e['stream']}]" if e.get("session") else "")
        ax.text(e["t_end"] - t0 + 3, k, label, va="center", fontsize=7)
    ax.set_yticks([])
    ax.set_xlabel(f"seconds since {_fmt(t0)} UTC (nominal clocks, not yet synchronised)")
    ax.set_title("Recording timeline")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = cfg.out("phase0_inventory", "timeline.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
