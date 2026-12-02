"""Frame correspondence table on the reference clock."""
from __future__ import annotations

import numpy as np

from ..common.config import Config
from ..common.io import read_csv_columns, write_csv
from ..common.streams import Stream


def build(cfg: Config, session: str, streams: dict[str, Stream], sync: dict) -> tuple[str, dict]:
    ref = sync["reference"]
    offs = {k: (v["offset_s"] if v.get("offset_s") is not None else np.nan) for k, v in sync["offsets"].items()}
    t_ref_all = streams[ref].abs_times + offs.get(ref, 0.0)
    ref_idx = np.arange(len(t_ref_all))
    if ref == "us":
        csv = cfg.out("phase0_inventory", "us_frames", f"{session}.csv", mkdir=False)
        if csv.exists():
            is_new = read_csv_columns(csv)["is_new"].astype(bool)[: len(t_ref_all)]
            ref_idx = ref_idx[is_new]
    t_ref = t_ref_all[ref_idx]
    cols = {f"{ref}_frame": ref_idx, "t_ref": t_ref}
    stats = {}
    for name, st in streams.items():
        if name == ref:
            continue
        o = offs.get(name, np.nan)
        if not np.isfinite(o):
            print(f"[warn] no offset for {name}: skipped in the table")
            continue
        t = st.abs_times + o
        j = np.clip(np.searchsorted(t, t_ref), 1, len(t) - 1)
        j = np.where(np.abs(t[j - 1] - t_ref) < np.abs(t[j] - t_ref), j - 1, j)
        dt = t[j] - t_ref
        period = np.median(np.diff(t))
        valid = np.abs(dt) <= period
        cols[f"{name}_frame"] = np.where(valid, j, -1)
        cols[f"{name}_dt_ms"] = dt * 1000
        stats[name] = {"frame_period_ms": float(period * 1000), "valid_fraction": float(valid.mean()),
                       "abs_dt_ms_median": float(np.median(np.abs(dt[valid])) * 1000) if valid.any() else None}
    header = list(cols)
    n = len(t_ref)
    rows = ([(f"{cols[h][i]:.6f}" if h == "t_ref" else (f"{cols[h][i]:.2f}" if h.endswith("_ms") else int(cols[h][i])))
             for h in header] for i in range(n))
    out = cfg.out("phase2_temporal_sync", session, "frame_table.csv")
    write_csv(out, header, rows)
    return str(out), stats
