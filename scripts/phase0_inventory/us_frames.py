"""Unique-frame detection on the US screen capture.

The capture runs at 60 fps while the scanner refreshes at ~14 Hz, so most
captured frames are duplicates. A frame is "new" when its mean absolute
difference from the previous captured frame, inside the sector mask, is above
an automatic (Otsu on log-difference) threshold.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..common.config import Config
from ..common.io import save_json, write_csv
from ..common.streams import Stream
from ..common.video import iter_frames
from . import us_geometry

WORK_WIDTH = 960


def frame_differences(stream: Stream, mask: np.ndarray | None) -> np.ndarray:
    m = None
    prev = None
    diffs = []
    for _, _, img in iter_frames(stream.video, gray=True, width=WORK_WIDTH):
        if m is None and mask is not None:
            m = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        x = img.astype(np.int16)
        if prev is None:
            diffs.append(np.inf)
        else:
            d = np.abs(x - prev)
            diffs.append(float(d[m].mean() if m is not None else d.mean()))
        prev = x
    return np.asarray(diffs)


def classify(diffs: np.ndarray) -> tuple[np.ndarray, float]:
    finite = np.isfinite(diffs)
    ld = np.log10(diffs[finite] + 1e-3)
    l8 = np.clip((ld - ld.min()) / max(np.ptp(ld), 1e-9) * 255, 0, 255).astype(np.uint8)
    thr8, _ = cv2.threshold(l8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = 10 ** (ld.min() + thr8 / 255 * np.ptp(ld)) - 1e-3
    is_new = ~finite | (diffs > thr)
    return is_new, float(thr)


def run(cfg: Config, stream: Stream, session: str) -> dict:
    geo = us_geometry.load(cfg, session)
    if geo is None:
        print(f"[{session}] US geometry missing, computing it first")
        us_geometry.run(cfg, stream, session)
        geo = us_geometry.load(cfg, session)
    _, mask = geo
    diffs = frame_differences(stream, mask)
    t = stream.abs_times
    n = min(len(t), len(diffs))
    diffs, t = diffs[:n], t[:n]
    is_new, thr = classify(diffs)
    tn = t[is_new]
    dt = np.diff(tn)
    summary = {
        "video": str(stream.video),
        "n_captured": int(n),
        "n_unique": int(is_new.sum()),
        "capture_fps": float((n - 1) / (t[-1] - t[0])),
        "imaging_rate_hz": float(1.0 / np.median(dt)) if len(dt) else None,
        "imaging_rate_mean_hz": float((len(tn) - 1) / (tn[-1] - tn[0])) if len(tn) > 1 else None,
        "diff_threshold": thr,
        "max_gap_s": float(dt.max()) if len(dt) else None,
    }
    out = cfg.out("phase0_inventory", "us_frames")
    write_csv(out / f"{session}.csv", ["frame", "unix_time", "diff", "is_new"],
              ((i, f"{t[i]:.6f}", f"{diffs[i]:.4f}", int(is_new[i])) for i in range(n)))
    save_json(out / f"{session}.json", summary)
    _plot(out / f"{session}.png", t, diffs, is_new, thr)
    return summary


def _plot(path, t, diffs, is_new, thr):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(11, 5))
    tt = t - t[0]
    d = np.where(np.isfinite(diffs), diffs, np.nan)
    ax[0].semilogy(tt, d, ".", ms=2, color="gray")
    ax[0].semilogy(tt[is_new], d[is_new], ".", ms=3, color="tab:red", label="new frame")
    ax[0].axhline(thr, color="k", lw=0.8)
    ax[0].set_ylabel("mean |ΔI| in sector")
    ax[0].legend(loc="upper right")
    tn = tt[is_new]
    ax[1].plot(tn[1:], 1 / np.diff(tn), ".", ms=3)
    ax[1].set_ylabel("instant. imaging rate [Hz]")
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylim(0, 40)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
