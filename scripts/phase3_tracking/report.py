"""Plots and overlay videos for visual verification of the tracking."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..common.aruco import marker_object_points
from ..common.video import iter_frames
from .geometry import apply, to_rt
from .probe_pose import F_KLT, F_MULTI, F_OUTLIER, F_UNTRACKED


def coverage_plot(path: Path, session: str, tracks: dict[str, dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 0.8 * len(tracks) + 1.2))
    t0 = min(np.nanmin(tr["t_ref"]) for tr in tracks.values())
    cats = [("tracked (det/roi)", "tab:green"), ("tracked (KLT only)", "gold"), ("multi-marker", "tab:blue"),
            ("outlier / rejected", "tab:red"), ("smoothed valid", "black")]
    for row, (name, tr) in enumerate(tracks.items()):
        t = tr["t_ref"] - t0
        f = tr["flags"]
        tracked = (f & F_UNTRACKED) == 0
        sel = [tracked & ((f & F_KLT) == 0) & ((f & F_OUTLIER) == 0), tracked & ((f & F_KLT) > 0) & ((f & F_OUTLIER) == 0),
               tracked & ((f & F_MULTI) > 0), (f & F_OUTLIER) > 0, tr["valid_smooth"]]
        for k, ((lab, col), s) in enumerate(zip(cats, sel)):
            y = row + 0.15 * (k - 2)
            ax.plot(t[s], np.full(s.sum(), y), "|", color=col, ms=6, label=lab if row == 0 else None)
    ax.set_yticks(range(len(tracks)))
    ax.set_yticklabels(list(tracks))
    ax.set_xlabel("time on the reference (US) clock [s]")
    ax.set_title(f"{session}: probe tracking coverage", pad=30)
    ax.legend(ncol=5, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def trajectory_plot(path: Path, name: str, tr: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation

    t = tr["t_ref"] - np.nanmin(tr["t_ref"])
    raw_ok = tr["good_raw"]
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    v = tr["valid_smooth"]
    for k, lab in enumerate("xyz"):
        ax[0].plot(t[raw_ok], tr["T"][raw_ok, k, 3], ".", ms=2, alpha=0.4, color=f"C{k}")
        y = np.where(v, tr["T_smooth"][:, k, 3], np.nan)          # NaN breaks the line at gaps
        ax[0].plot(t, y, "-", lw=1, color=f"C{k}", label=f"t{lab}")
    ax[0].set_ylabel("probe position in camera [mm]")
    ax[0].legend(fontsize=7)
    if v.any():
        eul = np.full((len(t), 3), np.nan)
        e = Rotation.from_matrix(tr["T_smooth"][v, :3, :3]).as_euler("xyz", degrees=True)
        eul[v] = np.degrees(np.unwrap(np.radians(e), axis=0))
        for k, lab in enumerate("xyz"):
            ax[1].plot(t, eul[:, k], "-", lw=1, label=f"r{lab}")
    ax[1].set_ylabel("Euler xyz [deg] (smoothed)")
    ax[1].set_xlabel("time [s]")
    ax[1].legend(fontsize=7)
    ax[0].set_title(f"{name}: raw (dots) and smoothed (lines) probe pose")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def overlay_video(path: Path, obs, det_by_frame: dict, track: dict, marker_map: dict, length: float,
                  width: int = 960, t_end: float | None = None) -> None:
    W, H = obs.stream.info.width, obs.stream.info.height
    s = width / W
    out_h = int(round(H * s / 2) * 2)
    fps = obs.stream.info.avg_fps or 30
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, out_h))
    obj = marker_object_points(length).astype(float)
    axis = np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0], [0, 0, 20]], float)
    colors = {0: (0, 255, 0), 1: (255, 200, 0), 2: (0, 220, 255)}
    for i, tr, img in iter_frames(obs.stream.video, gray=False, t_end=t_end):
        img = cv2.resize(img, (width, out_h), interpolation=cv2.INTER_AREA)
        for mid, (c, src) in det_by_frame.get(i, {}).items():
            cv2.polylines(img, [np.round(c * s).astype(np.int32)], True, colors[src], 1)
            cv2.putText(img, f"{mid}", tuple(np.round(c[0] * s).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[src], 1)
        if i < len(track["valid_smooth"]) and track["valid_smooth"][i]:
            T = track["T_smooth"][i]
            r, t = to_rt(T)
            p, _ = cv2.projectPoints(axis, r, t, obs.K, obs.dist)
            p = np.round(p.reshape(-1, 2) * s).astype(int)
            for k, col in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
                cv2.line(img, tuple(p[0]), tuple(p[k]), col, 2)
            for m, Tm in marker_map.items():  # mapped marker outlines (predicted)
                q, _ = cv2.projectPoints(apply(Tm, obj), r, t, obs.K, obs.dist)
                cv2.polylines(img, [np.round(q.reshape(-1, 2) * s).astype(np.int32)], True, (255, 0, 255), 1)
        state = "SMOOTH OK" if (i < len(track["valid_smooth"]) and track["valid_smooth"][i]) else "no pose"
        cv2.putText(img, f"{obs.name}  f{i}  {state}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        vw.write(img)
    vw.release()
