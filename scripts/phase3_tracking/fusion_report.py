"""Plots and mosaic video for the multi-camera fusion (phase 3b)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..common.aruco import marker_object_points
from ..common.video import iter_frames
from .fusion import _K
from .geometry import apply, inv, to_rt

CAM_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def cameras_3d(path: Path, names, ext, fused, mono_world: dict) -> None:
    """Top/side views of the camera centres + optical axes and the fused probe trajectory."""
    plt = _mpl()
    v = fused["valid_smooth"]
    P = fused["T_smooth"][v, :3, 3]
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, (i, j, lab) in zip(axs, [(0, 2, "x-z (top)"), (0, 1, "x-y (front)"), (2, 1, "z-y (side)")]):
        for c, (n, E) in enumerate(zip(names, ext)):
            if E is None:
                continue
            o = E[:3, 3]
            z = E[:3, 2] * 150
            ax.plot(o[i], o[j], "^", ms=10, color=CAM_COLORS[c], label=n)
            ax.annotate("", xy=(o[i] + z[i], o[j] + z[j]), xytext=(o[i], o[j]), arrowprops=dict(arrowstyle="->", color=CAM_COLORS[c]))
        for c, (n, Pm) in enumerate(mono_world.items()):
            ax.plot(Pm[:, i], Pm[:, j], ".", ms=1, alpha=0.25, color=CAM_COLORS[names.index(n)])
        if len(P):
            ax.plot(P[:, i], P[:, j], "-", lw=0.8, color="k", label="fused probe")
        ax.set_xlabel("xyz"[i] + " [mm]")
        ax.set_ylabel("xyz"[j] + " [mm]")
        ax.set_title(lab)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"World frame = {names[0]} camera. Dots: monocular tracks mapped to world; line: fused track")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def traces(path: Path, names, fused, mono_world_t: dict) -> None:
    plt = _mpl()
    t0 = np.nanmin(fused["t_ref"])
    fig, axs = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    v = fused["valid_smooth"]
    for k in range(3):
        for n, (t, P) in mono_world_t.items():
            axs[k].plot(t - t0, P[:, k], ".", ms=1.5, alpha=0.5, color=CAM_COLORS[names.index(n)], label=f"{n} (mono)" if k == 0 else None)
        y = np.where(v, fused["T_smooth"][:, k, 3], np.nan)
        axs[k].plot(fused["t_ref"] - t0, y, "-", lw=1, color="k", label="fused" if k == 0 else None)
        axs[k].set_ylabel(f"{'xyz'[k]} world [mm]")
        axs[k].grid(alpha=0.3)
    axs[0].legend(fontsize=7, ncol=4)
    nc = fused["n_cameras"]
    axs[3].plot(fused["t_ref"] - t0, nc, ".", ms=2)
    axs[3].set_ylabel("# cameras")
    axs[3].set_yticks([0, 1, 2, 3])
    axs[3].set_xlabel("time on the US clock [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def triangulation_hist(path: Path, tri: dict, per_cam_rms: dict) -> None:
    plt = _mpl()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    e = np.asarray(tri["edge_mm"])
    if len(e):
        axs[0].hist(e, bins=60, range=(tri["edge_true_mm"] - 6, tri["edge_true_mm"] + 6), color="tab:blue")
        axs[0].axvline(tri["edge_true_mm"], color="k", lw=1)
        axs[0].set_title(f"triangulated marker edges ({tri['markers_triangulated']} markers): median {np.median(e):.2f} mm (true {tri['edge_true_mm']})")
    axs[0].set_xlabel("edge length [mm]")
    for k, (n, v) in enumerate(per_cam_rms.items()):
        v = np.asarray(v)
        v = v[np.isfinite(v)]
        if len(v):
            axs[1].hist(v, bins=50, range=(0, 5), histtype="step", lw=1.5, label=f"{n} (median {np.median(v):.2f}px)")
    axs[1].set_xlabel("fused-pose reprojection error per camera [px]")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


class _Reader:
    def __init__(self, obs, width, t_start):
        self.obs = obs
        self.gen = iter_frames(obs.stream.video, gray=False, width=width,
                               t_start=None if t_start is None else max(0.0, t_start - 1.0))
        self.cur = None
        self.nxt = next(self.gen, None)

    def at(self, t):
        while self.nxt is not None and self.obs.t_ref_frames[min(self.nxt[0], len(self.obs.t_ref_frames) - 1)] <= t + 1e-3:
            self.cur = self.nxt
            self.nxt = next(self.gen, None)
        return self.cur


def mosaic_video(path: Path, streams, ext, f_scale, mmap, L, fused, inst_obs, *, panel_w: int = 640,
                 t_from: float | None = None, seconds: float | None = None) -> None:
    """Side-by-side video of all cameras with the FUSED probe pose re-projected in each one."""
    ref = streams[0]
    t_rel0 = ref.t_ref_frames[0]
    t_a = t_rel0 + (t_from or 0.0)
    t_b = t_a + seconds if seconds else ref.t_ref_frames[-1]
    readers = [_Reader(o, panel_w, (t_a - o.t_ref_frames[0]) if t_from else None) for o in streams]
    heights = [int(round(o.stream.info.height * panel_w / o.stream.info.width / 2) * 2) for o in streams]
    H = max(heights) + 30
    W = panel_w * len(streams)
    fps = 30.0
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    obj = marker_object_points(L).astype(float)
    axis = np.array([[0, 0, 0], [25, 0, 0], [0, 25, 0], [0, 0, 25]], float)
    by_frame = [o.by_frame() for o in streams]
    v = fused["valid_smooth"]
    tf = fused["t_ref"]
    for t in np.arange(t_a, t_b, 1.0 / fps):
        canvas = np.zeros((H, W, 3), np.uint8)
        k = int(np.argmin(np.abs(tf - t)))
        ok = v[k] and abs(tf[k] - t) < 0.05
        for c, (o, rd) in enumerate(zip(streams, readers)):
            fr = rd.at(t)
            if fr is None:
                continue
            i, _, img = fr
            img = img.copy()
            s = panel_w / o.stream.info.width
            K = _K(streams, c, f_scale)
            bf = by_frame[c].get(i, {})
            for m, (cc, src) in bf.items():
                col = (0, 255, 0) if src != 2 else (0, 220, 255)
                cv2.polylines(img, [np.round(cc * s).astype(np.int32)], True, col, 1)
            if ok and ext[c] is not None:
                T_cp = inv(ext[c]) @ fused["T_smooth"][k]
                r, tt = to_rt(T_cp)
                for m, Tm in mmap.items():
                    q, _ = cv2.projectPoints(apply(Tm, obj), r, tt, K, o.dist)
                    cv2.polylines(img, [np.round(q.reshape(-1, 2) * s).astype(np.int32)], True, (255, 0, 255), 1)
                p, _ = cv2.projectPoints(axis, r, tt, K, o.dist)
                p = np.round(p.reshape(-1, 2) * s).astype(int)
                for kk, col in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
                    cv2.line(img, tuple(p[0]), tuple(p[kk]), col, 2)
            canvas[30:30 + img.shape[0], c * panel_w:c * panel_w + img.shape[1]] = img
            cv2.putText(canvas, o.name, (c * panel_w + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        txt = f"t={t - t_rel0:6.2f}s  fused: {'OK (' + str(fused['n_cameras'][k]) + ' cam)' if ok else 'no pose'}"
        cv2.putText(canvas, txt, (W - 330, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255) if ok else (0, 0, 255), 1)
        vw.write(canvas)
    vw.release()
