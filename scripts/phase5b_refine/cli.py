"""Phase 5b - per-frame pose refinement and temporal smoothing of the CT overlay (sweep 2).

  smooth     robust temporal smoothing of the tracked US-image poses (outlier-rejecting local-linear
             regression on SE(3)); the bandwidth is chosen on the platform-plane residual only
             (independent of the vessel)
  register   local re-fit of the phase-5 CT<->world registration on the smoothed poses (lumen + platform)
             -> final per-frame T_ct<-image (us_frames_ct.npz), the input of the later phases
  per-frame  EXPERIMENTAL joint per-frame pose correction against the CT (lumen + platform + temporal prior).
             Not used for the final poses: on sweep 2 it overfits (see `validate`)
  validate   comparison of the variants + cross-validation of the per-frame correction
  overlay    CT lumen / plate cut on the US frames with the final poses (montage, agreement, video)
  run        smooth + register + validate + overlay

Examples:
  uv run refine run
  uv run refine overlay --video
"""
from __future__ import annotations

import argparse

import numpy as np

from ..common.config import Config, add_config_arg, load_config
from ..common.io import load_json, read_csv_columns, save_json, write_csv

PHASE = "phase5b_refine"
P5 = "phase5_registration"


def params(cfg: Config) -> dict:
    p = {"bandwidths_s": [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6], "rot_scale_mm_per_deg": 1.5, "biweight_c": 4.685,
         "sigma_lumen_mm": 1.5, "sigma_floor_mm": 2.0, "sigma_abs_deg": 4.0, "sigma_abs_mm": 8.0,
         "sigma_rw_deg": 15.0, "sigma_rw_mm": 30.0, "perframe_use_lumen": True}
    p.update(cfg.section("refine"))
    return p


def _session(cfg, a):
    return a.session if getattr(a, "session", None) not in (None, "all") else cfg.session_names("all")[0]


# ----------------------------------------------------------------------------- data
class Data:
    """Everything phases 4-5 produced that phase 6 needs, aligned on the posed US frames."""

    def __init__(self, cfg, session):
        from ..phase4_ct_calib import ct_io
        from ..phase5_registration import cli as C5
        from ..phase5_registration import register as RG
        from ..phase5_registration.us_segment import persistent_tracks

        rp = C5.rparams(cfg)
        self.reg = load_json(cfg.out(P5, session, "registration.json", mkdir=False))
        self.T_ct_world = np.array(self.reg["T_ct_world"])
        self.Tpi = np.array(self.reg["T_probe_image_refined"])
        w = np.load(cfg.out("phase4_probe_calib", session, "us_frames_world.npz", mkdir=False))
        v = w["valid"].astype(bool)
        self.frames = w["us_frame"][v].astype(int)
        self.t = w["t_ref"][v].astype(float)
        self.T_world_image = w["T_world_image"][v]
        lumen, A = ct_io.load_mask(cfg.out("phase4_ct", "lumen.nii.gz", mkdir=False))
        self.dist = RG.SurfaceDistance(lumen, A)
        pl = load_json(cfg.out(P5, "ct_plate.json", mkdir=False))
        self.plane = RG.Plane(pl["normal_mm"], pl["offset_mm"])
        c = read_csv_columns(cfg.out(P5, session, "us_lumen_components.csv", mkdir=False))
        fr = np.asarray(c["us_frame"], float).astype(int)
        comp = np.asarray(c["component"], float).astype(int)
        tid, keep = persistent_tracks(fr, *(np.asarray(c[k], float) for k in ("cx_mm", "cy_mm", "eq_diameter_mm")),
                                      max_gap=int(rp["track_max_gap"]), min_len=int(rp["track_min_len"]), min_diam_mm=float(rp["track_min_diam_mm"]))
        pts = np.load(cfg.out(P5, session, "us_lumen_points.npz", mkdir=False))
        tmap = {(a, b): t_ for a, b, t_, k in zip(fr, comp, tid, keep) if k}
        ptid = np.array([tmap.get((int(a), int(b)), -1) for a, b in zip(pts["us_frame"], pts["component"])])
        m = (ptid >= 0) & np.isin(pts["us_frame"], self.frames)
        self.lp, self.lf, self.ltrack = pts["image_mm"][m][:, :3], pts["us_frame"][m].astype(int), ptid[m]
        fl = np.load(cfg.out(P5, session, "us_floor_points.npz", mkdir=False))
        mf = np.isin(fl["us_frame"], self.frames)
        self.fp, self.ff = fl["image_mm"][mf][:, :3], fl["us_frame"][mf].astype(int)

    def idx(self, F):
        return np.searchsorted(self.frames, F)

    def T_ct_image(self, T_world_image=None, T_ct_world=None):
        Twi = self.T_world_image if T_world_image is None else T_world_image
        Tcw = self.T_ct_world if T_ct_world is None else T_ct_world
        # phase-4 poses already include the phase-4 calibration; the phase-5 calibration change (if any) is applied on the right
        Tpi0 = np.array(self.reg["T_probe_image_initial"])
        return Tcw[None] @ Twi @ (np.linalg.inv(Tpi0) @ self.Tpi)[None]

    def metrics(self, T: np.ndarray, lumen_mask=None) -> dict:
        lm = np.ones(len(self.lp), bool) if lumen_mask is None else lumen_mask
        i = self.idx(self.lf[lm])
        d = self.dist(np.einsum("nij,nj->ni", T[i, :3, :3], self.lp[lm]) + T[i, :3, 3])
        j = self.idx(self.ff)
        e = np.abs(self.plane(np.einsum("nij,nj->ni", T[j, :3, :3], self.fp) + T[j, :3, 3]))
        return {"lumen_median_mm": float(np.median(d)), "lumen_p90_mm": float(np.percentile(d, 90)),
                "lumen_within_3mm": float((d < 3).mean()), "lumen_within_5mm": float((d < 5).mean()),
                "floor_median_abs_mm": float(np.median(e)), "floor_p90_abs_mm": float(np.percentile(e, 90)), "floor_sd_mm": float(e.std())}


def _fmt(m: dict) -> str:
    return (f"floor |e| median {m['floor_median_abs_mm']:.2f} / p90 {m['floor_p90_abs_mm']:.1f} / sd {m['floor_sd_mm']:.1f} mm | "
            f"vessel median {m['lumen_median_mm']:.2f} mm, <3 mm {m['lumen_within_3mm']:.0%}, <5 mm {m['lumen_within_5mm']:.0%}")


# ----------------------------------------------------------------------------- smooth
def cmd_smooth(cfg, a):
    from .smooth import robust_smooth

    session = _session(cfg, a)
    p = params(cfg)
    D = Data(cfg, session)
    base = D.metrics(D.T_ct_image())
    print(f"[smooth] tracked poses        : {_fmt(base)}")
    rows, best = [], None
    for h in [0.0] + [float(x) for x in p["bandwidths_s"]]:
        Ts, rw = robust_smooth(D.t, D.T_world_image, h, rot_scale_mm_per_deg=float(p["rot_scale_mm_per_deg"]), c_biweight=float(p["biweight_c"]))
        m = D.metrics(D.T_ct_image(Ts))
        rows.append({"bandwidth_s": h, "rejected_frames": int((rw < 0.1).sum()), **m})
        # selection uses the platform residual only (p90, then sd): independent of the vessel
        key = (round(m["floor_p90_abs_mm"], 1), m["floor_sd_mm"])
        if h > 0 and (best is None or key < best[0]):
            best = (key, h, Ts, rw)
        print(f"[smooth] h = {h:4.2f} s, {int((rw < 0.1).sum()):3d} glitch frames rejected: {_fmt(m)}")
    _, h, Ts, rw = best
    d = cfg.out(PHASE, session)
    np.savez(d / "us_frames_world_smoothed.npz", us_frame=D.frames, t_ref=D.t, T_world_image=Ts, T_world_image_tracked=D.T_world_image,
             robust_weight=rw, bandwidth_s=h)
    write_csv(d / "smoothing_bandwidths.csv", list(rows[0].keys()), [list(r.values()) for r in rows])
    save_json(d / "smoothing.json", {"bandwidth_s": h, "selection": "min platform-residual p90 (then sd); vessel not used",
                                     "rejected_frames": D.frames[rw < 0.1].tolist(), "grid": rows})
    _plot_smoothing(d / "smoothing.png", D, Ts, rw, h)
    print(f"[smooth] chosen h = {h:.2f} s ({int((rw < 0.1).sum())} glitch frames) -> {d / 'us_frames_world_smoothed.npz'}")


def _plot_smoothing(path, D, Ts, rw, h):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation

    t = D.t - D.t[0]
    fig, axs = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
    for k, lab in enumerate("xyz"):
        axs[0].plot(t, D.T_world_image[:, k, 3], ".", ms=2, alpha=0.5)
        axs[0].plot(t, Ts[:, k, 3], "-", lw=1, label=lab)
    axs[0].set_ylabel("image origin, world [mm]")
    axs[0].legend(ncol=3)
    eu0 = Rotation.from_matrix(D.T_world_image[:, :3, :3]).as_euler("zyx", degrees=True)
    eu1 = Rotation.from_matrix(Ts[:, :3, :3]).as_euler("zyx", degrees=True)
    for k in range(3):
        axs[1].plot(t, np.unwrap(eu0[:, k], period=360), ".", ms=2, alpha=0.5)
        axs[1].plot(t, np.unwrap(eu1[:, k], period=360), "-", lw=1)
    axs[1].set_ylabel("orientation (zyx Euler) [deg]")
    for T, lab in ((D.T_ct_image(), "tracked"), (D.T_ct_image(Ts), f"smoothed (h = {h:.2f} s)")):
        j = D.idx(D.ff)
        e = D.plane(np.einsum("nij,nj->ni", T[j, :3, :3], D.fp) + T[j, :3, 3])
        fr = np.unique(D.ff)
        med = np.array([np.median(e[D.ff == f]) for f in fr])
        axs[2].plot(D.t[D.idx(fr)] - D.t[0], med, ".-", ms=3, lw=0.6, label=lab)
    axs[2].set_ylim(-30, 30)
    axs[2].axhline(0, color="k", lw=0.5)
    axs[2].set_ylabel("platform residual per frame [mm]")
    axs[2].legend()
    axs[3].plot(t, rw, ".", ms=3)
    axs[3].set_ylabel("robust weight")
    axs[3].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ----------------------------------------------------------------------------- register
def _load_smoothed(cfg, session):
    return np.load(cfg.out(PHASE, session, "us_frames_world_smoothed.npz", mkdir=False))


def cmd_register(cfg, a):
    from ..phase5_registration import register as RG

    session = _session(cfg, a)
    D = Data(cfg, session)
    S = _load_smoothed(cfg, session)
    Ts = S["T_world_image"]
    Tpi0 = np.array(D.reg["T_probe_image_initial"])
    Twp = {int(f): T @ np.linalg.inv(Tpi0) for f, T in zip(D.frames, Ts)}
    prob = RG.Problem(D.lp, D.lf, Twp, Tpi0)
    floor = RG.Problem(D.fp, D.ff, Twp, Tpi0)
    flip = bool(D.reg["lateral_flip_hypothesis"])
    r = RG.refine(prob, D.dist, D.T_ct_world, flip, calib=False, floor=floor, plane=D.plane, max_nfev=200)
    dT = np.linalg.inv(D.T_ct_world) @ r["T_ct_world"]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
    Tci = D.T_ct_image(Ts, r["T_ct_world"])
    m0, m1 = D.metrics(D.T_ct_image()), D.metrics(Tci)
    d = cfg.out(PHASE, session)
    save_json(d / "registration_refined.json", {"session": session, "T_ct_world": r["T_ct_world"].tolist(),
              "T_ct_world_phase5": D.T_ct_world.tolist(), "change_vs_phase5": {"deg": ang, "mm": float(np.linalg.norm(dT[:3, 3]))},
              "smoothing_bandwidth_s": float(S["bandwidth_s"]), "metrics_phase5": m0, "metrics_refined": m1})
    np.savez(d / "us_frames_ct.npz", us_frame=D.frames, t_ref=D.t, T_ct_image=Tci, robust_weight=S["robust_weight"])
    print(f"[register] phase 5 (tracked poses) : {_fmt(m0)}")
    print(f"[register] phase 6 (smoothed+refit): {_fmt(m1)}")
    print(f"[register] global registration moved {ang:.1f} deg / {np.linalg.norm(dT[:3, 3]):.1f} mm -> {d / 'us_frames_ct.npz'}")


# ----------------------------------------------------------------------------- per-frame (experimental)
def _sigmas(p):
    from .refine import Sigmas

    return Sigmas(float(p["sigma_lumen_mm"]), float(p["sigma_floor_mm"]), float(p["sigma_abs_deg"]), float(p["sigma_abs_mm"]),
                  float(p["sigma_rw_deg"]), float(p["sigma_rw_mm"]))


def _perframe(D, T_start, p, lumen_mask=None, use_lumen=True):
    from .refine import PoseRefiner

    lm = np.ones(len(D.lp), bool) if lumen_mask is None else lumen_mask
    if not use_lumen:
        lm = np.zeros(len(D.lp), bool)
    R = PoseRefiner(D.frames, D.t, T_start, D.dist, D.plane, D.lp[lm], D.lf[lm], D.fp, D.ff, sig=_sigmas(p))
    return R.solve(max_nfev=150, fix_global=True)


def cmd_perframe(cfg, a):
    session = _session(cfg, a)
    p = params(cfg)
    D = Data(cfg, session)
    T1 = np.load(cfg.out(PHASE, session, "us_frames_ct.npz", mkdir=False))["T_ct_image"]
    r = _perframe(D, T1, p, use_lumen=bool(p["perframe_use_lumen"]))
    d = cfg.out(PHASE, session)
    np.savez(d / "us_frames_ct_perframe.npz", us_frame=D.frames, t_ref=D.t, T_ct_image=r["T"], delta=r["delta"])
    dn = np.linalg.norm(r["delta"][:, 3:], axis=1)
    print(f"[per-frame] EXPERIMENTAL (in-sample): {_fmt(D.metrics(r['T']))}; |correction| median {np.median(dn):.1f} mm, "
          f"p99 {np.percentile(dn, 99):.1f} mm -> {d / 'us_frames_ct_perframe.npz'} (not used downstream)")


# ----------------------------------------------------------------------------- validate
def cmd_validate(cfg, a):
    session = _session(cfg, a)
    p = params(cfg)
    D = Data(cfg, session)
    S = _load_smoothed(cfg, session)
    T_track = D.T_ct_image()
    T_smooth = D.T_ct_image(S["T_world_image"])
    T_final = np.load(cfg.out(PHASE, session, "us_frames_ct.npz", mkdir=False))["T_ct_image"]
    out = {"variants": {}}
    for name, T, note in (("phase5_tracked", T_track, "phase-5 registration on the tracked poses"),
                          ("smoothed", T_smooth, "robust smoothing only (bandwidth chosen on the platform): vessel is independent"),
                          ("smoothed_refit", T_final, "smoothing + global re-fit (vessel is in-sample for 6 global DOF)")):
        out["variants"][name] = {"note": note, **D.metrics(T)}
        print(f"[val] {name:15s}: {_fmt(out['variants'][name])}")
    # per-frame correction, platform only: the vessel is an independent test
    r = _perframe(D, T_final, p, use_lumen=False)
    out["variants"]["perframe_platform_only"] = {"note": "per-frame correction from the platform only; vessel independent", **D.metrics(r["T"])}
    print(f"[val] {'per-frame floor':15s}: {_fmt(out['variants']['perframe_platform_only'])}")
    # per-frame correction with the lumen: 2-fold CV over lumen tracks (alternating in time)
    tracks = np.unique(D.ltrack)
    order = tracks[np.argsort([D.lf[D.ltrack == k].min() for k in tracks])]
    folds = [set(order[::2]), set(order[1::2])]
    cv = []
    for k, ftr in enumerate(folds):
        tr = np.isin(D.ltrack, list(ftr))
        r = _perframe(D, T_final, p, lumen_mask=tr)
        m0, m1 = D.metrics(T_final, ~tr), D.metrics(r["T"], ~tr)
        cv.append({"fold": k, "held_out_before": m0, "held_out_after": m1})
        print(f"[val] per-frame lumen CV fold {k}: held-out vessel median {m0['lumen_median_mm']:.2f} -> {m1['lumen_median_mm']:.2f} mm, "
              f"<5 mm {m0['lumen_within_5mm']:.0%} -> {m1['lumen_within_5mm']:.0%}")
    out["perframe_lumen_track_cv"] = cv
    save_json(cfg.out(PHASE, session, "validation.json"), out)


# ----------------------------------------------------------------------------- overlay
def cmd_overlay(cfg, a):
    from ..phase5_registration.cli import render_overlay

    session = _session(cfg, a)
    z = np.load(cfg.out(PHASE, session, "us_frames_ct.npz", mkdir=False))
    Tci = {int(f): T for f, T in zip(z["us_frame"], z["T_ct_image"])}
    d = cfg.out(PHASE, session)
    s1 = render_overlay(cfg, session, Tci, out_dir=d, tag="_refined", video=a.video)
    s0 = render_overlay(cfg, session, None, out_dir=d, tag="_phase5", video=False)
    _side_by_side(d / "overlay_ct_on_us_phase5.png", d / "overlay_ct_on_us_refined.png", d / "overlay_before_after.png")
    save_json(d / "overlay_comparison.json", {"phase5": s0, "refined": s1})
    print(f"[overlay] frames with >50% of the US lumen contour within 5 mm of the CT cut: {s0['frames_with_majority_agreement']} -> "
          f"{s1['frames_with_majority_agreement']} (of {s1['frames_with_us_lumen']}); mean {s0['us_points_within_5mm_of_ct_cut_mean']:.0%} -> "
          f"{s1['us_points_within_5mm_of_ct_cut_mean']:.0%}")


def _side_by_side(a_png, b_png, out_png, n_rows: int = 2):
    import cv2

    A, B = cv2.imread(str(a_png)), cv2.imread(str(b_png))
    if A is None or B is None:
        return
    h = A.shape[0] // 4 * n_rows
    for im, lab in ((A, "phase 5 (tracked poses)"), (B, "phase 6 (robust smoothing + re-fit)")):
        cv2.putText(im, lab, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(str(out_png), np.vstack([A[:h], np.full((8, A.shape[1], 3), 255, np.uint8), B[:h]]))


# ----------------------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(prog="refine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("smooth", "register", "per-frame", "validate", "overlay", "run"):
        q = sub.add_parser(c)
        q.add_argument("--session", default="all")
        q.add_argument("--video", action="store_true", help="overlay: also write the overlay video")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    cmds = {"smooth": cmd_smooth, "register": cmd_register, "per-frame": cmd_perframe, "validate": cmd_validate, "overlay": cmd_overlay}
    if a.cmd == "run":
        for c in ("smooth", "register", "validate", "overlay"):
            cmds[c](cfg, a)
        return
    cmds[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
