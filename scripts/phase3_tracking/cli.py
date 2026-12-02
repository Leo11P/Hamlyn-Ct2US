"""Phase 3 CLI — `uv run tracking <command>`.

Commands
  detect      marker detection (tuned ArUco + ROI up-sampling + KLT) per session/camera
  marker-map  estimate the pose of every probe marker w.r.t. the reference marker
  pose        per-frame probe pose + quality flags (calibrated cameras only)
  smooth      outlier rejection, smoothing, resampling at the unique US frames
  report      coverage / trajectory plots
  overlay     video with detections, mapped markers and probe axes (visual check)
  fuse        phase 3b: camera extrinsics + map refinement (bundle adjustment), fused multi-camera
              probe pose, triangulation diagnostics, fused track at the US frames
  fuse-overlay  mosaic video (all cameras) with the fused pose re-projected in each view
  run         detect (if missing) + marker-map + pose + smooth + report
  show        summary of detections, map and tracks

Examples
  uv run tracking run
  uv run tracking detect --session sweep2 --streams iphone_leo --t-start 0 --t-end 25   # partial (merged automatically)
  uv run tracking overlay --session sweep2 --camera realsense --seconds 20
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..common.config import Config, add_config_arg, load_config
from ..common.io import load_json, read_csv_columns, save_json, write_csv
from ..common.streams import session_streams
from . import detect as D
from .geometry import apply, quat
from .observations import PHASE_DIR, load_detections, load_stream_obs, stream_dir, sync_offset


def tparams(cfg: Config) -> dict:
    t = {"reference_marker": 3, "klt_max_gap": 15, "roi_min_side_px": 40.0, "max_upsample": 3.0, "detect_max_width": 1920,
         "ambiguity_ratio": 0.6, "reproj_max_px": 2.0, "small_marker_px": 15.0, "map_min_side_px": 15.0,
         "smooth_sigma_s": 0.06, "max_gap_s": 0.25, "outlier_window_s": 0.25, "link_min_weight": 1.5,
         "map_sessions": None}
    t.update(cfg.section("tracking"))
    return t


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tracking", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--session", default="all")
        p.add_argument("--streams", nargs="*", help="cameras to process (default: all cameras of the session)")

    p = sub.add_parser("detect")
    common(p)
    p.add_argument("--t-start", type=float)
    p.add_argument("--t-end", type=float)
    p.add_argument("--force", action="store_true")
    sub.add_parser("marker-map")
    common(sub.add_parser("pose"))
    common(sub.add_parser("smooth"))
    common(sub.add_parser("report"))
    p = sub.add_parser("overlay")
    p.add_argument("--session", required=True)
    p.add_argument("--camera", required=True)
    p.add_argument("--seconds", type=float, help="only the first N seconds")
    p.add_argument("--width", type=int, default=960)
    p = sub.add_parser("fuse", help="phase 3b: multi-camera fusion + triangulation")
    p.add_argument("--session", default="all")
    p.add_argument("--reference", default="realsense", help="camera defining the world frame")
    p.add_argument("--refine-map", action="store_true", help="also refine the marker map in the bundle adjustment (unstable with few multi-view instants)")
    p.add_argument("--refine-focal", action="store_true", help="also refine the focal of the reference camera (unstable with few multi-view instants)")
    p.add_argument("--reproj-max", type=float, default=6.0, help="fused instants above this reprojection error are not used [px at f=1000, i.e. ~0.06 deg/px]")
    p = sub.add_parser("fuse-overlay", help="mosaic video of all cameras with the fused pose re-projected")
    p.add_argument("--session", required=True)
    p.add_argument("--from", dest="t_from", type=float, help="start time [s] (US clock, from the start of the reference video)")
    p.add_argument("--seconds", type=float)
    p.add_argument("--panel-width", type=int, default=640)
    p = sub.add_parser("run")
    common(p)
    p.add_argument("--force-detect", action="store_true")
    common(sub.add_parser("show"))
    return ap


def _cams(cfg, session, only):
    return [k for k, st in session_streams(cfg, session, only).items() if st.kind != "us"]


# ---------------------------------------------------------------- detect
def cmd_detect(cfg, session, a):
    tp = tparams(cfg)
    pm = cfg.section("probe_markers")
    params = D.DetectParams(dictionary=pm["dictionary"], ids=tuple(pm["ids"]), detect_max_width=int(tp["detect_max_width"]),
                            roi_min_side_px=float(tp["roi_min_side_px"]), max_upsample=float(tp["max_upsample"]),
                            klt_max_gap=int(tp["klt_max_gap"]))
    streams = session_streams(cfg, session, getattr(a, "streams", None))
    for name, st in streams.items():
        if st.kind == "us":
            continue
        d = stream_dir(cfg, session, name)
        partial = getattr(a, "t_start", None) is not None or getattr(a, "t_end", None) is not None
        out = d / (f"detections_part_{(a.t_start or 0):07.2f}_{(a.t_end or 1e4):07.2f}.npz" if partial else "detections.npz")
        if out.exists() and not getattr(a, "force", False) and not getattr(a, "force_detect", False):
            print(f"[{session}/{name}] detections cached ({out.name})")
            continue
        det = D.detect_stream(st, params, getattr(a, "t_start", None), getattr(a, "t_end", None), desc=f"{session}/{name}")
        np.savez(out, **det)
        summ = D.summary(det, st.info.n_frames if not partial else int(det["frame_range"][1] - det["frame_range"][0] + 1))
        save_json(d / ("detect_summary.json" if not partial else out.with_suffix(".json").name), summ)
        print(f"[{session}/{name}] coverage {summ['coverage']:.0%}  det={summ['n_det']} roi={summ['n_roi']} klt={summ['n_klt']}  "
              f"ids={summ['per_id']}  co-visible={summ['covisible_pairs']}  -> {out.name}")


# ---------------------------------------------------------------- marker map
def cmd_marker_map(cfg, a):
    from . import marker_map as MM

    tp = tparams(cfg)
    pm = cfg.section("probe_markers")
    L = float(pm["length_mm"])
    ref = int(tp["reference_marker"])
    obs_list = []
    # the marker map is a property of the probe: it may use more sessions than the active ones
    for s in (tp.get("map_sessions") or cfg.session_names("all")):
        for name in _cams(cfg, s, None):
            o = load_stream_obs(cfg, s, name, require_intrinsics=True)
            if o is not None:
                obs_list.append(o)
            elif load_detections(cfg, s, name) is not None:
                print(f"[map] {s}/{name}: no intrinsics -> not used for the map")
    if not obs_list:
        raise SystemExit("No calibrated camera with detections: run `uv run tracking detect` and phase 1 first")
    links, extr, poses = MM.collect_links(obs_list, length=L, amb_ratio=float(tp["ambiguity_ratio"]), min_side=float(tp["map_min_side_px"]),
                                          sync_tol_s=0.017)
    for (x, y), l in sorted(links.items()):
        print(f"[map] link {x}-{y}: samples {l['samples']}  inliers {l['inliers']}/{l['n']}  weight {l['weight']:.1f}  "
              f"spread {l['rot_spread_deg']:.1f} deg / {l['trans_spread_mm']:.1f} mm")
    for k, e in extr.items():
        print(f"[map] extrinsics {k}: {e['inliers']}/{e['n']} samples, spread {e['rot_spread_deg']:.1f} deg / {e['trans_spread_mm']:.1f} mm")
    ids = list(pm["ids"])
    placed = MM.spanning_tree(links, ids, ref, float(tp["link_min_weight"]))
    placed, ba = MM.bundle_adjust(placed, obs_list, poses, length=L, ref=ref)
    geo = MM.geometry_check(placed, ref)
    xs = MM.cross_section(geo)
    out = {"reference_marker": ref, "marker_length_mm": L,
           "markers": {int(k): {"T_ref_marker": v["T"].tolist(), "path": v["path"],
                                "weight": None if not np.isfinite(v["weight"]) else float(v["weight"]),
                                **{kk: vv for kk, vv in v.items() if kk.startswith("ba_")}} for k, v in placed.items()},
           "unlinked": [k for k in ids if k not in placed],
           "links": {f"{x}-{y}": {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in l.items()} for (x, y), l in links.items()},
           "camera_extrinsics": extr, "bundle_adjustment": ba, "geometry_check": geo, "probe_cross_section": xs,
           "cameras_used": [f"{o.session}/{o.name}" for o in obs_list]}
    p = save_json(cfg.out(PHASE_DIR, "marker_map.json"), out)
    for k, g in geo.items():
        print(f"[map] marker {k}: path {placed[k]['path']}  normal angle {g['normal_angle_deg']:.1f} deg "
              f"({g['relation']}, dev {g['deviation_deg']:.1f})  centre {np.round(g['centre_in_ref_mm'], 1).tolist()} mm")
    if xs:
        print(f"[map] probe cross-section estimate: {xs}")
    for k, v in placed.items():
        if k != ref and np.isfinite(v["weight"]) and v["weight"] < 5:
            print(f"[map] WARNING: marker {k} is weakly linked (support {v['weight']:.1f}); check overlay videos")
    if out["unlinked"]:
        print(f"[map] UNLINKED markers (ignored for tracking): {out['unlinked']}")
    print(f"[map] bundle adjustment: {ba}")
    print(f"wrote {p}")


def load_map(cfg) -> tuple[dict, float]:
    p = cfg.out(PHASE_DIR, "marker_map.json", mkdir=False)
    if not p.exists():
        raise SystemExit("No marker map: run `uv run tracking marker-map`")
    j = load_json(p)
    return {int(k): np.array(v["T_ref_marker"]) for k, v in j["markers"].items()}, float(j["marker_length_mm"])


# ---------------------------------------------------------------- pose + smooth
def cmd_pose(cfg, session, a):
    from . import probe_pose as PP

    tp = tparams(cfg)
    mmap, L = load_map(cfg)
    for name in _cams(cfg, session, getattr(a, "streams", None)):
        o = load_stream_obs(cfg, session, name, require_intrinsics=True)
        if o is None:
            print(f"[{session}/{name}] skipped (no detections or no intrinsics)")
            continue
        if not o.synced:
            print(f"[{session}/{name}] WARNING: no phase-2 offset, using nominal clock")
        r = PP.estimate(o, mmap, length=L, amb_ratio=float(tp["ambiguity_ratio"]), reproj_max_px=float(tp["reproj_max_px"]),
                        small_px=float(tp["small_marker_px"]))
        np.savez(stream_dir(cfg, session, name) / "poses_raw.npz", **{k: v for k, v in r.items() if k != "ids"}, ids=r["ids"].astype(str))
        tracked = (r["flags"] & PP.F_UNTRACKED) == 0
        print(f"[{session}/{name}] raw poses: {tracked.sum()}/{len(tracked)} frames, multi-marker {((r['flags'] & PP.F_MULTI) > 0).sum()}, "
              f"ambiguous {((r['flags'] & PP.F_AMBIG) > 0).sum()}, median reproj {np.nanmedian(r['rms_px']):.2f}px")


def _us_times(cfg, session):
    csv = cfg.out("phase0_inventory", "us_frames", f"{session}.csv", mkdir=False)
    st = session_streams(cfg, session, ["us"])["us"]
    off, _ = sync_offset(cfg, session, "us")
    if csv.exists():
        c = read_csv_columns(csv)
        m = c["is_new"].astype(bool)
        return c["frame"][m].astype(int), c["unix_time"][m] + off
    t = st.abs_times
    return np.arange(len(t)), t + off


def cmd_smooth(cfg, session, a):
    from . import probe_pose as PP
    from . import smooth as S

    tp = tparams(cfg)
    us_f, us_t = _us_times(cfg, session)
    for name in _cams(cfg, session, getattr(a, "streams", None)):
        d = stream_dir(cfg, session, name)
        p = d / "poses_raw.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        raw = {k: z[k] for k in z.files}
        pr = S.process(raw, sigma_s=float(tp["smooth_sigma_s"]), max_gap_s=float(tp["max_gap_s"]), outlier_window_s=float(tp["outlier_window_s"]))
        Tq, vq, dq = S.resample(pr, us_t, sigma_s=float(tp["smooth_sigma_s"]), max_gap_s=float(tp["max_gap_s"]))
        np.savez(d / "track.npz", **{k: v for k, v in raw.items() if k != "flags"}, flags=pr["flags"], good_raw=pr["good_raw"],
                 T_smooth=pr["T_smooth"], valid_smooth=pr["valid_smooth"], dt_nearest_obs=pr["dt_nearest_obs"])
        # per-frame CSV
        rows = []
        for f in range(len(raw["t_ref"])):
            T, Ts = raw["T"][f], pr["T_smooth"][f]
            qr = quat(T) if np.isfinite(T).all() else [np.nan] * 4
            qs = quat(Ts) if pr["valid_smooth"][f] else [np.nan] * 4
            rows.append([f, f"{raw['t_ref'][f]:.6f}", int(pr["valid_smooth"][f]), int(pr["flags"][f]), PP.flag_str(int(pr["flags"][f])),
                         int(raw["n_markers"][f]), raw["ids"][f], f"{raw['rms_px'][f]:.3f}", f"{raw['ambiguity'][f]:.3f}",
                         *[f"{v:.3f}" for v in T[:3, 3]], *[f"{v:.6f}" for v in qr],
                         *[f"{v:.3f}" for v in (Ts[:3, 3] if pr["valid_smooth"][f] else [np.nan] * 3)], *[f"{v:.6f}" for v in qs]])
        write_csv(d / "track.csv", ["frame", "t_ref", "valid", "flags", "flag_names", "n_markers", "ids", "reproj_px", "ambiguity",
                                    "tx_raw", "ty_raw", "tz_raw", "qx_raw", "qy_raw", "qz_raw", "qw_raw",
                                    "tx", "ty", "tz", "qx", "qy", "qz", "qw"], rows)
        rows = []
        for k in range(len(us_t)):
            T = Tq[k]
            q = quat(T) if vq[k] else [np.nan] * 4
            rows.append([int(us_f[k]), f"{us_t[k]:.6f}", int(vq[k]), f"{dq[k] * 1000:.1f}",
                         *[f"{v:.3f}" for v in (T[:3, 3] if vq[k] else [np.nan] * 3)], *[f"{v:.6f}" for v in q]])
        write_csv(d / "track_us.csv", ["us_frame", "t_ref", "valid", "dt_nearest_obs_ms", "tx", "ty", "tz", "qx", "qy", "qz", "qw"], rows)
        f = pr["flags"]
        tracked = (f & PP.F_UNTRACKED) == 0
        summ = {"frames": int(len(f)), "tracked_raw": int(tracked.sum()), "outliers": int(((f & PP.F_OUTLIER) > 0).sum()),
                "valid_smooth": int(pr["valid_smooth"].sum()), "us_frames": int(len(us_t)), "us_frames_valid": int(vq.sum()),
                "median_reproj_px": float(np.nanmedian(raw["rms_px"])),
                "flag_counts": {n: int(((f & b) > 0).sum()) for b, n in PP.FLAG_NAMES.items()}}
        save_json(d / "track_summary.json", summ)
        print(f"[{session}/{name}] valid smoothed {summ['valid_smooth']}/{summ['frames']} frames, outliers {summ['outliers']}, "
              f"US frames with pose {summ['us_frames_valid']}/{summ['us_frames']}")


def _load_track(cfg, session, name):
    p = stream_dir(cfg, session, name) / "track.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def cmd_report(cfg, session, a):
    from . import report as R

    tracks = {}
    for name in _cams(cfg, session, getattr(a, "streams", None)):
        tr = _load_track(cfg, session, name)
        if tr is not None:
            tracks[name] = tr
            out = cfg.out(PHASE_DIR, session, f"trajectory_{name}.png")
            R.trajectory_plot(out, f"{session}/{name}", tr)
    if tracks:
        out = cfg.out(PHASE_DIR, session, "coverage.png")
        R.coverage_plot(out, session, tracks)
        print(f"[{session}] wrote {out} and trajectory_*.png")


def cmd_overlay(cfg, a):
    from . import report as R

    o = load_stream_obs(cfg, a.session, a.camera, require_intrinsics=True)
    tr = _load_track(cfg, a.session, a.camera)
    if o is None or tr is None:
        raise SystemExit("Need detections, intrinsics and a smoothed track (run `uv run tracking run`)")
    mmap, L = load_map(cfg)
    out = cfg.out(PHASE_DIR, a.session, f"overlay_{a.camera}.mp4")
    R.overlay_video(out, o, o.by_frame(), tr, mmap, L, width=a.width, t_end=a.seconds)
    print(f"wrote {out}")


def _fusion_inputs(cfg, session, reference):
    names = _cams(cfg, session, None)
    if reference in names:
        names = [reference] + [n for n in names if n != reference]
    streams, tracks = [], []
    for n in names:
        o = load_stream_obs(cfg, session, n, require_intrinsics=True)
        if o is None:
            print(f"[fuse] {session}/{n}: skipped (no detections or intrinsics)")
            continue
        streams.append(o)
        tracks.append(_load_track(cfg, session, n))
    if len(streams) < 2 or streams[0].name != reference:
        raise SystemExit(f"Fusion needs the reference camera '{reference}' and at least one more calibrated camera")
    return streams, tracks


def cmd_fuse(cfg, session, a):
    from . import fusion as FU
    from . import fusion_report as FR
    from . import probe_pose as PP
    from . import smooth as S
    from ..phase1_intrinsics import store as istore

    tp = tparams(cfg)
    ref_marker = int(tp["reference_marker"])
    streams, tracks = _fusion_inputs(cfg, session, a.reference)
    names = [o.name for o in streams]
    mmap, L = load_map(cfg)
    # 1. residual clock offsets (phase-2 offsets refined with epipolar consistency of the corners)
    dts = FU.refine_time_offsets_epipolar(streams)
    for c, n in enumerate(names):
        if n in dts:
            streams[c].t_ref_frames = streams[c].t_ref_frames + dts[n]
            if tracks[c] is not None:
                tracks[c] = dict(tracks[c], t_ref=tracks[c]["t_ref"] + dts[n])
    inst, inst_obs = FU.build_instants(streams)
    ncams = np.array([len({o.cam for o in obs}) for obs in inst_obs])
    print(f"[fuse] {session}: {len(inst)} instants; seen by 1/2/3 cameras: {(ncams == 1).sum()}/{(ncams == 2).sum()}/{(ncams >= 3).sum()}")
    # 2. extrinsics: essential matrix of corner correspondences (metric scale from the marker size);
    #    cameras that fail are re-estimated by resection against the fused pose of the others
    ext, epi = FU.extrinsics_epipolar(streams, L)
    quality = {n: v["inlier_fraction"] for n, v in epi.items()}
    weak = [c for c in range(1, len(streams)) if ext[c] is None]
    ext_good = [E if c not in weak else None for c, E in enumerate(ext)]
    ext_good, mmap_r, fscale, ba1 = FU.bundle_adjust(inst_obs, streams, ext_good, mmap, L, ref_marker=ref_marker,
                                                     refine_map=a.refine_map, refine_focal=a.refine_focal)
    print(f"[fuse] bundle adjustment (well-initialised cameras): {json.dumps(ba1)}")
    resec = {}
    if weak:
        tmp = FU.fuse_track(inst, inst_obs, streams, ext_good, mmap_r, L, fscale)
        for c in weak:
            E, st = FU.resection(c, inst_obs, tmp, streams, mmap_r, L)
            resec[names[c]] = st
            print(f"[fuse] resection of {names[c]}: {st}")
            ext_good[c] = E
    ext = ext_good
    ba = ba1
    if weak and any(ext[c] is not None for c in weak):
        ext, mmap_r, fscale, ba = FU.bundle_adjust(inst_obs, streams, ext, mmap_r, L, ref_marker=ref_marker,
                                                   refine_map=a.refine_map, refine_focal=a.refine_focal)
        print(f"[fuse] bundle adjustment (all cameras): {json.dumps(ba)}")
    fused = FU.fuse_track(inst, inst_obs, streams, ext, mmap_r, L, fscale, reproj_max_px=a.reproj_max)
    fused.pop("cams_idx", None)
    pr = S.process(fused, sigma_s=float(tp["smooth_sigma_s"]), max_gap_s=float(tp["max_gap_s"]), outlier_window_s=float(tp["outlier_window_s"]))
    fused.update(flags=pr["flags"], T_smooth=pr["T_smooth"], valid_smooth=pr["valid_smooth"], good_raw=pr["good_raw"])
    us_f, us_t = _us_times(cfg, session)
    Tq, vq, dq = S.resample(pr, us_t, sigma_s=float(tp["smooth_sigma_s"]), max_gap_s=float(tp["max_gap_s"]))
    tri = FU.triangulate(inst_obs, streams, ext, fscale, L)
    mono = FU.mono_vs_fused(streams, tracks, ext, fused["t_ref"], fused["T_smooth"], fused["valid_smooth"])
    # coverage at the US frames: fused vs single cameras
    cov = {"fused": int(vq.sum())}
    for n in names:
        pth = stream_dir(cfg, session, n) / "track_us.csv"
        if pth.exists():
            cov[n] = int(read_csv_columns(pth)["valid"].sum())
    d = cfg.out(PHASE_DIR, session, "fused")
    W = {"world_frame": f"camera frame of {names[0]}", "cameras": names,
         "T_world_cam": {n: (E.tolist() if E is not None else None) for n, E in zip(names, ext)},
         "camera_centres_world_mm": {n: (E[:3, 3].tolist() if E is not None else None) for n, E in zip(names, ext)},
         "reference_focal_scale": fscale, "reference_focal_px": [float(streams[0].K[0, 0] * fscale), float(streams[0].K[1, 1] * fscale)],
         "time_offset_refinement_s": dts, "extrinsics_epipolar": epi, "resection": resec,
         "bundle_adjustment": ba, "triangulation": {k: v for k, v in tri.items() if k != "edge_mm"}, "mono_vs_fused": mono,
         "us_frames": int(len(us_t)), "us_frames_with_pose": cov,
         "camera_rejection_rate": {n: float(fused["rejected_cam"][:, c].sum() / max(1, (fused["rejected_cam"][:, c] | np.isfinite(fused["per_cam_rms_px"][:, c])).sum())) for c, n in enumerate(names)},
         "instants": {"total": int(len(inst)), "1cam": int((ncams == 1).sum()), "2cam": int((ncams == 2).sum()), "3cam": int((ncams >= 3).sum())}}
    save_json(d / "fusion.json", W)
    save_json(d / "marker_map_refined.json", {"reference_marker": ref_marker, "marker_length_mm": L,
                                              "markers": {int(k): {"T_ref_marker": v.tolist()} for k, v in mmap_r.items()}})
    # refined intrinsics of the reference camera (history only, not activated)
    if a.refine_focal and fscale != 1.0:
        K = streams[0].K.copy()
        K[0, 0] *= fscale
        K[1, 1] *= fscale
        istore.save(cfg, istore.make_result(names[0], "fusion-ba", K, streams[0].dist, (streams[0].stream.info.width, streams[0].stream.info.height),
                                            note="focal refined by multi-camera bundle adjustment (phase 3b)"), activate=False)
    np.savez(d / "track.npz", **{k: v for k, v in fused.items()})
    rows = []
    for k in range(len(fused["t_ref"])):
        T, Ts = fused["T"][k], fused["T_smooth"][k]
        ok = bool(fused["valid_smooth"][k])
        rows.append([k, f"{fused['t_ref'][k]:.6f}", int(ok), int(fused["flags"][k]), PP.flag_str(int(fused["flags"][k])),
                     int(fused["n_cameras"][k]), fused["cameras"][k], f"{fused['rms_px'][k]:.3f}",
                     *[f"{v:.3f}" for v in T[:3, 3]], *[f"{v:.3f}" for v in (Ts[:3, 3] if ok else [np.nan] * 3)],
                     *[f"{v:.6f}" for v in (quat(Ts) if ok else [np.nan] * 4)]])
    write_csv(d / "track.csv", ["instant", "t_ref", "valid", "flags", "flag_names", "n_cameras", "cameras", "reproj_px",
                                "tx_raw", "ty_raw", "tz_raw", "tx", "ty", "tz", "qx", "qy", "qz", "qw"], rows)
    rows = []
    for k in range(len(us_t)):
        T = Tq[k]
        rows.append([int(us_f[k]), f"{us_t[k]:.6f}", int(vq[k]), f"{dq[k] * 1000:.1f}",
                     *[f"{v:.3f}" for v in (T[:3, 3] if vq[k] else [np.nan] * 3)], *[f"{v:.6f}" for v in (quat(T) if vq[k] else [np.nan] * 4)]])
    write_csv(d / "track_us.csv", ["us_frame", "t_ref", "valid", "dt_nearest_obs_ms", "tx", "ty", "tz", "qx", "qy", "qz", "qw"], rows)
    # plots
    mono_w, mono_wt = {}, {}
    for c, (n, tr) in enumerate(zip(names, tracks)):
        if tr is None or ext[c] is None:
            continue
        v = tr["valid_smooth"]
        P = np.array([apply(ext[c], tr["T_smooth"][f, :3, 3][None])[0] for f in np.where(v)[0]])
        mono_w[n] = P
        mono_wt[n] = (tr["t_ref"][v], P)
    FR.cameras_3d(d / "cameras_3d.png", names, ext, fused, mono_w)
    FR.traces(d / "fused_vs_mono.png", names, fused, mono_wt)
    FR.triangulation_hist(d / "triangulation.png", tri, {n: fused["per_cam_rms_px"][:, c] for c, n in enumerate(names)})
    print(f"[fuse] camera centres in world (mm): " + "  ".join(f"{n}={np.round(E[:3, 3]).astype(int).tolist()}" for n, E in zip(names, ext) if E is not None))
    print(f"[fuse] reference focal scale {fscale:.4f} -> fx={streams[0].K[0, 0] * fscale:.1f}px")
    print(f"[fuse] triangulation: {tri['markers_triangulated']} markers, edge median {tri['edge_mm_median']} mm "
          f"(IQR {tri['edge_mm_iqr']}), true {L} mm; reprojection {tri['reproj_px_median']}")
    print(f"[fuse] monocular vs fused: {json.dumps(mono)}")
    rj = fused["rejected_cam"]
    print(f"[fuse] cameras rejected as inconsistent (per camera, % of instants where it was seen): "
          + ", ".join(f"{n}={100 * rj[:, c].sum() / max(1, (rj[:, c] | np.isfinite(fused['per_cam_rms_px'][:, c])).sum()):.0f}%" for c, n in enumerate(names)))
    print(f"[fuse] US frames with pose: {cov} of {len(us_t)}")
    print(f"wrote {d}")


def cmd_fuse_overlay(cfg, a):
    from . import fusion_report as FR

    d = cfg.out(PHASE_DIR, a.session, "fused")
    if not (d / "fusion.json").exists():
        raise SystemExit("Run `uv run tracking fuse` first")
    W = load_json(d / "fusion.json")
    streams, _ = _fusion_inputs(cfg, a.session, W["cameras"][0])
    ext = [np.array(W["T_world_cam"][o.name]) if W["T_world_cam"].get(o.name) else None for o in streams]
    j = load_json(d / "marker_map_refined.json")
    mmap = {int(k): np.array(v["T_ref_marker"]) for k, v in j["markers"].items()}
    z = np.load(d / "track.npz", allow_pickle=False)
    fused = {k: z[k] for k in z.files}
    out = d / "mosaic.mp4"
    FR.mosaic_video(out, streams, ext, W["reference_focal_scale"], mmap, float(j["marker_length_mm"]), fused, None,
                    panel_w=a.panel_width, t_from=a.t_from, seconds=a.seconds)
    print(f"wrote {out}")


def cmd_show(cfg, session, a):
    for name in _cams(cfg, session, getattr(a, "streams", None)):
        d = stream_dir(cfg, session, name)
        for fn in ("detect_summary.json", "track_summary.json"):
            if (d / fn).exists():
                print(f"[{session}/{name}] {fn}: {json.dumps(load_json(d / fn))}")


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "marker-map":
        cmd_marker_map(cfg, a)
        return
    if a.cmd == "overlay":
        cmd_overlay(cfg, a)
        return
    if a.cmd == "fuse-overlay":
        cmd_fuse_overlay(cfg, a)
        return
    if a.cmd == "fuse":
        for s in cfg.session_names(a.session):
            cmd_fuse(cfg, s, a)
        return
    sessions = cfg.session_names(a.session)
    if a.cmd == "run":
        for s in sessions:
            cmd_detect(cfg, s, a)
        cmd_marker_map(cfg, a)
        for s in sessions:
            cmd_pose(cfg, s, a)
            cmd_smooth(cfg, s, a)
            cmd_report(cfg, s, a)
        return
    fn = {"detect": cmd_detect, "pose": cmd_pose, "smooth": cmd_smooth, "report": cmd_report, "show": cmd_show}[a.cmd]
    for s in sessions:
        fn(cfg, s, a)


if __name__ == "__main__":
    main()
