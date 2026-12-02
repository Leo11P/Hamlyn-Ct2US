"""Phase 5 CLI — `uv run registration <command>`.

Commands
  segment-us  lumen contours on every unique US frame (+ QC montage)
  register    CT <-> world registration with joint refinement of the probe calibration
  validate    temporal 2-fold cross-validation of the registration
  overlay     CT lumen contour cut by the US image plane, drawn on the US frames (montage + video)
  run         segment-us + register + validate + overlay

Frames: world = RealSense camera frame (phase 3b); CT = NIfTI millimetres (phase 4).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from ..common.config import Config, add_config_arg, load_config
from ..common.io import load_json, read_csv_columns, save_json, write_csv
from ..common.streams import session_streams
from ..common.video import iter_frames

PHASE = "phase5_registration"


def rparams(cfg: Config) -> dict:
    p = {"min_enclosure": 0.6, "max_ray_mm": 30.0, "min_area_mm2": 12.0, "loss_scale_mm": 1.5,
         "calib_prior_mm": 10.0, "calib_prior_deg": 8.0, "yaw_step_deg": 10.0, "anchor_step_mm": 10.0,
         "min_contrast": 8.0, "min_solidity": 0.8, "min_wall_coverage": 0.45, "max_depth_mm": 105.0,
         "track_max_gap": 12, "track_min_len": 5, "track_min_diam_mm": 4.0, "n_rotations": 3000, "refine_calibration": False,
         "use_plate": True, "floor_weight": 1.0, "floor_min_depth_mm": 60.0, "floor_max_depth_mm": 155.0, "plate_axis": -1}
    p.update(cfg.section("registration"))
    return p


def _session(cfg, a):
    return a.session if getattr(a, "session", None) not in (None, "all") else cfg.session_names("all")[0]


def _us_geo(cfg, session):
    from ..phase0_inventory import us_geometry

    g, mask = us_geometry.load(cfg, session)
    return g, mask


# ----------------------------------------------------------------------------- segment
def cmd_segment(cfg, a):
    from ..phase4_ct_calib import probe_geometry as PG
    from .us_segment import LumenSegmenter

    session = _session(cfg, a)
    p = rparams(cfg)
    geo, mask = _us_geo(cfg, session)
    seg = LumenSegmenter(mask, geo["px_per_mm"], max_ray_mm=float(p["max_ray_mm"]), min_enclosure=float(p["min_enclosure"]),
                         min_area_mm2=float(p["min_area_mm2"]), min_solidity=float(p["min_solidity"]),
                         min_coverage=float(p["min_wall_coverage"]))
    uf = read_csv_columns(cfg.out("phase0_inventory", "us_frames", f"{session}.csv", mkdir=False))
    new = set(int(f) for f, k in zip(uf["frame"], uf["is_new"]) if k > 0)
    st = session_streams(cfg, session, ["us"])["us"]
    rows, pts_f, pts_c, pts_px, pts_mm = [], [], [], [], []
    qc = {}
    sel_qc = set(sorted(new)[i] for i in np.linspace(5, len(new) - 5, 16).astype(int))
    cid = 0
    for i, _, g in iter_frames(st.video, gray=True):
        if i not in new:
            continue
        r = seg(g)
        kept = []
        for c in r["components"]:
            if c["contrast"] < float(p["min_contrast"]):
                continue
            px = c["contour_px"]
            mm = PG.pixels_to_image_mm(px, geo)
            if mm[:, 1].mean() > float(p["max_depth_mm"]):      # tank floor region (~120-140 mm deep)
                continue
            kept.append(c)
            area = 0.5 * abs(np.dot(mm[:, 0], np.roll(mm[:, 1], 1)) - np.dot(mm[:, 1], np.roll(mm[:, 0], 1)))
            cen = mm.mean(0)
            rows.append([i, cid, len(px), f"{area:.1f}", f"{2 * np.sqrt(area / np.pi):.2f}", f"{cen[0]:.2f}", f"{cen[1]:.2f}",
                         f"{c['enclosure']:.3f}", f"{c['contrast']:.1f}", f"{c['solidity']:.3f}", f"{c['wall_coverage']:.3f}"])
            # resample the contour every ~1 mm
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mm[:, :2], axis=0), axis=1))]
            k = np.searchsorted(d, np.arange(0, d[-1], 1.0))
            pts_f.append(np.full(len(k), i))
            pts_c.append(np.full(len(k), cid))
            pts_px.append(px[k])
            pts_mm.append(mm[k])
            cid += 1
        if i in sel_qc:
            qc[i] = (g, kept)
    d = cfg.out(PHASE, session)
    write_csv(d / "us_lumen_components.csv", ["us_frame", "component", "n_contour", "area_mm2", "eq_diameter_mm", "cx_mm", "cy_mm",
                                              "enclosure", "contrast", "solidity", "wall_coverage"], rows)
    np.savez(d / "us_lumen_points.npz", us_frame=np.concatenate(pts_f) if pts_f else np.zeros(0, int),
             component=np.concatenate(pts_c) if pts_c else np.zeros(0, int),
             px=np.concatenate(pts_px) if pts_px else np.zeros((0, 2)), image_mm=np.concatenate(pts_mm) if pts_mm else np.zeros((0, 3)))
    # QC montage
    tiles = []
    for i in sorted(qc):
        g, comps = qc[i]
        im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        for c in comps:
            cv2.polylines(im, [np.round(c["contour_px"]).astype(np.int32)], True, (0, 0, 255), 3)
        bb = geo["bbox_xywh"]
        im = im[bb[1]:bb[1] + bb[3], bb[0]:bb[0] + bb[2]]
        im = cv2.resize(im, (400, int(400 * im.shape[0] / im.shape[1])))
        cv2.putText(im, f"f{i} n={len(comps)}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        tiles.append(im)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
    cv2.imwrite(str(d / "qc_us_segmentation.png"), grid)
    nf = len(set(r[0] for r in rows))
    print(f"[seg] {session}: lumen found in {nf}/{len(new)} unique US frames, {cid} contours, "
          f"{sum(len(x) for x in pts_f)} boundary points -> {d}")


# ----------------------------------------------------------------------------- shared loading
def _inputs(cfg, session, persistent: bool = True):
    """US boundary points (optionally only from temporally persistent lumen tracks), probe poses, CT lumen."""
    from ..phase4_ct_calib import ct_io
    from . import register as RG
    from .us_segment import persistent_tracks

    p = rparams(cfg)
    pts = np.load(cfg.out(PHASE, session, "us_lumen_points.npz", mkdir=False))
    m = np.ones(len(pts["us_frame"]), bool)
    if persistent:
        c = read_csv_columns(cfg.out(PHASE, session, "us_lumen_components.csv", mkdir=False))
        fr, comp = np.asarray(c["us_frame"], float).astype(int), np.asarray(c["component"], float).astype(int)
        tid, keep = persistent_tracks(fr, np.asarray(c["cx_mm"], float), np.asarray(c["cy_mm"], float), np.asarray(c["eq_diameter_mm"], float),
                                      max_gap=int(p["track_max_gap"]), min_len=int(p["track_min_len"]), min_diam_mm=float(p["track_min_diam_mm"]))
        good = {(a, b): t for a, b, t, k in zip(fr, comp, tid, keep) if k}
        m = np.array([(int(a), int(b)) in good for a, b in zip(pts["us_frame"], pts["component"])])
        print(f"[reg] persistent lumen tracks: {len(set(good.values()))} tracks, {len(good)} components "
              f"(of {len(fr)}), {m.sum()} boundary points")
    cal = load_json(cfg.out("phase4_probe_calib", "probe_calibration.json", mkdir=False))
    Tpi0 = np.array(cal["T_probe_image"])
    w = np.load(cfg.out("phase4_probe_calib", session, "us_frames_world.npz", mkdir=False))
    Twp = {int(f): T @ np.linalg.inv(Tpi0) for f, T, v in zip(w["us_frame"], w["T_world_image"], w["valid"]) if v}
    prob = RG.Problem(pts["image_mm"][m], pts["us_frame"][m].astype(int), Twp, Tpi0)
    lumen, A = ct_io.load_mask(cfg.out("phase4_ct", "lumen.nii.gz", mkdir=False))
    dist = RG.SurfaceDistance(lumen, A)
    return prob, dist, lumen, A, cal, w


def _anchors(cfg, step_mm):
    j = load_json(cfg.out("phase4_ct", "centerline.json", mkdir=False))
    P = np.concatenate([np.array(b["points_mm"]) for b in j["branches"]])
    keep = [P[0]]
    for q in P[1:]:
        if np.min(np.linalg.norm(np.array(keep) - q, axis=1)) >= step_mm:
            keep.append(q)
    return np.array(keep)


# ----------------------------------------------------------------------------- support platform
def cmd_ct_plate(cfg, a):
    from ..phase4_ct_calib import ct_io
    from .ct_plate import detect_plate

    p = rparams(cfg)
    V, A = ct_io.load(cfg.data_path(cfg.section("ct")["file"]), 1)
    lumen, _ = ct_io.load_mask(cfg.out("phase4_ct", "lumen.nii.gz", mkdir=False))
    r = detect_plate(V, A, lumen, axis=None if int(p["plate_axis"]) < 0 else int(p["plate_axis"]))
    L = ct_io.vox2mm(A, np.argwhere(lumen[::2, ::2, ::2]) * 2)
    h = L @ np.array(r["normal_mm"]) - r["offset_mm"]
    r["lumen_height_above_plate_mm"] = {"min": float(h.min()), "median": float(np.median(h)), "max": float(h.max())}
    save_json(cfg.out(PHASE, "ct_plate.json"), r)
    print(f"[plate] CBCT support-platform face: normal {np.round(r['normal_mm'], 3).tolist()} (towards the phantom), "
          f"offset {r['offset_mm']:.1f} mm, inliers {r['inlier_frac']:.0%}, flatness sd {r['residual_sd_mm']:.1f} mm; "
          f"lumen {h.min():.0f}-{h.max():.0f} mm above it -> {cfg.out(PHASE, 'ct_plate.json')}")


def cmd_segment_floor(cfg, a):
    from .us_floor import FloorDetector

    session = _session(cfg, a)
    p = rparams(cfg)
    geo, _ = _us_geo(cfg, session)
    fd = FloorDetector(geo, min_depth_mm=float(p["floor_min_depth_mm"]), max_depth_mm=float(p["floor_max_depth_mm"]))
    w = np.load(cfg.out("phase4_probe_calib", session, "us_frames_world.npz", mkdir=False))
    Twi = {int(f): T for f, T, v in zip(w["us_frame"], w["T_world_image"], w["valid"]) if v}
    st = session_streams(cfg, session, ["us"])["us"]
    F, IM, PX, rows, show = [], [], [], [], {}
    sel = set(sorted(Twi)[k] for k in np.linspace(5, len(Twi) - 5, 12).astype(int))
    for i, _, g in iter_frames(st.video, gray=True):
        if i not in Twi:
            continue
        r = fd(g)
        if i in sel:
            show[i] = (g, r)
        if r is None:
            continue
        q = r["points_mm"]
        F += [i] * len(q)
        IM.append(q)
        PX.append(r["px"])
        rows.append([i, len(q), round(r["inlier_frac"], 3), round(r["span_mm"], 1), round(r["angle_deg"], 2), round(r["strength"], 1)])
    F, IM, PX = np.array(F), np.vstack(IM), np.vstack(PX)
    d = cfg.out(PHASE, session)
    np.savez(d / "us_floor_points.npz", us_frame=F, image_mm=IM, px=PX)
    write_csv(d / "us_floor_frames.csv", ["us_frame", "n_points", "inlier_frac", "span_mm", "angle_deg", "strength"], rows)
    # world-plane consistency (tracking QC)
    P = np.vstack([q @ Twi[f][:3, :3].T + Twi[f][:3, 3] for f, q in zip(F, IM[:, None, :])])
    down = np.array([Twi[f][:3, 1] for f in Twi]).mean(0)
    down /= np.linalg.norm(down)
    wgt = np.ones(len(P), bool)
    for _ in range(6):
        c = P[wgt].mean(0)
        n = np.linalg.svd(P[wgt] - c, full_matrices=False)[2][2]
        r = (P - c) @ n
        mad = 1.4826 * np.median(np.abs(r))
        wgt = np.abs(r) < 3 * mad
    tilt = np.degrees(np.arccos(abs(n @ down)))
    q = {"frames_with_floor": len(rows), "frames_with_pose": len(Twi), "points": int(len(F)), "world_plane_inliers": float(wgt.mean()),
         "world_plane_residual_sd_mm": float(r[wgt].std()), "plane_normal_vs_probe_axis_deg": float(tilt)}
    save_json(d / "us_floor_summary.json", q)
    tiles = []
    for i, (g, rr) in sorted(show.items()):
        im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        if rr is not None:
            for u in rr["px"]:
                cv2.circle(im, (int(u[0]), int(u[1])), 4, (0, 255, 0), -1)
        bb = geo["bbox_xywh"]
        im = cv2.resize(im[bb[1]:bb[1] + bb[3], bb[0]:bb[0] + bb[2]], (400, int(400 * bb[3] / bb[2])))
        cv2.putText(im, f"f{i}" + ("" if rr else " no floor"), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        tiles.append(im)
    cv2.imwrite(str(d / "qc_us_floor.png"), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles) - len(tiles) % 4, 4)]))
    print(f"[floor] platform surface found in {len(rows)}/{len(Twi)} posed frames ({len(F)} points); in world it is a plane with "
          f"{wgt.mean():.0%} inliers, residual sd {r[wgt].std():.1f} mm, normal {tilt:.1f} deg from the mean probe axis")


def _floor_problem(cfg, session, prob):
    from . import register as RG

    f = cfg.out(PHASE, session, "us_floor_points.npz", mkdir=False)
    pl = cfg.out(PHASE, "ct_plate.json", mkdir=False)
    if not (f.exists() and pl.exists()):
        return None, None
    fp = np.load(f)
    w = np.load(cfg.out("phase4_probe_calib", session, "us_frames_world.npz", mkdir=False))
    Twp = {int(k): T @ np.linalg.inv(prob.Tpi0) for k, T, v in zip(w["us_frame"], w["T_world_image"], w["valid"]) if v}
    j = load_json(pl)
    return RG.Problem(fp["image_mm"], fp["us_frame"].astype(int), Twp, prob.Tpi0), RG.Plane(j["normal_mm"], j["offset_mm"])


def cmd_register(cfg, a):
    from scipy.spatial.transform import Rotation

    from . import register as RG
    from ..phase4_ct_calib import ct_io

    session = _session(cfg, a)
    p = rparams(cfg)
    prob, dist, lumen, A, cal, _ = _inputs(cfg, session, persistent=not a.all_components)
    print(f"[reg] {len(prob.p)} US lumen boundary points from {len(prob.frames)} frames with a probe pose")
    floor, plane = _floor_problem(cfg, session, prob) if p["use_plate"] else (None, None)
    fkw = {"floor": floor, "plane": plane, "floor_weight": float(p["floor_weight"])} if floor is not None else {}
    anchors = _anchors(cfg, float(p["anchor_step_mm"]))
    if floor is not None:
        print(f"[reg] support-platform constraint: {len(floor.p)} US floor points from {len(floor.frames)} frames <-> CBCT plate face")
        cands = RG.initial_search_plane(prob, dist, floor, plane, anchors)
        print(f"[reg] constrained search: yaw every 2 deg x {len(anchors)} centreline anchors x 2 flips; best scores {[round(c['score'], 2) for c in cands[:5]]}")
    else:
        print("[reg] no platform constraint (run ct-plate and segment-floor): unconstrained SO(3) search")
        cands = RG.initial_search_so3(prob, dist, anchors, n_rot=int(p["n_rotations"]))
    sols = []
    for c in cands:
        T0 = np.eye(4)
        T0[:3, :3], T0[:3, 3] = c["R"], c["t"]
        sols.append(RG.refine(prob, dist, T0, c["flip"], calib=False, max_pts=2500, max_nfev=80, **fkw))
    sols.sort(key=lambda r: r["median_mm"])
    hyps = []
    for r in sols:
        if all(r["flip"] != h["flip"] or Rotation.from_matrix(r["T_ct_world"][:3, :3] @ h["T_ct_world"][:3, :3].T).magnitude() > np.radians(15)
               or np.linalg.norm(r["T_ct_world"][:3, 3] - h["T_ct_world"][:3, 3]) > 20 for h in hyps):
            hyps.append(r)
    hyps = hyps[:4]
    final = []
    for h in hyps:
        f = RG.refine(prob, dist, h["T_ct_world"], h["flip"], calib=bool(p["refine_calibration"]), loss_scale=float(p["loss_scale_mm"]),
                      prior_mm=float(p["calib_prior_mm"]), prior_deg=float(p["calib_prior_deg"]), **fkw)
        final.append(f)
        fl = f" | floor-to-plate |res| median {f['floor_median_abs_mm']:.2f} mm" if floor is not None else ""
        print(f"[reg] hypothesis lateral_flip={f['flip']}: vessel residual median {f['median_mm']:.2f} mm, p90 {f['p90_mm']:.2f} mm, "
              f"<3 mm {f['inlier_3mm']:.0%}{fl}")
    final.sort(key=lambda r: r["median_mm"])
    f = final[0]
    flip = f["flip"]
    Tpi = prob.Tpi0 @ (RG.FLIP if flip else np.eye(4)) @ RG.se3(f["delta"])
    ijk = np.argwhere(lumen[::3, ::3, ::3]) * 3
    ct_pts = ct_io.vox2mm(A, ijk)
    d = cfg.out(PHASE, session)
    res = {"session": session, "T_ct_world": f["T_ct_world"].tolist(), "T_world_ct": np.linalg.inv(f["T_ct_world"]).tolist(),
           "lateral_flip_hypothesis": bool(flip), "lateral_flip": bool(flip ^ bool(cal["config"].get("lateral_flip", False))),
           "T_probe_image_refined": Tpi.tolist(), "T_probe_image_initial": prob.Tpi0.tolist(),
           "calibration_refined": bool(p["refine_calibration"]),
           "calibration_change": {"deg": float(np.degrees(np.linalg.norm(f["delta"][:3]))), "mm": float(np.linalg.norm(f["delta"][3:]))},
           "platform_constraint": floor is not None,
           "residual_mm": {"median": f["median_mm"], "p90": f["p90_mm"], "inlier_3mm": f["inlier_3mm"],
                           "floor_median_abs": f.get("floor_median_abs_mm")},
           "n_distinct_hypotheses": len(final),
           "other_hypotheses": [{"lateral_flip_hypothesis": bool(o["flip"]), "median_mm": o["median_mm"], "p90_mm": o["p90_mm"]} for o in final[1:]],
           "n_points": int(len(prob.p)), "n_frames": int(len(prob.frames)), "persistent_tracks_only": not a.all_components}
    save_json(d / "registration.json", res)
    Pct = prob.to_world(flip, f["delta"]) @ f["T_ct_world"][:3, :3].T + f["T_ct_world"][:3, 3]
    np.savez(d / "us_points_ct.npz", us_frame=prob.f, points_ct=Pct, residual_mm=f["residual_mm"])
    _plot_registration(d / "registration.png", ct_pts, Pct, f["residual_mm"], res)
    margin = (final[1]["median_mm"] - f["median_mm"]) if len(final) > 1 else float("nan")
    print(f"[reg] chosen lateral_flip={res['lateral_flip']}: median {f['median_mm']:.2f} mm (next distinct hypothesis +{margin:.2f} mm) "
          f"-> {d / 'registration.json'}")


def _plot_registration(path, ct_pts, Pct, r, res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    sub = ct_pts[:: max(1, len(ct_pts) // 15000)]
    for ax, (i, j) in zip(axs[:3], [(0, 1), (0, 2), (1, 2)]):
        ax.plot(sub[:, i], sub[:, j], ".", ms=0.5, color="0.7")
        sc = ax.scatter(Pct[:, i], Pct[:, j], c=np.minimum(r, 10), s=0.6, cmap="turbo", vmin=0, vmax=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("xyz"[i] + " CT [mm]")
        ax.set_ylabel("xyz"[j] + " CT [mm]")
    plt.colorbar(sc, ax=axs[2], label="distance to CT lumen surface [mm]")
    axs[3].hist(np.minimum(r, 20), bins=80, color="tab:blue")
    axs[3].axvline(np.median(r), color="k")
    axs[3].set_xlabel("distance to CT lumen surface [mm] (clipped at 20)")
    axs[3].set_title(f"median {res['residual_mm']['median']:.2f} mm, p90 {res['residual_mm']['p90']:.2f} mm")
    fig.suptitle("US lumen boundary points (colour = residual) on the CT lumen (grey)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_validate(cfg, a):
    """2-fold temporal cross-validation: re-fit on one half of the sweep (starting from the full solution),
    evaluate on the held-out half: vessel points -> CT lumen surface and floor points -> CT plate."""
    from . import register as RG

    session = _session(cfg, a)
    p = rparams(cfg)
    prob, dist, lumen, A, cal, _ = _inputs(cfg, session, persistent=not a.all_components)
    floor, plane = _floor_problem(cfg, session, prob) if p["use_plate"] else (None, None)
    reg = load_json(cfg.out(PHASE, session, "registration.json", mkdir=False))
    flip = bool(reg["lateral_flip_hypothesis"])
    T_full = np.array(reg["T_ct_world"])
    tmed = np.median(prob.f)
    out = {}
    for name, train in (("fit_first_half", prob.f <= tmed), ("fit_second_half", prob.f > tmed)):
        tr, te = prob.subset(train), prob.subset(~train)
        kw, fte = {}, None
        if floor is not None:
            ftr = floor.f <= tmed if name == "fit_first_half" else floor.f > tmed
            kw = {"floor": floor.subset(ftr), "plane": plane, "floor_weight": float(p["floor_weight"])}
            fte = floor.subset(~ftr)
        r0 = RG.refine(tr, dist, T_full, flip, calib=False, max_nfev=150, **kw)
        modes = [("rigid", r0)]
        if p["refine_calibration"]:
            modes.append(("rigid+calib", RG.refine(tr, dist, r0["T_ct_world"], flip, calib=True, loss_scale=float(p["loss_scale_mm"]),
                                                   prior_mm=float(p["calib_prior_mm"]), prior_deg=float(p["calib_prior_deg"]), **kw)))
        out[name] = {"n_train": int(train.sum()), "n_test": int((~train).sum())}
        for mode, r in modes:
            T = r["T_ct_world"]
            dd = dist(te.to_world(flip, r["delta"]) @ T[:3, :3].T + T[:3, 3])
            dT = np.linalg.inv(T_full) @ T
            o = {"train_median_mm": r["median_mm"], "test_median_mm": float(np.median(dd)), "test_p90_mm": float(np.percentile(dd, 90)),
                 "test_inlier_3mm": float((dd < 3).mean()), "vs_full_fit_deg": float(np.degrees(Rotation_angle(dT))),
                 "vs_full_fit_mm": float(np.linalg.norm(dT[:3, 3]))}
            if fte is not None:
                o["test_floor_median_abs_mm"] = float(np.median(np.abs(plane(fte.to_world(flip, r["delta"]) @ T[:3, :3].T + T[:3, 3]))))
            # the full solution evaluated on the same held-out half, for reference
            o["full_fit_test_median_mm"] = float(np.median(dist(te.to_world(flip) @ T_full[:3, :3].T + T_full[:3, 3])))
            out[name][mode] = o
            print(f"[val] {name:15s} {mode:11s}: train {r['median_mm']:.2f} | held-out vessel median {o['test_median_mm']:.2f} mm "
                  f"(full fit {o['full_fit_test_median_mm']:.2f}), p90 {o['test_p90_mm']:.2f}, <3 mm {o['test_inlier_3mm']:.0%}"
                  + (f" | held-out floor {o['test_floor_median_abs_mm']:.2f} mm" if fte is not None else "")
                  + f" | moved {o['vs_full_fit_deg']:.1f} deg / {o['vs_full_fit_mm']:.1f} mm")
    save_json(cfg.out(PHASE, session, "validation.json"), out)


def Rotation_angle(T):
    return np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))


def cmd_overlay(cfg, a):
    session = _session(cfg, a)
    render_overlay(cfg, session, None, out_dir=cfg.out(PHASE, session), video=a.video)


def render_overlay(cfg, session, Tci: dict | None = None, *, out_dir=None, tag: str = "", video: bool = False) -> dict:
    """Green = CT lumen cut by the US plane, blue = CT plate face cut, red = US lumen segmentation
    (persistent tracks). Montage of 16 frames, per-frame agreement table and optional video.
    Tci: {us_frame: T_ct<-image}; default = phase-5 registration applied to the phase-4 poses."""
    from scipy import ndimage as ndi

    from ..phase4_ct_calib import probe_geometry as PG
    from . import register as RG
    from .us_segment import persistent_tracks

    p = rparams(cfg)
    reg = load_json(cfg.out(PHASE, session, "registration.json", mkdir=False))
    T_ct_world = np.array(reg["T_ct_world"])
    Tpi = np.array(reg["T_probe_image_refined"])
    cal = load_json(cfg.out("phase4_probe_calib", "probe_calibration.json", mkdir=False))
    Tpi0 = np.array(cal["T_probe_image"])
    w = np.load(cfg.out("phase4_probe_calib", session, "us_frames_world.npz", mkdir=False))
    Twp = {int(f): T @ np.linalg.inv(Tpi0) for f, T, v in zip(w["us_frame"], w["T_world_image"], w["valid"]) if v}
    if Tci is None:
        Tci = {i: T_ct_world @ Twp[i] @ Tpi for i in Twp}
    out_dir = out_dir or cfg.out(PHASE, session)
    from ..phase4_ct_calib import ct_io

    lumen, A = ct_io.load_mask(cfg.out("phase4_ct", "lumen.nii.gz", mkdir=False))
    L8 = lumen.astype(np.uint8)
    pl = cfg.out(PHASE, "ct_plate.json", mkdir=False)
    plane = RG.Plane(**{k: v for k, v in zip(("normal", "offset"), (load_json(pl)["normal_mm"], load_json(pl)["offset_mm"]))}) if pl.exists() else None
    geo, mask = _us_geo(cfg, session)
    # US lumen components (persistent tracks) for the agreement metric
    c = read_csv_columns(cfg.out(PHASE, session, "us_lumen_components.csv", mkdir=False))
    fr = np.asarray(c["us_frame"], float).astype(int)
    cx, cy, dm = (np.asarray(c[k], float) for k in ("cx_mm", "cy_mm", "eq_diameter_mm"))
    _, keep = persistent_tracks(fr, cx, cy, dm, max_gap=int(p["track_max_gap"]), min_len=int(p["track_min_len"]), min_diam_mm=float(p["track_min_diam_mm"]))
    pts = np.load(cfg.out(PHASE, session, "us_lumen_points.npz", mkdir=False))
    good = set(zip(fr[keep], np.asarray(c["component"], float).astype(int)[keep]))
    pm = np.array([(int(u), int(v)) in good for u, v in zip(pts["us_frame"], pts["component"])])
    # image-plane grid (mm), restricted to the visible sector
    step = 0.5
    xs = np.arange(-110, 110, step)
    ys = np.arange(0, geo["depth_mm"] * geo.get("speed_of_sound_scale", 1.0) + 2, step)
    X, Y = np.meshgrid(xs, ys)
    G = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size), np.ones(X.size)], 1)
    gpx = np.round(PG.image_mm_to_pixels(G[:, :3], geo)).astype(int)
    inb = (gpx[:, 0] >= 0) & (gpx[:, 0] < mask.shape[1]) & (gpx[:, 1] >= 0) & (gpx[:, 1] < mask.shape[0])
    sector = np.zeros(len(G), bool)
    sector[inb] = mask[gpx[inb, 1], gpx[inb, 0]] > 0
    sector = sector.reshape(X.shape)
    Ainv = np.linalg.inv(A)
    frames = sorted(Tci)
    sel = set(frames[k] for k in np.linspace(10, len(frames) - 10, 16).astype(int))
    st = session_streams(cfg, session, ["us"])["us"]
    vw = None
    if video:
        out_v = out_dir / f"overlay_ct_on_us{tag}.mp4"
        bb = geo["bbox_xywh"]
        size = (960, int(960 * bb[3] / bb[2]) // 2 * 2)
        vw = cv2.VideoWriter(str(out_v), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)

    def draw_contours(im, m, color, closed=True):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cc in cs:
            cc = cc.reshape(-1, 2).astype(float)
            mm = np.stack([xs[0] + cc[:, 0] * step, ys[0] + cc[:, 1] * step, np.zeros(len(cc))], 1)
            px = PG.image_mm_to_pixels(mm, geo)
            cv2.polylines(im, [np.round(px).astype(np.int32)], closed, color, 3)

    rows, tiles = [], []
    dil = int(round(5.0 / step))
    for i, _, g in iter_frames(st.video, gray=True):
        if i not in Tci:
            continue
        T = Tci[i]
        P = G @ T.T
        ijk = P[:, :3] @ Ainv[:3, :3].T + Ainv[:3, 3]
        v = (ndi.map_coordinates(L8, ijk.T, order=0, mode="constant").reshape(X.shape) > 0) & sector
        m = pm & (pts["us_frame"] == i)
        hit = None
        if m.any():
            vd = ndi.binary_dilation(v, iterations=dil)
            q = pts["image_mm"][m]
            jx = np.clip(np.round((q[:, 0] - xs[0]) / step).astype(int), 0, len(xs) - 1)
            jy = np.clip(np.round((q[:, 1] - ys[0]) / step).astype(int), 0, len(ys) - 1)
            hit = float(vd[jy, jx].mean())
        rows.append([i, round(float(v.sum() * step * step), 1), int(m.sum()), "" if hit is None else round(hit, 3)])
        if i not in sel and vw is None:
            continue
        im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        if plane is not None:
            sd = plane(P[:, :3]).reshape(X.shape)
            draw_contours(im, (sd < 0) & sector, (255, 128, 0), closed=False)
        draw_contours(im, v, (0, 255, 0))
        for q in pts["px"][m]:
            cv2.circle(im, (int(q[0]), int(q[1])), 3, (0, 0, 255), -1)
        bb = geo["bbox_xywh"]
        im = im[bb[1]:bb[1] + bb[3], bb[0]:bb[0] + bb[2]]
        if vw is not None:
            vf = cv2.resize(im, size)
            cv2.putText(vf, f"US frame {i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            vw.write(vf)
        if i in sel:
            t = cv2.resize(im, (400, int(400 * im.shape[0] / im.shape[1])))
            cv2.putText(t, f"f{i}" + ("" if hit is None else f" hit {hit:.0%}"), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            tiles.append(t)
    if vw is not None:
        vw.release()
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles) - len(tiles) % 4, 4)])
    out = out_dir / f"overlay_ct_on_us{tag}.png"
    cv2.imwrite(str(out), grid)
    write_csv(out_dir / f"overlay_agreement{tag}.csv", ["us_frame", "ct_lumen_area_in_sector_mm2", "n_us_lumen_points", "us_points_within_5mm_of_ct_cut"], rows)
    hits = np.array([r[3] for r in rows if r[3] != ""], float)
    vis = np.array([r[1] > 0 for r in rows])
    summ = {"frames": len(rows), "frames_ct_lumen_visible": int(vis.sum()), "frames_with_us_lumen": int(len(hits)),
            "us_points_within_5mm_of_ct_cut_mean": float(hits.mean()) if len(hits) else None,
            "frames_with_majority_agreement": int((hits > 0.5).sum())}
    save_json(out_dir / f"overlay_summary{tag}.json", summ)
    print(f"[overlay] CT lumen visible in {vis.sum()}/{len(rows)} posed frames; US lumen tracks in {len(hits)} frames, "
          f"{summ['frames_with_majority_agreement']} of them with >50% of the US contour within 5 mm of the CT cut "
          f"(mean {summ['us_points_within_5mm_of_ct_cut_mean']:.0%}) -> {out}" + (f", {out_v}" if vw is not None else ""))
    return summ


def build_parser():
    ap = argparse.ArgumentParser(prog="registration", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("segment-us", "segment-floor", "ct-plate", "register", "validate", "overlay", "run"):
        p = sub.add_parser(c)
        p.add_argument("--session", default="all")
        p.add_argument("--video", action="store_true", help="overlay: also write an overlay video of every posed frame")
        p.add_argument("--all-components", action="store_true",
                       help="use every segmented lumen component, not only temporally persistent tracks")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    cmds = {"segment-us": cmd_segment, "segment-floor": cmd_segment_floor, "ct-plate": cmd_ct_plate, "register": cmd_register,
            "validate": cmd_validate, "overlay": cmd_overlay}
    if a.cmd == "run":
        for c in ("segment-us", "segment-floor", "ct-plate", "register", "validate", "overlay"):
            if c in cmds:
                cmds[c](cfg, a)
        return
    cmds[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
