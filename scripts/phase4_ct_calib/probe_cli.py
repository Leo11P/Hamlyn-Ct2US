"""Phase 4 (probe calibration) CLI — `uv run probe-calib <command>`.

Commands
  geometry   probe axis, cross-section and face roles from the marker map
  preview    camera frames (all cameras) with the probe axis (± direction, 10 mm ticks),
             the mapped markers and, once configured, the predicted transducer face + US sector
  build      T_probe<-image from [probe_geometry] in config.toml + US pixel->mm mapping
  us-world   every unique US frame placed in the world frame (fused track, phase 3b)
  run        geometry + build + us-world

The transducer-face position along the axis (tip_sign, tip_distance_mm) and the image
left/right (lateral_flip) cannot be seen by the markers: they are read on the preview and
written in config.toml; phase 5 refines the whole calibration against the CT.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from ..common.config import Config, add_config_arg, load_config
from ..common.io import load_json, read_csv_columns, save_json, write_csv
from ..common.video import iter_frames
from . import probe_geometry as PG

PHASE = "phase4_probe_calib"


def _session(cfg, a):
    return a.session if a.session not in (None, "all") else cfg.session_names("all")[0]


def _load_map(cfg, session):
    p = cfg.out("phase3_tracking", session, "fused", "marker_map_refined.json", mkdir=False)
    if not p.exists():
        p = cfg.out("phase3_tracking", "marker_map.json", mkdir=False)
    j = load_json(p)
    return {int(k): np.array(v["T_ref_marker"]) for k, v in j["markers"].items()}, float(j["marker_length_mm"]), int(j["reference_marker"]), str(p)


def _pg(cfg):
    p = {"tip_sign": 0, "tip_distance_mm": 0.0, "lateral_flip": False}
    p.update(cfg.section("probe_geometry"))
    return p


def cmd_geometry(cfg, a):
    session = _session(cfg, a)
    mmap, L, ref, src = _load_map(cfg, session)
    geo = PG.axis_from_map(mmap, ref)
    geo["marker_map"] = src
    save_json(cfg.out(PHASE, "probe_geometry.json"), geo)
    print(f"[probe] axis u={np.round(geo['axis_u'], 3).tolist()} through {np.round(geo['axis_point_mm'], 1).tolist()} mm (probe frame)")
    print(f"[probe] cross-section {geo.get('width_mm', float('nan')):.1f} x {geo.get('thickness_mm', float('nan')):.1f} mm; "
          f"wide faces {geo.get('wide_faces')} (elevation), narrow faces {geo.get('narrow_faces')} (lateral); "
          f"normal singular values {np.round(geo['normals_singular_values'], 3).tolist()}")
    return geo


# ----------------------------------------------------------------------------- fused data
def _fused(cfg, session):
    from ..phase3_tracking.cli import _fusion_inputs

    d = cfg.out("phase3_tracking", session, "fused", mkdir=False)
    W = load_json(d / "fusion.json")
    z = np.load(d / "track.npz", allow_pickle=False)
    tr = {k: z[k] for k in z.files}
    streams, _ = _fusion_inputs(cfg, session, W["cameras"][0])
    for o in streams:
        o.t_ref_frames = o.t_ref_frames + W.get("time_offset_refinement_s", {}).get(o.name, 0.0)
    ext = {o.name: np.array(W["T_world_cam"][o.name]) for o in streams if W["T_world_cam"].get(o.name)}
    return W, tr, streams, ext


def _frame_at(o, t_ref):
    i = int(np.argmin(np.abs(o.t_ref_frames - t_ref)))
    t_rel = float(o.t_ref_frames[i] - o.t_ref_frames[0])
    for j, _, img in iter_frames(o.stream.video, gray=False, t_start=max(0.0, t_rel - 0.02)):
        return j, img
    return None, None


def _draw(img, o, ext, f_scale, T_wp, geo, mmap, L, T_pi, us_geo, scale):
    from ..common.aruco import marker_object_points
    from ..phase3_tracking.geometry import apply, inv, to_rt

    K = o.K.copy()
    if f_scale != 1.0 and o is not None and getattr(o, "_is_ref", False):
        K[:2, :2] *= f_scale
    T_cp = inv(ext) @ T_wp
    r, t = to_rt(T_cp)

    def proj(P):
        q, _ = cv2.projectPoints(np.asarray(P, float), r, t, K, o.dist)
        return np.round(q.reshape(-1, 2) * scale).astype(int)

    u = np.array(geo["axis_u"])
    x0 = np.array(geo["axis_point_mm"])
    for sgn, col in ((+1, (0, 200, 255)), (-1, (255, 120, 0))):
        pts = proj([x0 + sgn * s * u for s in range(0, 161, 10)])
        cv2.polylines(img, [pts], False, col, 2)
        for k, p in enumerate(pts):
            cv2.circle(img, tuple(p), 3 if k % 5 else 5, col, -1)
            if k and k % 5 == 0:
                cv2.putText(img, f"{'+' if sgn > 0 else '-'}{k * 10}", tuple(p + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    obj = marker_object_points(L).astype(float)
    for m, Tm in mmap.items():
        cv2.polylines(img, [proj(apply(Tm, obj))], True, (255, 0, 255), 1)
    if T_pi is not None and us_geo is not None:
        sec = apply(T_pi, PG.sector_outline_mm(us_geo))
        cv2.polylines(img, [proj(sec)], True, (0, 255, 0), 2)
        face = apply(T_pi, np.array([[0, 0, 0]]))
        cv2.drawMarker(img, tuple(proj(face)[0]), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 16, 2)
    return img


def cmd_preview(cfg, a):
    session = _session(cfg, a)
    geo = cmd_geometry(cfg, a)
    mmap, L, ref, _ = _load_map(cfg, session)
    W, tr, streams, ext = _fused(cfg, session)
    pg = _pg(cfg)
    us_geo = load_json(cfg.out("phase0_inventory", "us_geometry", f"{session}.json", mkdir=False))
    T_pi = PG.image_to_probe(geo, int(pg["tip_sign"]), float(pg["tip_distance_mm"]), bool(pg["lateral_flip"])) if pg["tip_sign"] else None
    ok = np.where(tr["valid_smooth"] & (tr["n_cameras"] >= 2))[0]
    if a.times:
        ks = [int(np.argmin(np.abs(tr["t_ref"] - (tr["t_ref"][0] + t)))) for t in a.times]
    else:
        ks = [ok[int(i)] for i in np.linspace(0, len(ok) - 1, a.n + 2)[1:-1]] if len(ok) else []
    rows = []
    pw = a.width
    for k in ks:
        panels = []
        for c, o in enumerate(streams):
            o._is_ref = c == 0
            j, img = _frame_at(o, tr["t_ref"][k])
            if img is None or o.name not in ext:
                continue
            s = pw / img.shape[1]
            img = cv2.resize(img, (pw, int(img.shape[0] * s)))
            img = _draw(img, o, ext[o.name], W.get("reference_focal_scale", 1.0), tr["T_smooth"][k], geo, mmap, L, T_pi, us_geo, s)
            cv2.putText(img, f"{o.name} t={tr['t_ref'][k] - tr['t_ref'][0]:.1f}s", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            panels.append(img)
        h = max(p.shape[0] for p in panels)
        panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT) for p in panels]
        rows.append(np.hstack(panels))
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    out = cfg.out(PHASE, "preview.png")
    cv2.imwrite(str(out), np.vstack(rows))
    print(f"[probe] wrote {out}\n  orange/cyan dots: probe axis every 10 mm in the -/+ direction (labels every 50 mm)."
          f"\n  Read where the transducer face is and set config.toml [probe_geometry] tip_sign / tip_distance_mm"
          + ("" if T_pi is None else "\n  green: predicted transducer face (x) and US sector with the current calibration"))


def cmd_build(cfg, a):
    session = _session(cfg, a)
    geo = load_json(cfg.out(PHASE, "probe_geometry.json", mkdir=False)) if cfg.out(PHASE, "probe_geometry.json", mkdir=False).exists() else cmd_geometry(cfg, a)
    pg = _pg(cfg)
    if not pg["tip_sign"] or not pg["tip_distance_mm"]:
        raise SystemExit("Set [probe_geometry] tip_sign and tip_distance_mm in config.toml (see `uv run probe-calib preview`)")
    us_geo = load_json(cfg.out("phase0_inventory", "us_geometry", f"{session}.json", mkdir=False))
    T = PG.image_to_probe(geo, int(pg["tip_sign"]), float(pg["tip_distance_mm"]), bool(pg["lateral_flip"]))
    alts = {"lateral_flipped": PG.image_to_probe(geo, int(pg["tip_sign"]), float(pg["tip_distance_mm"]), not bool(pg["lateral_flip"])).tolist()}
    res = {"session": session, "T_probe_image": T.tolist(), "image_frame": "origin = centre of the transducer face; x lateral, y depth, z elevation (mm)",
           "probe_frame": "frame of the reference marker (3)", "config": pg, "geometry": geo, "us_geometry": us_geo,
           "alternatives": alts,
           "uncertainty": "initial guess: tip position ~±10 mm, orientation ~±5-10 deg, image left/right ambiguous (see alternatives); refined in phase 5"}
    p = save_json(cfg.out(PHASE, "probe_calibration.json"), res)
    print(f"[probe] T_probe<-image:\n{np.round(T, 3)}\n[probe] wrote {p}")
    # sanity: a pixel at the centre of the sector, 50 mm deep
    c = PG.image_mm_to_pixels(np.array([[0, 50, 0]]), us_geo)[0]
    back = PG.pixels_to_image_mm(c[None], us_geo)[0]
    print(f"[probe] check: image (0, 50) mm -> pixel {np.round(c, 1).tolist()} -> {np.round(back, 2).tolist()} mm")
    return res


def cmd_us_world(cfg, a):
    from ..phase3_tracking.geometry import apply

    session = _session(cfg, a)
    cal = load_json(cfg.out(PHASE, "probe_calibration.json", mkdir=False))
    T_pi = np.array(cal["T_probe_image"])
    src = cfg.out("phase3_tracking", session, "fused" if a.track == "fused" else a.track, "track_us.csv", mkdir=False)
    c = read_csv_columns(src)
    from scipy.spatial.transform import Rotation

    n = len(c["us_frame"])
    T_wi = np.full((n, 4, 4), np.nan)
    valid = c["valid"].astype(bool)
    for k in np.where(valid)[0]:
        T_wp = np.eye(4)
        T_wp[:3, :3] = Rotation.from_quat([c["qx"][k], c["qy"][k], c["qz"][k], c["qw"][k]]).as_matrix()
        T_wp[:3, 3] = [c["tx"][k], c["ty"][k], c["tz"][k]]
        T_wi[k] = T_wp @ T_pi
    d = cfg.out(PHASE, session)
    np.savez(d / "us_frames_world.npz", us_frame=c["us_frame"].astype(int), t_ref=c["t_ref"], valid=valid, T_world_image=T_wi,
             T_probe_image=T_pi)
    rows = [[int(c["us_frame"][k]), f"{c['t_ref'][k]:.6f}", int(valid[k]),
             *[f"{x:.3f}" for x in (T_wi[k][:3, 3] if valid[k] else [np.nan] * 3)],
             *[f"{x:.5f}" for x in (T_wi[k][:3, :3].T.ravel() if valid[k] else [np.nan] * 9)]] for k in range(n)]
    write_csv(d / "us_frames_world.csv", ["us_frame", "t_ref", "valid", "ox", "oy", "oz", "xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"], rows)
    # QC: swept sectors in the world frame
    us_geo = cal["us_geometry"]
    sec = PG.sector_outline_mm(us_geo, n=12)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(16, 5.5))
    idx = np.where(valid)[0][:: max(1, valid.sum() // 60)]
    for ax, (i, j, lab) in zip(axs, [(0, 2, "x-z (top)"), (0, 1, "x-y (front)"), (2, 1, "z-y (side)")]):
        for k in idx:
            P = apply(T_wi[k], sec)
            ax.plot(P[:, i], P[:, j], "-", lw=0.5, color=plt.cm.viridis(k / n))
        O = T_wi[valid][:, :3, 3]
        ax.plot(O[:, i], O[:, j], "k.", ms=1)
        ax.plot(0, 0, "^", ms=10, color="tab:blue")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(lab)
        ax.set_xlabel("xyz"[i] + " [mm]")
        ax.set_ylabel("xyz"[j] + " [mm]")
        ax.grid(alpha=0.3)
    fig.suptitle(f"{session}: US sectors in the world frame ({a.track} track; colour = time; triangle = RealSense)")
    fig.tight_layout()
    fig.savefig(d / "us_sectors_world.png", dpi=120)
    plt.close(fig)
    print(f"[probe] {valid.sum()}/{n} US frames placed in the world frame -> {d / 'us_frames_world.npz'}")


def build_parser():
    ap = argparse.ArgumentParser(prog="probe-calib", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("geometry", "build", "run"):
        p = sub.add_parser(c)
        p.add_argument("--session", default="all")
    p = sub.add_parser("preview")
    p.add_argument("--session", default="all")
    p.add_argument("--n", type=int, default=3, help="number of instants (multi-camera, evenly spaced)")
    p.add_argument("--times", type=float, nargs="*", help="explicit times [s] from the start of the fused track")
    p.add_argument("--width", type=int, default=640)
    p = sub.add_parser("us-world")
    p.add_argument("--session", default="all")
    p.add_argument("--track", default="fused", help="'fused' (phase 3b) or a camera name (single-camera track)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "run":
        a.track = "fused"
        cmd_geometry(cfg, a)
        cmd_build(cfg, a)
        cmd_us_world(cfg, a)
        return
    {"geometry": cmd_geometry, "preview": cmd_preview, "build": cmd_build, "us-world": cmd_us_world}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
