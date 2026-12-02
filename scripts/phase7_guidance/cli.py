"""Phase 7 - Module 1: plane guidance (sweep 2).

Target: the phase-4 measurement plane (orthogonal to the main vessel in its straightest stretch) or a
custom plane ([guidance] in config.toml). For every posed frame:
  plane error   angle between the normals, plane-to-target distance, centroid distance (target centre vs
                centroid of the nearest vessel cut in the current plane)
  manoeuvres    slide (mm, along elevation), tilt / rotate (deg, align the normal), rock (deg, centre the target)
  checks        target inside the field of view, depth setting
  instructions  e.g. "slide 8 mm towards the marker 3 face", "tilt 15 deg (beam towards the marker 2 side)"

  compute   guidance.csv + guidance_summary.json
  plot      guidance_timeline.png (did the operator converge?)
  render    montage + replay video with the instructions and the target-plane line on the US image
  run       compute + plot + render --video
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..common.config import add_config_arg, load_config
from ..common.io import save_json, write_csv
from ..phase6_overlay.scene import Scene, load_contours
from .guidance import Target, aligned, instructions, plane_error, probe_directions, probe_move, target_pose, up_vector

PHASE = "phase7_guidance"


def params(cfg) -> dict:
    p = {"target": "measurement_plane", "tol_angle_deg": 10.0, "tol_slide_mm": 5.0, "tol_rock_deg": 8.0,
         "tol_move_mm": 5.0, "tol_rot_deg": 8.0, "probe_stl": "", "probe_stl_T_image_model": None, "probe_notch_side": "left",
         "probe_render_cell_mm": 3.0}
    p.update(cfg.section("guidance"))
    return p


def _session(cfg, a):
    return a.session if getattr(a, "session", None) not in (None, "all") else cfg.session_names("all")[0]


def _tol(p):
    return {"angle_deg": float(p["tol_angle_deg"]), "slide_mm": float(p["tol_slide_mm"]), "rock_deg": float(p["tol_rock_deg"])}


def compute(cfg, session, S=None):
    p = params(cfg)
    S = S or Scene(cfg, session)
    C = load_contours(cfg.out("phase6_overlay", session, "contours.npz", mkdir=False))
    tgt = Target.from_config(S, p)
    dirs = probe_directions(cfg, session)
    up = up_vector(cfg, S)
    rows = []
    for k in range(len(S.frames)):
        e = plane_error(S, k, tgt, C.get(int(S.frames[k]), []))
        e["aligned"] = aligned(e, _tol(p))
        e.update(probe_move(S, k, target_pose(S, k, tgt, up), up))
        text = instructions(e, dirs, S.geo, tgt, _tol(p))
        e["instructions"] = " | ".join(move_instructions(e, dirs, p) + [t for t in text if "depth" in t])
        e["instructions_text"] = " | ".join(text)
        rows.append(e)
    return rows, tgt, dirs


def move_instructions(e: dict, dirs: dict, p: dict) -> list[str]:
    """Short text that goes with the arrows / 3D probe: translation on the resting plane, then rotation."""
    out = []
    lat, fwd = e["move_lateral_mm"], e["move_elevation_mm"]
    mv = []
    if abs(lat) >= float(p["tol_move_mm"]):
        mv.append(f"{abs(lat):.0f} mm {'right' if lat > 0 else 'left'} ({dirs['+x' if lat > 0 else '-x']} side)")
    if abs(fwd) >= float(p["tol_move_mm"]):
        mv.append(f"{abs(fwd):.0f} mm {'up' if fwd > 0 else 'down'} ({dirs['+z' if fwd > 0 else '-z']} face)")
    if e.get("lift_mm", 0.0) >= float(p["tol_move_mm"]):
        mv.append(f"lift the probe {e['lift_mm']:.0f} mm")
    if mv:
        out.append("move " + " and ".join(mv))
    if e["rot_total_deg"] >= float(p["tol_rot_deg"]):
        out.append(f"rotate the probe {e['rot_total_deg']:.0f} deg to match the green probe")
    if not out:
        out.append("on target: hold still and freeze")
    return out


def cmd_compute(cfg, a):
    session = _session(cfg, a)
    p = params(cfg)
    rows, tgt, dirs = compute(cfg, session)
    d = cfg.out(PHASE, session)
    keys = list(rows[0].keys())
    write_csv(d / "guidance.csv", keys, [[r[k] if not isinstance(r[k], float) else round(r[k], 3) for k in keys] for r in rows])
    t = np.array([r["t_s"] for r in rows])
    ang = np.array([r["angle_deg"] for r in rows])
    dist = np.array([r["plane_distance_mm"] for r in rows])
    al = np.array([r["aligned"] for r in rows])
    err = ang / float(p["tol_angle_deg"]) + dist / float(p["tol_slide_mm"])       # 2 = on the tolerance boundary
    kb = int(np.argmin(err))
    n = len(rows)
    q = max(1, n // 4)
    dt = np.r_[np.diff(t), 0]
    summ = {"target": {"name": tgt.name, "point_mm": tgt.p.tolist(), "normal": tgt.n.tolist(), "radius_mm": tgt.r},
            "probe_directions": dirs, "tolerance": _tol(p),
            "best_frame": rows[kb], "time_aligned_s": float(dt[al].sum()), "frames_aligned": int(al.sum()),
            "error_index_first_quarter_median": float(np.median(err[:q])), "error_index_last_quarter_median": float(np.median(err[-q:])),
            "converged": bool(al[-q:].mean() > 0.5),
            "note": "error index = angle/tol_angle + plane distance/tol_slide (<= 2 within tolerance on both)"}
    save_json(d / "guidance_summary.json", summ)
    from ..phase6_overlay.scene import Scene as _S
    from .probe_model import alignment_qc, load_probe, marker_surface_check, resolve_path, write_stl_model

    S0 = _S(cfg, session)
    V, F, part, markers = load_probe(cfg, session, S0.geo, p)
    user = str(p.get("probe_stl", "") or "")
    name = "probe_model_aligned_image_frame.stl" if user else "probe_model_parametric.stl"
    out_stl = d / name
    if not user or resolve_path(cfg, user).resolve() != out_stl.resolve():          # never overwrite the user's STL
        write_stl_model(out_stl, V, F)
    save_json(d / "probe_model_markers.json", {str(m): {"centre_mm": c.tolist(), "normal": n.tolist()} for m, (c, n, _, _) in markers.items()})
    alignment_qc(d / "probe_model_qc.png", V, F, part, markers, S0.sector)
    if user:
        info = dict(getattr(load_probe, "info", {}))
        info["marker_centre_to_surface_mm"] = marker_surface_check(V[part != 3] if len(part) == len(V) else V, markers)
        save_json(d / "probe_stl_alignment.json", info)
        print(f"[guidance] probe STL {user}: {info.get('n_stl_faces')} faces ({info.get('n_render_faces')} for rendering), pose "
              f"{info.get('source')}; length {info.get('length_mm', float('nan')):.0f} mm, head {info.get('head_width_mm', float('nan')):.0f} mm, "
              f"notch on the image {info.get('notch_side_in_image', '?')}; marker centre -> surface "
              f"{ {k: round(v, 1) for k, v in info['marker_centre_to_surface_mm'].items()} } mm -> {d / 'probe_stl_alignment.json'}")
    b = rows[kb]
    print(f"[guidance] target = {tgt.name}; probe directions {dirs}")
    print(f"[guidance] closest approach: US frame {b['us_frame']} at t = {b['t_s']:.1f} s: angle {b['angle_deg']:.0f} deg, "
          f"plane distance {b['plane_distance_mm']:.0f} mm, centroid distance {b['centroid_distance_mm']:.0f} mm -> \"{b['instructions']}\"")
    print(f"[guidance] aligned (angle <= {p['tol_angle_deg']} deg, distance <= {p['tol_slide_mm']} mm, target in view) in {al.sum()} frames "
          f"({summ['time_aligned_s']:.1f} s); error index first/last quarter {summ['error_index_first_quarter_median']:.1f} / "
          f"{summ['error_index_last_quarter_median']:.1f}; converged: {summ['converged']}")


def _load_rows(cfg, session):
    import csv

    with open(cfg.out(PHASE, session, "guidance.csv", mkdir=False)) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k in ("instructions",):
                continue
            if v in ("True", "False"):
                r[k] = v == "True"
            else:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


def cmd_plot(cfg, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    session = _session(cfg, a)
    p = params(cfg)
    rows = _load_rows(cfg, session)
    summ = json.load(open(cfg.out(PHASE, session, "guidance_summary.json", mkdir=False)))
    t = np.array([r["t_s"] for r in rows])
    g = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    al = np.array([r["aligned"] for r in rows], bool)
    fov = np.array([r["target_in_fov"] for r in rows], bool)
    fig, axs = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    axs[0].plot(t, g("angle_deg"), "k-", lw=1.2, label="angle between normals")
    axs[0].plot(t, g("tilt_deg"), "-", lw=0.8, label="tilt")
    axs[0].plot(t, g("rotate_deg"), "-", lw=0.8, label="rotate")
    axs[0].axhspan(-p["tol_angle_deg"], p["tol_angle_deg"], color="g", alpha=0.1)
    axs[0].set_ylabel("deg")
    axs[0].legend(ncol=3, loc="upper right")
    axs[1].plot(t, g("slide_mm"), "-", lw=1.2, label="slide (signed plane distance)")
    axs[1].plot(t, g("centroid_distance_mm"), ".", ms=2, label="centroid distance")
    axs[1].axhspan(-p["tol_slide_mm"], p["tol_slide_mm"], color="g", alpha=0.1)
    axs[1].set_ylabel("mm")
    axs[1].set_ylim(-200, 200)
    axs[1].legend(loc="upper right")
    axs[2].plot(t, g("move_lateral_mm"), "-", lw=1, label="move right(+)/left(-) [mm]")
    axs[2].plot(t, g("move_elevation_mm"), "-", lw=1, label="move up(+)/down(-) [mm]")
    axs[2].plot(t, g("rot_total_deg"), "k-", lw=1, label="rotation to the target probe [deg]")
    axs[2].axhspan(-p["tol_move_mm"], p["tol_move_mm"], color="g", alpha=0.1)
    axs[2].set_ylim(-250, 250)
    axs[2].legend(loc="upper right", ncol=3)
    err = g("angle_deg") / p["tol_angle_deg"] + g("plane_distance_mm") / p["tol_slide_mm"]
    axs[3].semilogy(t, err, "k-", lw=1)
    axs[3].axhline(2, color="g", ls="--", label="tolerance")
    axs[3].fill_between(t, 0.1, 1e3, where=al, color="g", alpha=0.2, label="aligned")
    axs[3].fill_between(t, 0.1, 1e3, where=fov & ~al, color="y", alpha=0.15, label="target in view")
    b = summ["best_frame"]
    axs[3].axvline(b["t_s"], color="m", lw=1)
    axs[3].text(b["t_s"], 300, f" closest: f{int(b['us_frame'])}", color="m")
    axs[3].set_ylim(0.3, 1e3)
    axs[3].set_ylabel("error index")
    axs[3].set_xlabel("time [s]")
    axs[3].legend(loc="upper right", ncol=3)
    fig.suptitle(f"Plane guidance to the {summ['target']['name']} - converged: {summ['converged']}")
    fig.tight_layout()
    out = cfg.out(PHASE, session, "guidance_timeline.png")
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"[guidance] timeline -> {out}")


def target_line_drawer(S, scr, tgt):
    """Draw the intersection of the target plane with the US plane (magenta) and the target centre."""
    import cv2

    from ..phase6_overlay.display import dashed_polyline, put

    def draw(im, k):
        R, o = S.T[k][:3, :3], S.T[k][:3, 3]
        a = R.T @ tgt.n
        q = R.T @ (tgt.p - o)
        rhs = a @ q
        xs = np.linspace(-120, 120, 400)
        if abs(a[1]) > abs(a[0]):
            pts = np.c_[xs, (rhs - a[0] * xs) / a[1]]
        elif abs(a[0]) > 1e-6:
            pts = np.c_[(rhs - a[1] * (xs + 120) * 0.8) / a[0], (xs + 120) * 0.8]
        else:
            pts = np.zeros((0, 2))
        ins = S.sector.inside(pts[:, 0], pts[:, 1]) if len(pts) else np.zeros(0, bool)
        if ins.sum() > 2:
            dashed_polyline(im, scr.mm_to_screen(pts[ins]), (255, 0, 255), 2, dash=14, closed=False)
        if abs(q[2]) < 2 * tgt.r and S.sector.inside(q[0], q[1]):
            c = scr.mm_to_screen(q[None, :2])[0].astype(int)
            cv2.drawMarker(im, tuple(c), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
            put(im, "target", tuple(c + [14, 24]), 0.7, (255, 0, 255), 2)

    return draw


def guidance_panels(cfg, session, S, compact: bool = False, move: bool = True):
    """k -> [3D rotation widget, (move-arrows widget)] (compact: smaller, for the final replay; move=False: STL
    box only). With held=True, k is the last tracked frame and the probe is shown frozen in that pose."""
    from .probe_model import load_probe
    from .widgets import MoveWidget, RotationWidget

    p = params(cfg)
    tgt = Target.from_config(S, p)
    up = up_vector(cfg, S)
    dirs = probe_directions(cfg, session)
    V, F, part, markers = load_probe(cfg, session, S.geo, p)
    rw = RotationWidget(V, F, part, markers, dirs, size=(460, 235) if compact else (460, 300))
    body = part != 3                                               # footprint from the probe body (not the marker patches)
    mw = MoveWidget(dirs, size=(460, 150) if compact else (460, 190), width_mm=float(np.ptp(V[np.unique(F[body]), 0])),
                    thick_mm=float(np.ptp(V[np.unique(F[body]), 2])))
    if compact:
        rw.rend.scale *= 0.78

    def panels(k, held: bool = False):
        if k is None:
            out = [rw.draw(None, None, up, None, 0, held=held)]
            return out + ([mw.draw(None, 0)] if move else [])
        if held:                                       # tracking lost: only the last tracked pose, no correction
            out = [rw.draw(S.T[k][:3, :3], None, up, None, float(p["tol_rot_deg"]), held=True)]
            return out + ([mw.draw(None, 0)] if move else [])
        Ts = target_pose(S, k, tgt, up)
        mv = probe_move(S, k, Ts, up)
        out = [rw.draw(S.T[k][:3, :3], Ts[:3, :3], up, mv, float(p["tol_rot_deg"]))]
        return out + ([mw.draw(mv, float(p["tol_move_mm"]))] if move else [])

    return panels


def guidance_lines(r, ok_color=(0, 255, 0)):
    head = (f"PLANE  {r['angle_deg']:.0f} deg   slide {r['slide_mm']:+.0f} mm", ok_color if r["aligned"] else (0, 200, 255))
    ins = [(("> " + s), (255, 255, 255), 0.55) for s in str(r["instructions"]).split(" | ")[:3]]
    return [head] + ins


def cmd_render(cfg, a):
    from ..phase6_overlay.cli import render_replay
    from ..phase6_overlay.display import Screen

    session = _session(cfg, a)
    p = params(cfg)
    S = Scene(cfg, session, need_cbct=True)
    C = load_contours(cfg.out("phase6_overlay", session, "contours.npz", mkdir=False))
    rows = {int(r["us_frame"]): r for r in _load_rows(cfg, session)}
    tgt = Target.from_config(S, p)
    scr = Screen(S)
    draw = target_line_drawer(S, scr, tgt)
    d = cfg.out(PHASE, session)
    summ = json.load(open(d / "guidance_summary.json"))
    best = int(summ["best_frame"]["us_frame"])
    frames = a.frames or sorted({best, *[int(f) for f in np.array(sorted(rows))[np.linspace(0, len(rows) - 1, 5).astype(int)]]})
    render_replay(cfg, session, S, scr, C, d / "replay_guidance.mp4" if a.video else None, d / "render_guidance.png",
                  lambda k: [],
                  extra_fn=lambda im, k, cs: draw(im, k), panels_fn=guidance_panels(cfg, session, S, move=False), frames_montage=frames)


def build_parser():
    ap = argparse.ArgumentParser(prog="guidance", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("compute", "plot", "render", "run"):
        q = sub.add_parser(c)
        q.add_argument("--session", default="all")
        q.add_argument("--video", action="store_true")
        q.add_argument("--frames", type=int, nargs="*")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "run":
        a.video = True
        for f in (cmd_compute, cmd_plot, cmd_render):
            f(cfg, a)
        return
    {"compute": cmd_compute, "plot": cmd_plot, "render": cmd_render}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
