"""Phase 10 - Module 4: combined explainable score and feedback (sweep 2).

For every posed frame with a measurable vessel cut (phase 9):
  geometric score   plane error to the target (phase 7) and predicted visibility at the two caliper points
                    (proximal / distal ends of the axial caliper, phase 8 model)
  image score       contrast-to-noise ratio lumen vs wall ring (on the US image) and measured edge sharpness
                    (phase 8, edge strength along the wall normal)
  total             weighted geometric mean of the four components, 0-100
  feedback          rule-based explanations, e.g. "edge at 9 o'clock predicted invisible: beam is tangent to the
                    wall (incidence 82 deg); rock ~25 deg (beam towards the marker 4 side)"

  compute   score.csv + score_summary.json
  plot      score_timeline.png
  render    montage of the best / worst frames and, with --video, the final replay with every module
  run       compute + plot + render --video
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from ..common.config import add_config_arg, load_config
from ..common.io import save_json, write_csv
from ..common.streams import session_streams
from ..common.video import iter_frames
from ..phase6_overlay.scene import Scene, load_contours
from ..phase7_guidance.guidance import probe_directions
from ..phase8_visibility.visibility import predict
from ..phase9_measure.measure import measures
from .score import align_to_axis, clock, cnr, explain

PHASE = "phase10_score"


def params(cfg) -> dict:
    p = {"w_plane": 0.3, "w_vis": 0.2, "w_cnr": 0.25, "w_edge": 0.25, "sigma_angle_deg": 15.0, "sigma_dist_mm": 15.0,
         "cnr_scale": 1.5, "floor": 0.02,
         "th_angle_deg": 10.0, "th_dist_mm": 5.0, "th_obliquity_deg": 20.0, "th_vis": 0.3, "th_cnr": 1.0, "th_edge": 0.4}
    p.update(cfg.section("score"))
    return p


def _session(cfg, a):
    return a.session if getattr(a, "session", None) not in (None, "all") else cfg.session_names("all")[0]


def _read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v in ("True", "False"):
                r[k] = v == "True"
            else:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


def _inputs(cfg, session):
    S = Scene(cfg, session)
    C = load_contours(cfg.out("phase6_overlay", session, "contours.npz", mkdir=False))
    G = {int(r["us_frame"]): r for r in _read_csv(cfg.out("phase7_guidance", session, "guidance.csv", mkdir=False))}
    M = {}
    for r in _read_csv(cfg.out("phase9_measure", session, "measurements.csv", mkdir=False)):
        M.setdefault(int(r["us_frame"]), []).append(r)
    z = np.load(cfg.out("phase8_visibility", session, "visibility_points.npz", mkdir=False))
    E = {}
    for f, c, e in zip(z["us_frame"], z["contour"], z["edge_normal"]):
        E.setdefault((int(f), int(c)), []).append(float(e))
    E = {k: float(np.median(v)) for k, v in E.items()}
    pts = np.load(cfg.out("phase5_registration", session, "us_lumen_points.npz", mkdir=False))
    return S, C, G, M, E, pts


def cmd_compute(cfg, a):
    session = _session(cfg, a)
    p = params(cfg)
    S, C, G, M, E, pts = _inputs(cfg, session)
    dirs = probe_directions(cfg, session)
    ref_edge = float(np.percentile(list(E.values()), 90)) if E else 1.0
    th = {"angle_deg": p["th_angle_deg"], "dist_mm": p["th_dist_mm"], "obliquity_deg": p["th_obliquity_deg"], "vis": p["th_vis"],
          "cnr": p["th_cnr"], "edge": p["th_edge"]}
    beam = lambda c: S.sector.beam_dir(np.array([c[0]]), np.array([c[1]]))[0]  # noqa: E731
    w = np.array([p["w_plane"], p["w_vis"], p["w_cnr"], p["w_edge"]], float)
    rows = []
    st = session_streams(cfg, session, ["us"])["us"]
    for i, _, g in iter_frames(st.video, gray=True):
        k = S.pos.get(int(i))
        if k is None:
            continue
        gr = G[int(i)]
        guidance = str(gr["instructions"]).split(" | ")
        ctx = {"weight": float(S.weight[k]), "guidance": guidance, "plane_angle": gr["angle_deg"], "plane_dist": gr["plane_distance_mm"],
               "primary": None}
        s_plane = float(np.exp(-0.5 * (gr["angle_deg"] / p["sigma_angle_deg"]) ** 2) * np.exp(-0.5 * (gr["plane_distance_mm"] / p["sigma_dist_mm"]) ** 2))
        row = {"us_frame": int(i), "t_s": float(S.t[k] - S.t[0]), "weight": ctx["weight"], "has_cut": False, "s_plane": s_plane,
               "s_vis": np.nan, "s_cnr": np.nan, "s_edge": np.nan, "cnr": np.nan, "edge": np.nan, "score": 0.0, "geometric": np.nan, "image": np.nan,
               "label": "", "true_d_mm": np.nan, "obliquity_deg": np.nan, "caliper_V_proximal": np.nan, "caliper_V_distal": np.nan}
        if int(i) in M:
            r = max(M[int(i)], key=lambda r: (r["us_matched"], r["true_eq_mm"]))
            c = C[int(i)][int(r["contour"])]
            ms = measures(c.xy, beam)
            pr = predict(S.sector, c.xy, c.normal)
            cps = {}
            for name, end in zip(("proximal", "distal"), ms["axial_caliper_pts"]):
                j = int(np.argmin(np.linalg.norm(c.xy - end, axis=1)))
                d = pr["beam"][j]
                n2 = pr["n2"][j] * (1 if pr["n2"][j] @ d >= 0 else -1)
                cps[name] = {"V": float(pr["V"][j]), "theta": float(pr["theta_deg"][j]), "nz": float(pr["nz"][j]),
                             "clock": clock(c.xy[j], ms["centroid"]), "rock_sign": float(np.sign((n2 - d)[0]) or 1.0)}
            s_vis = min(cp["V"] for cp in cps.values())
            # CNR on the matched US lumen if any, else on the expected (CT) lumen eroded by 1 mm
            if r["us_matched"]:
                m = (pts["us_frame"] == i) & (pts["component"] == int(r["us_component"]))
                cval = cnr(g, S.geo, pts["image_mm"][m][:, :2])
            else:
                cval = cnr(g, S.geo, c.xy, erode_mm=1.0)
            s_cnr = float(1 - np.exp(-cval / p["cnr_scale"])) if np.isfinite(cval) else np.nan
            ev = E.get((int(i), int(r["contour"])), np.nan)
            s_edge = float(np.clip(ev / ref_edge, 0, 1)) if np.isfinite(ev) else np.nan
            cen3 = S.to_ct(k, ms["centroid"][None])[0]
            _, tan, _, _ = S.nearest_centerline(cen3)
            at, ar, ao = align_to_axis(S.T[k][:3, :3], tan)
            ctx.update({"primary": c, "obliquity": float(r["alpha_deg"]), "chord_factor": float(r["chord_factor_pred"]), "axis_tilt": at,
                        "axis_rotate": ar, "caliper_points": cps, "cnr": cval, "edge": ev, "s_edge": s_edge if np.isfinite(s_edge) else 1.0,
                        "focus_cm": float(ms["centroid"][1] / S.sector.k / 10), "true_d": float(r["true_eq_mm"])})
            comp = np.array([s_plane, s_vis, s_cnr if np.isfinite(s_cnr) else 0.5, s_edge if np.isfinite(s_edge) else 0.5])
            lg = np.log(np.maximum(comp, p["floor"]))
            total = float(100 * np.exp((w * lg).sum() / w.sum()))
            row.update({"has_cut": True, "s_vis": s_vis, "s_cnr": s_cnr, "s_edge": s_edge, "cnr": cval, "edge": ev, "score": total,
                        "geometric": float(100 * np.exp((w[:2] * lg[:2]).sum() / w[:2].sum())),
                        "image": float(100 * np.exp((w[2:] * lg[2:]).sum() / w[2:].sum())),
                        "label": c.label, "true_d_mm": float(r["true_eq_mm"]), "obliquity_deg": float(r["alpha_deg"]),
                        "caliper_V_proximal": cps["proximal"]["V"], "caliper_V_distal": cps["distal"]["V"]})
        msgs = explain(ctx, dirs, th)
        row["feedback"] = " | ".join(m[1] for m in msgs[:4])
        rows.append(row)
    d = cfg.out(PHASE, session)
    keys = list(rows[0].keys())
    write_csv(d / "score.csv", keys, [[round(r[k], 4) if isinstance(r[k], float) else r[k] for k in keys] for r in rows])
    cut = [r for r in rows if r["has_cut"]]
    best = sorted(cut, key=lambda r: -r["score"])[:5]
    summ = {"frames": len(rows), "frames_with_measurable_cut": len(cut),
            "score_median_on_cuts": float(np.median([r["score"] for r in cut])) if cut else None,
            "image_score_median": float(np.nanmedian([r["image"] for r in cut])) if cut else None,
            "geometric_score_median": float(np.nanmedian([r["geometric"] for r in cut])) if cut else None,
            "best_frames": [{k: r[k] for k in ("us_frame", "t_s", "score", "geometric", "image", "label", "feedback")} for r in best],
            "weights": {"plane": p["w_plane"], "visibility": p["w_vis"], "cnr": p["w_cnr"], "edge": p["w_edge"]},
            "edge_reference": ref_edge}
    save_json(d / "score_summary.json", summ)
    print(f"[score] {len(cut)}/{len(rows)} posed frames with a measurable vessel cut; median score {summ['score_median_on_cuts']:.0f} "
          f"(geometric {summ['geometric_score_median']:.0f}, image {summ['image_score_median']:.0f})")
    for r in best[:3]:
        print(f"[score] f{r['us_frame']} t = {r['t_s']:.1f} s: score {r['score']:.0f} (geometric {r['geometric']:.0f}, image {r['image']:.0f}) -> {r['feedback']}")


def cmd_plot(cfg, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    session = _session(cfg, a)
    rows = _read_csv(cfg.out(PHASE, session, "score.csv", mkdir=False))
    t = np.array([r["t_s"] for r in rows])
    g = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    cut = np.array([r["has_cut"] for r in rows], bool)
    fig, axs = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    axs[0].plot(t[cut], g("score")[cut], "k.-", lw=0.8, ms=4, label="total")
    axs[0].plot(t[cut], g("geometric")[cut], ".", ms=3, label="geometric")
    axs[0].plot(t[cut], g("image")[cut], ".", ms=3, label="image")
    axs[0].set_ylabel("score (0-100)")
    axs[0].legend()
    for k, lab in (("s_plane", "plane"), ("s_vis", "visibility at calipers")):
        axs[1].plot(t[cut], g(k)[cut], ".", ms=3, label=lab)
    axs[1].set_ylabel("geometric components")
    axs[1].legend()
    for k, lab in (("s_cnr", "CNR"), ("s_edge", "edge sharpness")):
        axs[2].plot(t[cut], g(k)[cut], ".", ms=3, label=lab)
    axs[2].set_ylabel("image components")
    axs[2].set_xlabel("time [s]")
    axs[2].legend()
    fig.tight_layout()
    out = cfg.out(PHASE, session, "score_timeline.png")
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"[score] timeline -> {out}")


def cmd_render(cfg, a):
    from ..phase6_overlay.cli import render_replay, status_lines
    from ..phase6_overlay.display import Screen
    from ..phase7_guidance.cli import guidance_panels
    from ..phase7_guidance.cli import params as gparams
    from ..phase7_guidance.cli import target_line_drawer
    from ..phase7_guidance.guidance import Target
    from ..phase8_visibility.cli import params as vparams
    from ..phase8_visibility.cli import visibility_colours
    from ..phase9_measure.cli import caliper_drawer

    session = _session(cfg, a)
    S = Scene(cfg, session, need_cbct=True)
    C = load_contours(cfg.out("phase6_overlay", session, "contours.npz", mkdir=False))
    rows = {int(r["us_frame"]): r for r in _read_csv(cfg.out(PHASE, session, "score.csv", mkdir=False))}
    meas = {}
    for r in _read_csv(cfg.out("phase9_measure", session, "measurements.csv", mkdir=False)):
        meas.setdefault(int(r["us_frame"]), []).append(r)
    scr = Screen(S)
    tline = target_line_drawer(S, scr, Target.from_config(S, gparams(cfg)))
    calip = caliper_drawer(S, scr, meas)
    vp = vparams(cfg)

    def lines(k):
        base = status_lines(S, k)
        if k is None:
            return base
        r = rows[int(S.frames[k])]
        if r["has_cut"]:
            sc = r["score"]
            col = (0, 255, 0) if sc >= 70 else (0, 220, 255) if sc >= 40 else (0, 0, 255)
            out = [(f"SCORE {sc:.0f}/100", col, 1.1),
                   (f"geometry {r['geometric']:.0f}  (plane {r['s_plane']:.2f}, calipers {r['s_vis']:.2f})", (255, 255, 255), 0.55),
                   (f"image {r['image']:.0f}  (CNR {r['cnr']:.1f}, edges {r['s_edge']:.2f})", (255, 255, 255), 0.55)]
        else:
            out = [("SCORE -  (no measurable vessel cut)", (180, 180, 180), 0.7)]
        out += [("> " + m, (255, 255, 255), 0.5) for m in str(r["feedback"]).split(" | ")[:3]]
        return base + out

    def extra(im, k, cs):
        tline(im, k)
        calip(im, k)

    d = cfg.out(PHASE, session)
    frames = a.frames
    if not frames:
        cut = sorted((r for r in rows.values() if r["has_cut"]), key=lambda r: -r["score"])
        frames = [int(r["us_frame"]) for r in cut[:4]] + [int(r["us_frame"]) for r in cut[-2:]]
    render_replay(cfg, session, S, scr, C, d / "replay_final.mp4" if a.video else None, d / "render_score.png", lines,
                  point_colors_fn=lambda k, cs: visibility_colours(S, cs, vp), extra_fn=extra,
                  panels_fn=guidance_panels(cfg, session, S, compact=True), frames_montage=frames)


def build_parser():
    ap = argparse.ArgumentParser(prog="score", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
