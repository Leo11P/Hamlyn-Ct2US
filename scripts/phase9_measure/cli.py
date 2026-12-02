"""Phase 9 - Module 3: measurement check (sweep 2).

For every posed frame with a closed expected vessel cut fully inside the sector:
  CT, same plane   axial caliper (along the scan line through the centroid), minor / major axis, equivalent diameter
  true diameter    CT lumen cross-section orthogonal to the centreline at the nearest centreline point
  obliquity        alpha = angle between the image normal and the vessel axis; phi = angle between the caliper
                   (scan line) and the in-plane projection of the vessel axis; predicted chord factor
                   1 / sqrt(cos^2 a cos^2 phi + sin^2 phi)
  US               the matching US lumen component (phase 5 segmentation, centroid within 5 mm of the CT cut):
                   same measures, speed-of-sound corrected (1482/1540) and uncorrected (machine calipers, 1540)

  compute   measurements.csv + measure_summary.json
  plot      measure_obliquity.png (error vs obliquity, US vs CT, US vs true)
  render    montage (and --video) with US caliper (red), CT caliper (green) and the true diameter
  run       compute + plot + render
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from ..common.config import add_config_arg, load_config
from ..common.io import read_csv_columns, save_json, write_csv
from ..phase4_ct_calib import probe_geometry as PG
from ..phase4_ct_calib.ct_targets import cross_section
from ..phase6_overlay.scene import Scene, load_contours
from .measure import distance_to_polygon, edge_caliper, measures, obliquity_chord_factor, point_in_polygon

PHASE = "phase9_measure"


def params(cfg) -> dict:
    p = {"match_mm": 5.0, "min_true_diameter_mm": 8.0, "max_alpha_deg": 70.0, "max_axis_offset_frac": 0.3}
    p.update(cfg.section("measure"))
    return p


def _session(cfg, a):
    return a.session if getattr(a, "session", None) not in (None, "all") else cfg.session_names("all")[0]


def _us_components(cfg, session, S):
    from ..phase5_registration.cli import rparams
    from ..phase5_registration.us_segment import persistent_tracks

    rp = rparams(cfg)
    c = read_csv_columns(cfg.out("phase5_registration", session, "us_lumen_components.csv", mkdir=False))
    fr = np.asarray(c["us_frame"], float).astype(int)
    comp = np.asarray(c["component"], float).astype(int)
    _, keep = persistent_tracks(fr, *(np.asarray(c[k], float) for k in ("cx_mm", "cy_mm", "eq_diameter_mm")),
                                max_gap=int(rp["track_max_gap"]), min_len=int(rp["track_min_len"]), min_diam_mm=float(rp["track_min_diam_mm"]))
    pers = set(zip(fr[keep], comp[keep]))
    pts = np.load(cfg.out("phase5_registration", session, "us_lumen_points.npz", mkdir=False))
    by = {}
    for f, cc in set(zip(pts["us_frame"].astype(int), pts["component"].astype(int))):
        m = (pts["us_frame"] == f) & (pts["component"] == cc)
        xy = pts["image_mm"][m][:, :2]
        xy_unc = PG.pixels_to_image_mm(pts["px"][m], S.geo, sos_correct=False)[:, :2]
        by.setdefault(int(f), []).append({"component": int(cc), "xy": xy, "xy_uncorrected": xy_unc, "persistent": (f, cc) in pers})
    return by


def compute_rows(cfg, session, S=None):
    p = params(cfg)
    S = S or Scene(cfg, session)
    C = load_contours(cfg.out("phase6_overlay", session, "contours.npz", mkdir=False))
    US = _us_components(cfg, session, S)
    beam = lambda c: S.sector.beam_dir(np.array([c[0]]), np.array([c[1]]))[0]  # noqa: E731
    cache = {}
    rows = []
    for k, f in enumerate(S.frames):
        for ci, c in enumerate(C.get(int(f), [])):
            if c.kind != "lumen" or not c.closed or c.inside.mean() < 0.98 or len(c.xy) < 12:
                continue
            ct = measures(c.xy, beam)
            cen3 = S.to_ct(k, ct["centroid"][None])[0]
            clp, tan, rad, br = S.nearest_centerline(cen3)
            key = tuple(np.round(clp, 1))
            if key not in cache:
                cs = cross_section(S.lumen, S.A, clp, tan, half_mm=max(20.0, 3 * rad))
                cache[key] = (cs["equivalent_diameter_mm"], cs.get("minor_diameter_mm", np.nan), cs.get("major_diameter_mm", np.nan))
            D_eq, D_min, D_maj = cache[key]
            if D_eq < float(p["min_true_diameter_mm"]):
                continue
            # grazing cuts (plane only clips the vessel wall, does not cross its axis) are not measurable
            if np.linalg.norm(cen3 - clp) > float(p["max_axis_offset_frac"]) * D_eq:
                continue
            ti = S.T[k][:3, :3].T @ tan
            alpha = float(np.degrees(np.arccos(min(1.0, abs(ti[2])))))
            if alpha > float(p["max_alpha_deg"]):
                continue
            ax2 = ti[:2] / (np.linalg.norm(ti[:2]) + 1e-12)
            phi = float(np.degrees(np.arccos(min(1.0, abs(ax2 @ ct["beam"])))))
            fac = obliquity_chord_factor(np.radians(alpha), np.radians(phi))
            row = {"us_frame": int(f), "t_s": float(S.t[k] - S.t[0]), "contour": ci, "label": c.label, "branch": br,
                   "weight": float(S.weight[k]), "alpha_deg": alpha, "phi_deg": phi, "chord_factor_pred": fac,
                   "true_eq_mm": D_eq, "true_minor_mm": D_min, "true_major_mm": D_maj,
                   "ct_axial_mm": ct["axial_caliper_mm"], "ct_minor_mm": ct["minor_mm"], "ct_major_mm": ct["major_mm"], "ct_eq_mm": ct["eq_diameter_mm"],
                   "ct_axial_pred_mm": D_eq * fac, "ct_cx": ct["centroid"][0], "ct_cy": ct["centroid"][1],
                   "us_matched": False, "us_persistent": False, "us_component": -1, "us_axial_mm": np.nan, "us_axial_uncorrected_mm": np.nan,
                   "us_minor_mm": np.nan, "us_major_mm": np.nan, "us_eq_mm": np.nan, "us_cx": np.nan, "us_cy": np.nan}
            best = None
            for u in US.get(int(f), []):
                um = measures(u["xy"], beam)
                inside = point_in_polygon(um["centroid"], c.xy)
                dd = 0.0 if inside else distance_to_polygon(um["centroid"], c.xy)
                ratio = um["eq_diameter_mm"] / max(ct["eq_diameter_mm"], 1e-6)
                if dd <= float(p["match_mm"]) and 0.3 <= ratio <= 2.5:
                    score = dd + np.linalg.norm(um["centroid"] - ct["centroid"]) * 0.1
                    if best is None or score < best[0]:
                        best = (score, u, um)
            if best is not None:
                _, u, um = best
                uu = measures(u["xy_uncorrected"], beam)
                row.update({"us_matched": True, "us_persistent": bool(u["persistent"]), "us_component": u["component"],
                            "us_axial_mm": um["axial_caliper_mm"], "us_axial_uncorrected_mm": uu["axial_caliper_mm"],
                            "us_minor_mm": um["minor_mm"], "us_major_mm": um["major_mm"], "us_eq_mm": um["eq_diameter_mm"],
                            "us_cx": um["centroid"][0], "us_cy": um["centroid"][1]})
            row.update({"us_edge_axial_mm": np.nan, "us_edge_axial_uncorrected_mm": np.nan, "us_edge_lo_mm": np.nan, "us_edge_hi_mm": np.nan})
            rows.append(row)
    _edge_calipers(cfg, session, S, rows)
    return rows


def _edge_calipers(cfg, session, S, rows):
    """Second pass over the video: sonographer-style axial caliper on the matched US cuts."""
    from ..common.streams import session_streams
    from ..common.video import iter_frames

    need = {}
    for r in rows:
        if r["us_matched"]:
            need.setdefault(r["us_frame"], []).append(r)
    st = session_streams(cfg, session, ["us"])["us"]
    k_sos = S.sector.k
    for i, _, g in iter_frames(st.video, gray=True):
        for r in need.get(int(i), []):
            c = np.array([r["us_cx"], r["us_cy"]])
            b = S.sector.beam_dir(c[:1], c[1:])[0]
            L, ends = edge_caliper(g, S.geo, c, b, r["us_axial_mm"])
            r["us_edge_axial_mm"] = L
            r["us_edge_lo_mm"], r["us_edge_hi_mm"] = (float((ends[0] - c) @ b), float((ends[1] - c) @ b)) if np.isfinite(L) else (np.nan, np.nan)
            # uncorrected: radial distances scaled back to 1540 m/s (the caliper is along the scan line)
            r["us_edge_axial_uncorrected_mm"] = L / k_sos if np.isfinite(L) else np.nan


def cmd_compute(cfg, a):
    session = _session(cfg, a)
    rows = compute_rows(cfg, session)
    d = cfg.out(PHASE, session)
    keys = list(rows[0].keys())
    write_csv(d / "measurements.csv", keys, [[round(r[k], 3) if isinstance(r[k], float) else r[k] for k in keys] for r in rows])
    g = lambda k, m=None: np.array([r[k] for r in rows if (m is None or m(r))], float)  # noqa: E731
    pct = lambda a, b: 100 * (a / b - 1)  # noqa: E731
    # 1) obliquity model on the CT itself (no US, no registration error): measured in-plane chord vs predicted
    e_model = pct(g("ct_axial_mm"), g("ct_axial_pred_mm"))
    e_obl = pct(g("ct_axial_mm"), g("true_eq_mm"))
    al = g("alpha_deg")
    summ = {"cuts": len(rows), "frames": len({r["us_frame"] for r in rows}),
            "ct_same_plane_axial_vs_true_pct": {"alpha<15": float(np.median(e_obl[al < 15])) if (al < 15).any() else None,
                                                "15-30": float(np.median(e_obl[(al >= 15) & (al < 30)])) if ((al >= 15) & (al < 30)).any() else None,
                                                "30-45": float(np.median(e_obl[(al >= 30) & (al < 45)])) if ((al >= 30) & (al < 45)).any() else None,
                                                ">45": float(np.median(e_obl[al >= 45])) if (al >= 45).any() else None},
            "obliquity_model_abs_error_pct_median": float(np.median(np.abs(e_model)))}
    mu = lambda r: r["us_matched"]  # noqa: E731
    if any(mu(r) for r in rows):
        us_ax, us_unc, ct_ax, tr = g("us_axial_mm", mu), g("us_axial_uncorrected_mm", mu), g("ct_axial_mm", mu), g("true_eq_mm", mu)
        us_edge = g("us_edge_axial_mm", mu)
        alm = g("alpha_deg", mu)
        summ["us"] = {"matched_cuts": int(len(us_ax)), "matched_persistent": int(sum(r["us_persistent"] for r in rows if mu(r))),
                      "us_vs_ct_same_plane_pct_median": float(np.nanmedian(pct(us_ax, ct_ax))),
                      "us_vs_ct_same_plane_pct_iqr": [float(np.nanpercentile(pct(us_ax, ct_ax), 25)), float(np.nanpercentile(pct(us_ax, ct_ax), 75))],
                      "us_vs_true_pct_median": float(np.nanmedian(pct(us_ax, tr))),
                      "us_vs_true_pct_median_alpha_lt_20": float(np.nanmedian(pct(us_ax, tr)[alm < 20])) if (alm < 20).any() else None,
                      "us_vs_true_pct_median_alpha_ge_20": float(np.nanmedian(pct(us_ax, tr)[alm >= 20])) if (alm >= 20).any() else None,
                      "speed_of_sound_effect_pct": float(np.nanmedian(pct(us_unc, us_ax))),
                      "edge_caliper_vs_ct_same_plane_pct_median": float(np.nanmedian(pct(us_edge, ct_ax))),
                      "edge_caliper_vs_ct_same_plane_pct_iqr": [float(np.nanpercentile(pct(us_edge, ct_ax), 25)), float(np.nanpercentile(pct(us_edge, ct_ax), 75))],
                      "edge_caliper_vs_true_pct_median": float(np.nanmedian(pct(us_edge, tr)))}
    save_json(d / "measure_summary.json", summ)
    print(f"[measure] {summ['cuts']} vessel cuts in {summ['frames']} frames; CT same-plane axial caliper vs true diameter (median %) by obliquity: "
          f"{ {k: (round(v, 1) if v is not None else None) for k, v in summ['ct_same_plane_axial_vs_true_pct'].items()} }; "
          f"obliquity model error {summ['obliquity_model_abs_error_pct_median']:.1f}%")
    if "us" in summ:
        u = summ["us"]
        print(f"[measure] US matched in {u['matched_cuts']} cuts ({u['matched_persistent']} persistent): US vs CT same plane {u['us_vs_ct_same_plane_pct_median']:+.1f}% "
              f"(IQR {u['us_vs_ct_same_plane_pct_iqr'][0]:+.0f}..{u['us_vs_ct_same_plane_pct_iqr'][1]:+.0f}%); US vs true {u['us_vs_true_pct_median']:+.1f}% "
              f"(alpha<20: {u['us_vs_true_pct_median_alpha_lt_20']}, >=20: {u['us_vs_true_pct_median_alpha_ge_20']}); speed-of-sound correction changes "
              f"the axial caliper by {u['speed_of_sound_effect_pct']:+.1f}%")
        print(f"[measure] sonographer-style edge caliper: vs CT same plane {u['edge_caliper_vs_ct_same_plane_pct_median']:+.1f}% "
              f"(IQR {u['edge_caliper_vs_ct_same_plane_pct_iqr'][0]:+.0f}..{u['edge_caliper_vs_ct_same_plane_pct_iqr'][1]:+.0f}%), vs true "
              f"{u['edge_caliper_vs_true_pct_median']:+.1f}%")


def _load(cfg, session):
    import csv

    with open(cfg.out(PHASE, session, "measurements.csv", mkdir=False)) as f:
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


def cmd_plot(cfg, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    session = _session(cfg, a)
    rows = _load(cfg, session)
    g = lambda k, m=None: np.array([r[k] for r in rows if (m is None or m(r))], float)  # noqa: E731
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.5))
    al, phi = g("alpha_deg"), g("phi_deg")
    e = 100 * (g("ct_axial_mm") / g("true_eq_mm") - 1)
    sc = axs[0].scatter(al, e, c=phi, cmap="viridis", s=10, vmin=0, vmax=90, label="CT, same plane (axial caliper)")
    plt.colorbar(sc, ax=axs[0], label="phi: caliper vs vessel-axis projection [deg]")
    aa = np.linspace(0, 70, 100)
    axs[0].plot(aa, 100 * (1 / np.cos(np.radians(aa)) - 1), "k--", label="theory, caliper along the ellipse major axis (phi = 0)")
    axs[0].plot(aa, 0 * aa, "k:", label="theory, caliper along the minor axis (phi = 90)")
    mu = lambda r: r["us_matched"]  # noqa: E731
    if any(mu(r) for r in rows):
        axs[0].scatter(g("alpha_deg", mu), 100 * (g("us_edge_axial_mm", mu) / g("true_eq_mm", mu) - 1), marker="x", color="r", s=25, label="US edge caliper")
        axs[0].scatter(g("alpha_deg", mu), 100 * (g("us_axial_mm", mu) / g("true_eq_mm", mu) - 1), marker="+", color="orange", s=20, label="US segmented dark core")
    axs[0].set_xlabel("obliquity alpha [deg] (0 = cross-section)")
    axs[0].set_ylabel("diameter error vs true orthogonal [%]")
    axs[0].set_ylim(-60, 200)
    axs[0].legend(fontsize=8)
    axs[1].scatter(g("ct_axial_pred_mm"), g("ct_axial_mm"), s=8)
    lim = [0, max(80, np.nanmax(g("ct_axial_mm")))]
    axs[1].plot(lim, lim, "k--")
    axs[1].set_xlabel("predicted chord = D_true x factor(alpha, phi) [mm]")
    axs[1].set_ylabel("CT chord in the US plane [mm]")
    axs[1].set_title("obliquity model (CT only, no registration error)")
    if any(mu(r) for r in rows):
        per = np.array([r["us_persistent"] for r in rows if mu(r)])
        x, y, y2 = g("ct_axial_mm", mu), g("us_edge_axial_mm", mu), g("us_axial_mm", mu)
        axs[2].scatter(x, y2, s=10, color="tab:orange", marker="+", label="US segmented dark core")
        axs[2].scatter(x[~per], y[~per], s=14, color="tab:pink", label="US edge caliper (matched component)")
        axs[2].scatter(x[per], y[per], s=18, color="tab:red", label="US edge caliper (persistent track)")
        axs[2].plot(lim, lim, "k--")
        axs[2].set_xlabel("CT axial caliper, same plane [mm]")
        axs[2].set_ylabel("US axial caliper (speed-of-sound corrected) [mm]")
        axs[2].legend()
    fig.tight_layout()
    out = cfg.out(PHASE, session, "measure_obliquity.png")
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"[measure] plot -> {out}")


def caliper_drawer(S, scr, rows_by_frame):
    from ..phase6_overlay.display import put

    def draw(im, k):
        for r in rows_by_frame.get(int(S.frames[k]), []):
            for pre, col in (("ct", (0, 255, 0)), ("us", (0, 0, 255))):
                if pre == "us" and not (r["us_matched"] and np.isfinite(r.get("us_edge_axial_mm", np.nan))):
                    continue
                c = np.array([r[f"{pre}_cx"], r[f"{pre}_cy"]])
                b = S.sector.beam_dir(c[:1], c[1:])[0]
                if pre == "ct":
                    L = r["ct_axial_mm"]
                    if not np.isfinite(L):
                        continue
                    ends = np.array([c - b * L / 2, c + b * L / 2])
                else:
                    L = r["us_edge_axial_mm"]
                    ends = np.array([c + b * r["us_edge_lo_mm"], c + b * r["us_edge_hi_mm"]])
                pts = scr.mm_to_screen(ends).astype(int)
                cv2.line(im, tuple(pts[0]), tuple(pts[1]), col, 2, cv2.LINE_AA)
                for q in pts:
                    cv2.drawMarker(im, tuple(q), col, cv2.MARKER_TILTED_CROSS, 14, 2)
                put(im, f"{pre.upper()} {L:.1f}", tuple(pts[1] + [10, 0 if pre == 'ct' else 22]), 0.6, col, 2)
    return draw


def measure_lines(r):
    out = [("MEASUREMENT (axial caliper)", (255, 255, 255)),
           (f"true diameter (CT, orthogonal) {r['true_eq_mm']:.1f} mm", (255, 255, 255), 0.55),
           (f"CT same plane {r['ct_axial_mm']:.1f} mm ({100 * (r['ct_axial_mm'] / r['true_eq_mm'] - 1):+.0f}%)", (0, 255, 0), 0.55)]
    if r["us_matched"]:
        if np.isfinite(r.get("us_edge_axial_mm", np.nan)):
            out.append((f"US edge caliper {r['us_edge_axial_mm']:.1f} mm ({100 * (r['us_edge_axial_mm'] / r['true_eq_mm'] - 1):+.0f}%), "
                        f"uncorrected {r['us_edge_axial_uncorrected_mm']:.1f}", (0, 0, 255), 0.55))
    out.append((f"obliquity {r['alpha_deg']:.0f} deg -> expected {100 * (r['chord_factor_pred'] - 1):+.0f}%", (0, 200, 255), 0.55))
    return out


def cmd_render(cfg, a):
    from ..phase6_overlay.cli import render_replay, status_lines
    from ..phase6_overlay.display import Screen

    session = _session(cfg, a)
    S = Scene(cfg, session, need_cbct=True)
    C = load_contours(cfg.out("phase6_overlay", session, "contours.npz", mkdir=False))
    rows = _load(cfg, session)
    by = {}
    for r in rows:
        by.setdefault(int(r["us_frame"]), []).append(r)
    scr = Screen(S)
    draw = caliper_drawer(S, scr, by)
    frames = a.frames
    if not frames:
        m = [r for r in rows if r["us_matched"]]
        m.sort(key=lambda r: r["alpha_deg"])
        pick = (m[:3] + m[len(m) // 2:len(m) // 2 + 1] + m[-2:]) if len(m) >= 6 else m
        frames = sorted({int(r["us_frame"]) for r in pick})
    d = cfg.out(PHASE, session)

    def lines(k):
        base = status_lines(S, k)
        if k is None or int(S.frames[k]) not in by:
            return base
        r = max(by[int(S.frames[k])], key=lambda r: (r["us_matched"], r["true_eq_mm"]))
        return base + measure_lines(r)

    render_replay(cfg, session, S, scr, C, d / "replay_measure.mp4" if a.video else None, d / "render_measure.png", lines,
                  extra_fn=lambda im, k, cs: draw(im, k), frames_montage=frames)


def build_parser():
    ap = argparse.ArgumentParser(prog="measure", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
        for f in (cmd_compute, cmd_plot, cmd_render):
            f(cfg, a)
        return
    {"compute": cmd_compute, "plot": cmd_plot, "render": cmd_render}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
