"""Phase 8 - Module 2: edge visibility (sweep 2).

  compute   for every point of the expected lumen contours (phase 6): incidence angle, out-of-plane
            component, predicted visibility V; measured edge strength on the US frame at the same points
            (and, as a control, at the same points shifted laterally by 15 mm) -> visibility_points.npz
  validate  rank correlation prediction vs measurement (overall, within depth bands, well-tracked frames,
            control), binned plot -> visibility_validation.json/png
  render    contours coloured by predicted visibility (red = invisible, green = visible), montage + video
  run       compute + validate + render --video
"""
from __future__ import annotations

import argparse

import numpy as np

from ..common.config import add_config_arg, load_config
from ..common.io import save_json
from ..common.streams import session_streams
from ..common.video import iter_frames
from ..phase6_overlay.scene import Scene, load_contours
from .visibility import EdgeMeter, colour, predict, spearman

PHASE = "phase8_visibility"


def params(cfg) -> dict:
    p = {"p_spec": 2.0, "p_oop": 1.0, "search_mm": 4.0, "edge_margin_mm": 6.0, "point_step": 2, "control_shift_mm": 15.0,
         "visible_threshold": 3.0}
    p.update(cfg.section("visibility"))
    return p


def _session(cfg, a):
    return a.session if getattr(a, "session", None) not in (None, "all") else cfg.session_names("all")[0]


def cmd_compute(cfg, a):
    session = _session(cfg, a)
    p = params(cfg)
    S = Scene(cfg, session)
    C = load_contours(cfg.out("phase6_overlay", session, "contours.npz", mkdir=False))
    em = EdgeMeter(S.geo, S.sector, search_mm=float(p["search_mm"]))
    st = session_streams(cfg, session, ["us"])["us"]
    cols = {k: [] for k in ("us_frame", "contour", "label", "x", "y", "depth", "theta_deg", "nz", "V", "edge_beam", "edge_normal",
                            "edge_beam_offset_mm", "edge_normal_offset_mm", "control_edge_beam", "weight")}
    sh = np.array([float(p["control_shift_mm"]), 0.0])
    for i, _, g in iter_frames(st.video, gray=True):
        k = S.pos.get(int(i))
        if k is None or int(i) not in C:
            continue
        for ci, c in enumerate(C[int(i)]):
            if c.kind != "lumen":
                continue
            m = S.sector.inside(c.xy[:, 0], c.xy[:, 1], margin_mm=float(p["edge_margin_mm"]))
            idx = np.flatnonzero(m)[:: int(p["point_step"])]
            if len(idx) < 3:
                continue
            xy, nrm = c.xy[idx], c.normal[idx]
            pr = predict(S.sector, xy, nrm, float(p["p_spec"]), float(p["p_oop"]))
            ms = em.measure(g, S.mask, xy, pr["beam"], pr["n2"])
            # control: same geometry, image sampled 15 mm to the side (towards the centre of the sector)
            xs = xy + np.where(xy[:, :1] > 0, -sh, sh)
            okc = S.sector.inside(xs[:, 0], xs[:, 1], margin_mm=float(p["edge_margin_mm"]))
            ctl = np.full(len(xy), np.nan)
            if okc.any():
                mc = em.measure(g, S.mask, xs[okc], S.sector.beam_dir(xs[okc, 0], xs[okc, 1]), pr["n2"][okc])
                ctl[okc] = mc["edge_beam"]
            r, _ = S.sector.polar(xy[:, 0], xy[:, 1])
            n = len(xy)
            for key, val in (("us_frame", np.full(n, int(i))), ("contour", np.full(n, ci)), ("label", np.full(n, c.label)),
                             ("x", xy[:, 0]), ("y", xy[:, 1]), ("depth", r - S.sector.R), ("theta_deg", pr["theta_deg"]),
                             ("nz", pr["nz"]), ("V", pr["V"]), ("edge_beam", ms["edge_beam"]), ("edge_normal", ms["edge_normal"]),
                             ("edge_beam_offset_mm", ms["edge_beam_offset_mm"]), ("edge_normal_offset_mm", ms["edge_normal_offset_mm"]),
                             ("control_edge_beam", ctl), ("weight", np.full(n, float(S.weight[k])))):
                cols[key].append(val)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    d = cfg.out(PHASE, session)
    np.savez_compressed(d / "visibility_points.npz", **out)
    us = _us_contour_edges(cfg, session, S, em, st)
    np.savez_compressed(d / "visibility_points_us_segmentation.npz", **us)
    print(f"[visibility] {len(out['V'])} contour points in {len(np.unique(out['us_frame']))} frames; predicted V median "
          f"{np.median(out['V']):.2f}, incidence median {np.median(out['theta_deg']):.0f} deg -> {d / 'visibility_points.npz'}")


def _us_contour_edges(cfg, session, S, em, st) -> dict:
    """Registration-free check of the incidence model: wall normals from the US lumen segmentation itself
    (phase-5 persistent tracks), edge strength measured at the same points."""
    from ..common.io import read_csv_columns
    from ..phase5_registration.cli import rparams
    from ..phase5_registration.us_segment import persistent_tracks

    rp = rparams(cfg)
    c = read_csv_columns(cfg.out("phase5_registration", session, "us_lumen_components.csv", mkdir=False))
    fr = np.asarray(c["us_frame"], float).astype(int)
    comp = np.asarray(c["component"], float).astype(int)
    _, keep = persistent_tracks(fr, *(np.asarray(c[k], float) for k in ("cx_mm", "cy_mm", "eq_diameter_mm")),
                                max_gap=int(rp["track_max_gap"]), min_len=int(rp["track_min_len"]), min_diam_mm=float(rp["track_min_diam_mm"]))
    good = set(zip(fr[keep], comp[keep]))
    pts = np.load(cfg.out("phase5_registration", session, "us_lumen_points.npz", mkdir=False))
    em_local = EdgeMeter(S.geo, S.sector, search_mm=1.5)
    cols = {k: [] for k in ("us_frame", "theta_deg", "V_incidence", "edge_beam", "depth")}
    frames = {f for f, _ in good}
    for i, _, g in iter_frames(st.video, gray=True):
        if int(i) not in frames:
            continue
        for cc in {b for f, b in good if f == int(i)}:
            m = (pts["us_frame"] == i) & (pts["component"] == cc)
            xy = pts["image_mm"][m][:, :2]
            if len(xy) < 12:
                continue
            tng = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
            n2 = np.c_[tng[:, 1], -tng[:, 0]]
            n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-12
            n2 *= np.sign(((xy - xy.mean(0)) * n2).sum(1))[:, None]          # outward
            beam = S.sector.beam_dir(xy[:, 0], xy[:, 1])
            cos_t = np.abs((beam * n2).sum(1))
            ms = em_local.measure(g, S.mask, xy, beam, n2)
            r, _ = S.sector.polar(xy[:, 0], xy[:, 1])
            for key, val in (("us_frame", np.full(len(xy), int(i))), ("theta_deg", np.degrees(np.arccos(np.clip(cos_t, 0, 1)))),
                             ("V_incidence", cos_t ** 2), ("edge_beam", ms["edge_beam"]), ("depth", r - S.sector.R)):
                cols[key].append(val)
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}


def _circular_null(z, V, E, good, n=100, seed=0):
    """Null distribution: the predicted pattern is rotated around each contour (keeps everything but the
    alignment between the pattern and the contour position)."""
    rng = np.random.default_rng(seed)
    groups = {}
    for j, key in enumerate(zip(z["us_frame"], z["contour"])):
        groups.setdefault(key, []).append(j)
    groups = [np.array(v) for v in groups.values() if len(v) >= 8]
    out = []
    for _ in range(n):
        Vp = V.copy()
        for s in groups:
            Vp[s] = np.roll(V[s], rng.integers(len(s) // 4, 3 * len(s) // 4 + 1))
        out.append(spearman(Vp[good], E[good])[0])
    return float(np.mean(out)), float(np.std(out))


def cmd_validate(cfg, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    session = _session(cfg, a)
    p = params(cfg)
    d = cfg.out(PHASE, session)
    z = dict(np.load(d / "visibility_points.npz"))
    V, eb, en, ctl = z["V"], z["edge_beam"], z["edge_normal"], z["control_edge_beam"]
    good = z["weight"] >= 0.5
    res = {}
    for name, x in (("V", V), ("cos_incidence", np.cos(np.radians(z["theta_deg"]))), ("in_plane_fraction", 1 - z["nz"]), ("depth_mm", -z["depth"])):
        res[name] = {"vs_edge_along_beam": spearman(x[good], eb[good])[0], "vs_edge_along_normal": spearman(x[good], en[good])[0]}
    # within depth terciles (removes attenuation / TGC effects)
    q = np.quantile(z["depth"][good], [0, 1 / 3, 2 / 3, 1])
    within = []
    for lo, hi in zip(q[:-1], q[1:]):
        m = good & (z["depth"] >= lo) & (z["depth"] <= hi)
        within.append(spearman(V[m], eb[m])[0])
    res["V_vs_edge_along_beam_within_depth_terciles"] = within
    res["control_V_vs_edge_15mm_aside"] = spearman(V[good], ctl[good])[0]
    m0, s0 = _circular_null(z, V, eb, good)
    res["null_pattern_rotated_around_contour"] = {"mean": m0, "sd": s0,
                                                  "z": (res["V"]["vs_edge_along_beam"] - m0) / max(s0, 1e-9)}
    fu = d / "visibility_points_us_segmentation.npz"
    if fu.exists():
        u = dict(np.load(fu))
        res["registration_free_us_contours"] = {"n_points": int(len(u["V_incidence"])),
                                                "rho_V_incidence_vs_edge_along_beam": spearman(u["V_incidence"], u["edge_beam"])[0],
                                                "median_edge_theta_lt_30": float(np.median(u["edge_beam"][u["theta_deg"] < 30])),
                                                "median_edge_theta_gt_60": float(np.median(u["edge_beam"][u["theta_deg"] > 60]))}
    vis = eb > float(p["visible_threshold"])
    from scipy.stats import mannwhitneyu

    a1, a0 = V[good & vis], V[good & ~vis]
    auc = float(mannwhitneyu(a1, a0).statistic / (len(a1) * len(a0))) if len(a1) and len(a0) else float("nan")
    res["auc_V_predicts_visible_edge"] = auc
    res["visible_definition"] = f"max |dI/ds| along the beam within +-{p['search_mm']} mm > {p['visible_threshold']} x frame median gradient"
    res["n_points"] = int(good.sum())
    res["n_frames"] = int(len(np.unique(z["us_frame"][good])))
    # per-frame rank correlation (shape of the visibility pattern around each contour)
    pf = []
    for f in np.unique(z["us_frame"][good]):
        m = good & (z["us_frame"] == f)
        if m.sum() >= 20:
            pf.append(spearman(V[m], eb[m])[0])
    res["per_frame_rho_median"] = float(np.nanmedian(pf)) if pf else float("nan")
    res["per_frame_rho_positive_fraction"] = float(np.mean(np.array(pf) > 0)) if pf else float("nan")
    save_json(d / "visibility_validation.json", res)
    # plot
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    bins = np.linspace(0, 1, 11)
    cen = 0.5 * (bins[1:] + bins[:-1])
    for arr, lab, colr in ((eb, "measured edge along beam", "tab:blue"), (en, "along wall normal", "tab:green")):
        med = [np.nanmedian(arr[good & (V >= lo) & (V < hi)]) if (good & (V >= lo) & (V < hi)).sum() > 20 else np.nan for lo, hi in zip(bins[:-1], bins[1:])]
        q1 = [np.nanpercentile(arr[good & (V >= lo) & (V < hi)], 25) if (good & (V >= lo) & (V < hi)).sum() > 20 else np.nan for lo, hi in zip(bins[:-1], bins[1:])]
        q3 = [np.nanpercentile(arr[good & (V >= lo) & (V < hi)], 75) if (good & (V >= lo) & (V < hi)).sum() > 20 else np.nan for lo, hi in zip(bins[:-1], bins[1:])]
        axs[0].plot(cen, med, "o-", color=colr, label=lab)
        axs[0].fill_between(cen, q1, q3, color=colr, alpha=0.15)
    axs[0].set_xlabel("predicted visibility V")
    axs[0].set_ylabel("edge strength [x frame median gradient]")
    axs[0].legend()
    axs[0].set_title(f"rho = {res['V']['vs_edge_along_beam']:.2f} (null {m0:.2f} +- {s0:.2f}), AUC {auc:.2f}")
    tb = np.arange(0, 91, 10)
    med = [np.nanmedian(eb[good & (z["theta_deg"] >= lo) & (z["theta_deg"] < hi)]) for lo, hi in zip(tb[:-1], tb[1:])]
    axs[1].plot(0.5 * (tb[1:] + tb[:-1]), med, "o-", label="expected (CT) contour")
    if fu.exists():
        medu = [np.nanmedian(u["edge_beam"][(u["theta_deg"] >= lo) & (u["theta_deg"] < hi)]) for lo, hi in zip(tb[:-1], tb[1:])]
        axs[1].plot(0.5 * (tb[1:] + tb[:-1]), medu, "s-", label="US-segmented contour (no registration)")
    axs[1].legend()
    axs[1].set_xlabel("incidence angle [deg] (0 = beam perpendicular to the wall)")
    axs[1].set_ylabel("median edge strength along beam")
    nb = np.linspace(0, 1, 11)
    med = [np.nanmedian(eb[good & (z["nz"] >= lo) & (z["nz"] < hi)]) if (good & (z["nz"] >= lo) & (z["nz"] < hi)).sum() > 20 else np.nan for lo, hi in zip(nb[:-1], nb[1:])]
    axs[2].plot(0.5 * (nb[1:] + nb[:-1]), med, "o-")
    axs[2].set_xlabel("out-of-plane component |n_z| of the wall normal")
    axs[2].set_ylabel("median edge strength along beam")
    fig.tight_layout()
    fig.savefig(d / "visibility_validation.png", dpi=100)
    plt.close(fig)
    print(f"[visibility] {res['n_points']} points / {res['n_frames']} frames (well-tracked): Spearman(V, edge along beam) = "
          f"{res['V']['vs_edge_along_beam']:.2f} (incidence alone {res['cos_incidence']['vs_edge_along_beam']:.2f}, out-of-plane alone "
          f"{res['in_plane_fraction']['vs_edge_along_beam']:.2f}, depth {res['depth_mm']['vs_edge_along_beam']:.2f}); within depth terciles "
          f"{np.round(within, 2).tolist()}; null (pattern rotated) {m0:.3f} +- {s0:.3f}; AUC {auc:.2f}; per-frame rho median "
          f"{res['per_frame_rho_median']:.2f} ({res['per_frame_rho_positive_fraction']:.0%} positive)")
    if "registration_free_us_contours" in res:
        r = res["registration_free_us_contours"]
        print(f"[visibility] registration-free (US-segmented contours, {r['n_points']} points): rho(cos^2 incidence, edge) = "
              f"{r['rho_V_incidence_vs_edge_along_beam']:.2f}; median edge {r['median_edge_theta_lt_30']:.1f} (incidence < 30 deg) vs "
              f"{r['median_edge_theta_gt_60']:.1f} (> 60 deg)")


def visibility_colours(S, cs, p):
    """{contour index: per-vertex BGR colour} from the predicted visibility."""
    out = {}
    for ci, c in enumerate(cs):
        if c.kind != "lumen":
            continue
        pr = predict(S.sector, c.xy, c.normal, float(p["p_spec"]), float(p["p_oop"]))
        out[ci] = colour(pr["V"])
    return out


def cmd_render(cfg, a):
    from ..phase6_overlay.cli import render_replay, status_lines
    from ..phase6_overlay.display import Screen

    session = _session(cfg, a)
    p = params(cfg)
    S = Scene(cfg, session, need_cbct=True)
    C = load_contours(cfg.out("phase6_overlay", session, "contours.npz", mkdir=False))
    scr = Screen(S)
    d = cfg.out(PHASE, session)

    def lines(k):
        base = status_lines(S, k)
        if k is None:
            return base
        cs = [c for c in C.get(int(S.frames[k]), []) if c.kind == "lumen"]
        if not cs:
            return base + [("no expected vessel in this plane", (180, 180, 180))]
        V = np.concatenate([predict(S.sector, c.xy[c.inside], c.normal[c.inside])["V"] for c in cs if c.inside.any()] or [np.zeros(0)])
        return base + [("EDGE VISIBILITY (predicted)", (255, 255, 255)),
                       (f"visible (V > 0.5): {np.mean(V > 0.5):.0%} of the contour", (0, 255, 0)),
                       ("red = beam tangent / wall oblique", (0, 0, 255), 0.55), ("green = beam perpendicular to wall", (0, 255, 0), 0.55)]

    render_replay(cfg, session, S, scr, C, d / "replay_visibility.mp4" if a.video else None, d / "render_visibility.png", lines,
                  point_colors_fn=lambda k, cs: visibility_colours(S, cs, p), frames_montage=a.frames)


def build_parser():
    ap = argparse.ArgumentParser(prog="visibility", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("compute", "validate", "render", "run"):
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
        for f in (cmd_compute, cmd_validate, cmd_render):
            f(cfg, a)
        return
    {"compute": cmd_compute, "validate": cmd_validate, "render": cmd_render}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
