"""Phase 4 (CT) CLI — `uv run ct <command>`.

Commands
  segment     lumen / wall / other material masks (NIfTI) + QC images
  centerline  skeleton graph of the lumen (branches, junctions, radii)
  targets     trifurcation + measurement plane with expected diameter
  mesh        STL surfaces of lumen, wall and other material (CT mm)
  run         everything above
  show        summary

All coordinates are CT millimetres given by the NIfTI affine (scanner frame).
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from ..common.config import Config, add_config_arg, load_config
from ..common.io import load_json, save_json, write_csv
from . import ct_io

PHASE = "phase4_ct"


def cparams(cfg: Config) -> dict:
    p = {"file": "CBCT_softmodel_on_support_platform.nii.gz", "factor": 1, "material_threshold": 0.0, "max_ray_mm": 30.0,
         "min_enclosure": 0.8, "wall_mm": 5.0, "smooth_vox": 1.0, "prune_mm": 8.0, "smooth_centerline_mm": 3.0,
         "window_mm": 30.0}
    p.update(cfg.section("ct"))
    return p


def _load_volume(cfg):
    p = cparams(cfg)
    return ct_io.load(cfg.data_path(p["file"]), int(p["factor"]))


def _masks(cfg):
    d = cfg.out(PHASE, mkdir=False)
    out = {}
    for k in ("lumen", "wall", "other"):
        f = d / f"{k}.nii.gz"
        if not f.exists():
            raise SystemExit("Run `uv run ct segment` first")
        out[k], A = ct_io.load_mask(f)
    return out, A


def _mip_overlay(v, masks, ax, pts=None, marks=(), A=None):
    base = np.clip(v.max(ax) / np.percentile(v, 99.9) * 255, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    for key, col in (("other", (255, 80, 0)), ("wall", (0, 200, 0)), ("lumen", (0, 0, 255))):
        if key in masks:
            m = masks[key].max(ax)
            img[m] = (0.45 * img[m] + 0.55 * np.array(col)).astype(np.uint8)
    keep = [k for k in range(3) if k != ax]
    if pts is not None and A is not None and len(pts):
        ijk = ct_io.mm2vox(A, pts)
        for q in ijk:
            cv2.circle(img, (int(q[keep[1]]), int(q[keep[0]])), 1, (0, 255, 255), -1)
    for p, col in marks:
        q = ct_io.mm2vox(A, np.asarray(p))[0]
        cv2.drawMarker(img, (int(q[keep[1]]), int(q[keep[0]])), col, cv2.MARKER_CROSS, 18, 2)
    return img


def cmd_segment(cfg, a):
    from . import ct_segment as S

    p = cparams(cfg)
    v, A = _load_volume(cfg)
    vox = float(ct_io.spacing(A).mean())
    r = S.segment(v, vox, threshold=p["material_threshold"] or None, max_ray_mm=float(p["max_ray_mm"]),
                  min_enclosure=float(p["min_enclosure"]), wall_mm=float(p["wall_mm"]), smooth_vox=float(p["smooth_vox"]))
    d = cfg.out(PHASE)
    for k in ("lumen", "wall", "other"):
        ct_io.save_mask(d / f"{k}.nii.gz", r[k], A)
    save_json(d / "segmentation.json", {**r["stats"], "affine": A.tolist(), "shape": list(v.shape), "params": p})
    for ax in range(3):
        cv2.imwrite(str(d / f"qc_segmentation_mip{ax}.png"), _mip_overlay(v, r, ax))
    print(f"[ct] segmentation: {json.dumps(r['stats'])}")


def cmd_centerline(cfg, a):
    from . import ct_centerline as C

    p = cparams(cfg)
    masks, A = _masks(cfg)
    cl = C.centerline(masks["lumen"], A, prune_mm=float(p["prune_mm"]), smooth_mm=float(p["smooth_centerline_mm"]))
    d = cfg.out(PHASE)
    save_json(d / "centerline.json", {"voxel_mm": cl["voxel_mm"],
                                      "nodes": {k: {"position_mm": v["position_mm"].tolist(), "degree": v["degree"]} for k, v in cl["nodes"].items()},
                                      "branches": [{**{k: v for k, v in b.items() if k not in ("points_mm", "radius_mm")},
                                                    "points_mm": b["points_mm"].tolist(), "radius_mm": b["radius_mm"].tolist()} for b in cl["branches"]]})
    rows = [[b["id"], k, *[f"{x:.2f}" for x in pt], f"{r:.2f}"] for b in cl["branches"] for k, (pt, r) in enumerate(zip(b["points_mm"], b["radius_mm"]))]
    write_csv(d / "centerline.csv", ["branch", "k", "x_mm", "y_mm", "z_mm", "radius_mm"], rows)
    degs = [v["degree"] for v in cl["nodes"].values()]
    print(f"[ct] centerline: {len(cl['branches'])} branches, total {sum(b['length_mm'] for b in cl['branches']):.0f} mm, "
          f"endpoints {degs.count(1)}, junctions {sum(1 for x in degs if x >= 3)}")


def _load_cl(cfg):
    j = load_json(cfg.out(PHASE, "centerline.json", mkdir=False))
    return {"voxel_mm": j["voxel_mm"],
            "nodes": {int(k): {"position_mm": np.array(v["position_mm"]), "degree": v["degree"]} for k, v in j["nodes"].items()},
            "branches": [{**b, "points_mm": np.array(b["points_mm"]), "radius_mm": np.array(b["radius_mm"])} for b in j["branches"]]}


def cmd_targets(cfg, a):
    from . import ct_targets as T

    p = cparams(cfg)
    masks, A = _masks(cfg)
    cl = _load_cl(cfg)
    tri = T.trifurcation(cl)
    mp = T.measurement_plane(cl, masks["lumen"], A, window_mm=float(p["window_mm"]))
    img, (P, R, s) = mp.pop("_image"), mp.pop("_path")
    d = cfg.out(PHASE)
    save_json(d / "targets.json", {"trifurcation": tri, "measurement_plane": mp,
                                   "note": "CT millimetres (NIfTI affine). Measurement plane = orthogonal to the main-vessel "
                                           "centerline in its straightest stretch; expected_diameter = equivalent diameter of the lumen cut."})
    write_csv(d / "main_vessel.csv", ["s_mm", "x_mm", "y_mm", "z_mm", "radius_mm"],
              [[f"{si:.2f}", *[f"{x:.2f}" for x in pt], f"{r:.2f}"] for si, pt, r in zip(s, P, R)])
    cs = (img * 255).astype(np.uint8)
    cs = cv2.resize(cs, (480, 480), interpolation=cv2.INTER_NEAREST)
    cs = cv2.cvtColor(cs, cv2.COLOR_GRAY2BGR)
    cv2.putText(cs, f"eq. diameter {mp['expected_diameter_mm']:.1f} mm", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.imwrite(str(d / "qc_measurement_plane.png"), cs)
    v, A2 = _load_volume(cfg)
    marks = [(mp["point_mm"], (255, 0, 255))] + ([(tri["centre_mm"], (0, 255, 255))] if tri else [])
    allpts = np.concatenate([b["points_mm"] for b in cl["branches"]]) if cl["branches"] else None
    for ax in range(3):
        cv2.imwrite(str(d / f"qc_targets_mip{ax}.png"), _mip_overlay(v, masks, ax, allpts, marks, A))
    if tri:
        print(f"[ct] trifurcation: centre {np.round(tri['centre_mm'], 1).tolist()} mm, {tri['n_branches']} branches "
              f"(radii {[round(b['radius_mm_median'], 1) for b in tri['branches']]} mm)")
    print(f"[ct] main vessel {mp['main_path_length_mm']:.0f} mm; measurement plane at s={mp['arc_position_mm']:.0f} mm, "
          f"point {np.round(mp['point_mm'], 1).tolist()}, normal {np.round(mp['normal'], 3).tolist()}, "
          f"expected diameter {mp['expected_diameter_mm']:.1f} mm "
          f"(major {mp['cross_section'].get('major_diameter_mm', float('nan')):.1f} / minor {mp['cross_section'].get('minor_diameter_mm', float('nan')):.1f})")


def cmd_mesh(cfg, a):
    from . import mesh as M

    masks, A = _masks(cfg)
    d = cfg.out(PHASE, "meshes")
    for k, m in masks.items():
        if m.any():
            v, f = M.mask_to_mesh(m, A)
            p = M.write_stl(d / f"{k}.stl", v, f, name=f"ct2us {k}")
            print(f"[ct] mesh {k}: {len(f)} triangles -> {p}")


def cmd_show(cfg, a):
    d = cfg.out(PHASE, mkdir=False)
    for fn in ("segmentation.json", "targets.json"):
        if (d / fn).exists():
            j = load_json(d / fn)
            j.pop("affine", None)
            print(f"{fn}: {json.dumps(j)[:1500]}")


def build_parser():
    ap = argparse.ArgumentParser(prog="ct", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("segment", "centerline", "targets", "mesh", "run", "show"):
        sub.add_parser(c)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "run":
        for f in (cmd_segment, cmd_centerline, cmd_targets, cmd_mesh):
            f(cfg, a)
        return
    {"segment": cmd_segment, "centerline": cmd_centerline, "targets": cmd_targets, "mesh": cmd_mesh, "show": cmd_show}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
