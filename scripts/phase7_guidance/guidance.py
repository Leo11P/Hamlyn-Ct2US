"""Plane guidance: error between the current US plane and a target plane, split into the standard probe
manoeuvres and turned into instructions.

Probe manoeuvres (image frame: x lateral, y depth/beam, z elevation = plane normal):
  slide   translation along z                        -> moves the plane through the target point
  tilt    rotation about x  (beam swings towards +-z) -> aligns the plane normal (component along y)
  rotate  rotation about y  (probe axis)             -> aligns the plane normal (component along x)
  rock    rotation about z  (in-plane)               -> brings the target onto the central scan line
Directions are named after the probe markers (which face lies on +-x / +-z), read from the phase-3
marker map and the phase-4 calibration.
"""
from __future__ import annotations

import numpy as np

from ..common.io import load_json


def probe_directions(cfg, session) -> dict:
    """{'+x': 'marker 1', '-x': 'marker 4', '+z': 'marker 3', '-z': 'marker 2'} from the marker map."""
    names = {"+x": "+lateral", "-x": "-lateral", "+z": "+elevation", "-z": "-elevation"}
    try:
        cal = load_json(cfg.out("phase4_probe_calib", "probe_calibration.json", mkdir=False))
        mm = load_json(cfg.out("phase3_tracking", session, "fused", "marker_map_refined.json", mkdir=False))
    except FileNotFoundError:
        return names
    Tpi = np.array(cal["T_probe_image"])
    ax_p = np.array(cal["geometry"]["axis_point_mm"])
    ax_u = np.array(cal["geometry"]["axis_u"])
    best = {}
    for mid, v in mm["markers"].items():
        c = np.array(v["T_ref_marker"])[:3, 3]
        d = c - ax_p
        d -= (d @ ax_u) * ax_u                                   # radial direction from the probe axis
        di = Tpi[:3, :3].T @ d                                   # in the image frame
        for key, j, s in (("+x", 0, 1), ("-x", 0, -1), ("+z", 2, 1), ("-z", 2, -1)):
            score = s * di[j] / (np.linalg.norm(di) + 1e-9)
            if score > best.get(key, (0.5, None))[0]:
                best[key] = (score, f"marker {mid}")
    for k, (_, n) in best.items():
        names[k] = n
    return names


class Target:
    def __init__(self, point, normal, radius_mm, name="measurement plane"):
        self.p = np.asarray(point, float)
        self.n = np.asarray(normal, float) / np.linalg.norm(normal)
        self.r = float(radius_mm)
        self.name = name

    @classmethod
    def from_config(cls, scene, g: dict):
        kind = g.get("target", "measurement_plane")
        if kind == "custom":
            return cls(g["target_point_mm"], g["target_normal"], g.get("target_radius_mm", 15.0), "custom target")
        mp = scene.targets["measurement_plane"]
        return cls(mp["point_mm"], mp["normal"], mp["expected_diameter_mm"] / 2, "measurement plane")


def plane_error(scene, k: int, tgt: Target, contours=None) -> dict:
    T = scene.T[k]
    R, o = T[:3, :3], T[:3, 3]
    a = R.T @ tgt.n                                              # target normal in the image frame
    if a[2] < 0:
        a = -a
    q = R.T @ (tgt.p - o)                                        # target point in the image frame
    sec = scene.sector
    angle = float(np.degrees(np.arccos(np.clip(a[2], -1, 1))))
    tilt = float(np.degrees(np.arctan2(-a[1], a[2])))           # + = beam towards +z
    rotate = float(np.degrees(np.arctan2(a[0], a[2])))          # + = +z face towards +x
    rock = float(np.degrees(np.arctan2(q[0], q[1] + sec.R)))    # + = beam towards +x
    # centroid distance: target centre vs centroid of the nearest main-vessel cut in the current plane
    cdist = np.nan
    if contours:
        best = None
        for c in contours:
            if c.kind != "lumen" or not c.closed:
                continue
            cen = scene.to_ct(k, c.xy.mean(0)[None])[0]
            d = float(np.linalg.norm(cen - tgt.p))
            if best is None or d < best:
                best = d
        cdist = best if best is not None else np.nan
    in_fov = bool(sec.inside(q[0], q[1], margin_mm=tgt.r)) if abs(q[2]) < tgt.r else False
    centre_in = bool(sec.inside(q[0], q[1]))
    k_sos = sec.k
    return {"us_frame": int(scene.frames[k]), "t_s": float(scene.t[k] - scene.t[0]), "angle_deg": angle,
            "tilt_deg": tilt, "rotate_deg": rotate, "rock_deg": rock, "slide_mm": float(q[2]), "lateral_mm": float(q[0]),
            "target_depth_mm": float(q[1]), "target_depth_machine_mm": float(q[1] / k_sos),
            "plane_distance_mm": float(abs(q[2])), "centroid_distance_mm": float(cdist),
            "target_in_fov": in_fov, "target_centre_in_sector": centre_in, "tracking_weight": float(scene.weight[k])}


def instructions(e: dict, dirs: dict, geo: dict, tgt: Target, tol: dict) -> list[str]:
    """Ordered list of short instructions (most important first)."""
    out = []
    sl, tl, rt, rk = e["slide_mm"], e["tilt_deg"], e["rotate_deg"], e["rock_deg"]
    side = lambda v, ax: dirs[("+" if v > 0 else "-") + ax]  # noqa: E731
    if abs(sl) > tol["slide_mm"]:
        out.append(f"slide {abs(sl):.0f} mm towards the {side(sl, 'z')} face")
    if abs(tl) > tol["angle_deg"]:
        out.append(f"tilt {abs(tl):.0f} deg (beam towards the {side(tl, 'z')} side)")
    if abs(rt) > tol["angle_deg"]:
        out.append(f"rotate {abs(rt):.0f} deg ({dirs['+z']} face towards the {side(rt, 'x')} side)")
    if e["target_centre_in_sector"] and abs(rk) > tol["rock_deg"]:
        out.append(f"rock {abs(rk):.0f} deg (beam towards the {side(rk, 'x')} side) to centre the target")
    elif not e["target_centre_in_sector"] and abs(sl) <= 2 * tol["slide_mm"]:
        out.append(f"target outside the image: move {abs(e['lateral_mm']):.0f} mm towards the {side(e['lateral_mm'], 'x')} side")
    # depth check (machine units, as on the screen)
    bottom = e["target_depth_machine_mm"] + tgt.r / 1.0
    depth = float(geo["depth_mm"])
    if abs(sl) <= 2 * tol["slide_mm"] and e["target_centre_in_sector"]:
        if bottom > 0.9 * depth:
            out.append(f"increase depth to {int(np.ceil((bottom + 20) / 10))} cm")
        elif bottom < 0.55 * depth:
            out.append(f"reduce depth to {max(4, int(np.ceil((bottom + 20) / 10)))} cm (target at {e['target_depth_machine_mm'] / 10:.1f} cm)")
    if not out:
        out.append("on target: hold still and freeze")
    return out


def aligned(e: dict, tol: dict) -> bool:
    return e["angle_deg"] <= tol["angle_deg"] and e["plane_distance_mm"] <= tol["slide_mm"] and e["target_in_fov"]


# ----------------------------------------------------------------------------- target probe pose and moves
def up_vector(cfg, scene) -> np.ndarray:
    """Vertical 'up' in CT mm: the support-platform normal (towards the phantom); fallback: -mean beam direction."""
    try:
        n = np.array(load_json(cfg.out("phase5_registration", "ct_plate.json", mkdir=False))["normal_mm"], float)
    except FileNotFoundError:
        n = -scene.T[:, :3, 1].mean(0)
    return n / np.linalg.norm(n)


def target_pose(scene, k: int, tgt: Target, up: np.ndarray, min_clearance_mm: float = 10.0) -> np.ndarray:
    """Probe (image-frame) pose that shows the target plane with the target centre on the central scan line,
    beam as vertical as possible, transducer face on the current resting plane (same height as now) unless the
    target would then be shallower than its radius + min_clearance_mm: in that case the face is lifted."""
    T = scene.T[k]
    R, o = T[:3, :3], T[:3, 3]
    z = tgt.n if tgt.n @ R[:, 2] >= 0 else -tgt.n     # smallest rotation: keep the elevation side
    y = -up - (-up @ z) * z                          # beam: vertical, projected into the target plane
    if np.linalg.norm(y) < 1e-6:                     # target plane horizontal: keep the current beam projected
        y = R[:, 1] - (R[:, 1] @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)                               # right-handed image frame (x, y, z)
    h = up @ o                                       # height of the resting plane
    depth = (h - up @ tgt.p) / max(-up @ y, 1e-6)    # distance along the beam from the face to the target
    depth = max(depth, tgt.r + min_clearance_mm)
    Ts = np.eye(4)
    Ts[:3, 0], Ts[:3, 1], Ts[:3, 2], Ts[:3, 3] = x, y, z, tgt.p - depth * y
    return Ts


def probe_move(scene, k: int, Ts: np.ndarray, up: np.ndarray) -> dict:
    """Translation in the resting plane, as probe-relative arrows (lateral = right/left, elevation = up/down on the
    top view), and the rotation from the current to the target orientation (in the current probe frame)."""
    from scipy.spatial.transform import Rotation

    T = scene.T[k]
    R, o = T[:3, :3], T[:3, 3]
    e_lat = R[:, 0] - (R[:, 0] @ up) * up
    e_fwd = R[:, 2] - (R[:, 2] @ up) * up
    e_lat /= np.linalg.norm(e_lat)
    e_fwd /= np.linalg.norm(e_fwd)
    D = Ts[:3, 3] - o
    lift = float(D @ up)
    D -= lift * up
    lat, fwd = np.linalg.lstsq(np.c_[e_lat, e_fwd], D, rcond=None)[0]
    Rrel = R.T @ Ts[:3, :3]
    rot = Rotation.from_matrix(Rrel)
    ry, rx, rz = rot.as_euler("YXZ", degrees=True)   # rotate (probe axis y), then tilt (x), then rock (z)
    return {"move_lateral_mm": float(lat), "move_elevation_mm": float(fwd), "move_mm": float(np.linalg.norm(D)), "lift_mm": lift,
            "rot_total_deg": float(np.degrees(rot.magnitude())), "rot_rotate_deg": float(ry), "rot_tilt_deg": float(rx),
            "rot_rock_deg": float(rz)}
