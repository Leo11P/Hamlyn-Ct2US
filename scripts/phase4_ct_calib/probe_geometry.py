"""Probe geometry in the probe frame (= frame of the reference marker 3) and the initial
US image-plane calibration T_probe<-image.

From the marker map (phase 3, four markers on the four faces of the handle):
  * probe long axis u   : direction orthogonal to all four face normals (smallest
                          singular vector of the stacked normals);
  * axis point x0       : mean of the four marker centres projected on the plane ⟂ u
                          (markers roughly centred on their faces);
  * thickness / width   : separations of the two pairs of opposite faces; the convex
                          array runs along the WIDE dimension, so the image lateral axis
                          is the normal of the narrow side faces, the elevation axis is
                          the normal of the wide faces.
Not observable from the markers, set in config.toml [probe_geometry] after the preview:
  * tip_sign (+1/-1)    : which way along u the transducer face is;
  * tip_distance_mm     : distance from x0 to the centre of the transducer face;
  * lateral_flip        : image left/right w.r.t. the probe (orientation notch).
Image frame (mm): origin = centre of the transducer face (top of the sector arc),
x = lateral, y = depth (into the medium), z = x × y (elevation).
"""
from __future__ import annotations

import numpy as np


def axis_from_map(mmap: dict[int, np.ndarray], ref: int) -> dict:
    ids = sorted(mmap)
    N = np.array([mmap[k][:3, 2] for k in ids])            # face normals in the probe frame
    C = np.array([mmap[k][:3, 3] for k in ids])            # marker centres
    _, sv, Vt = np.linalg.svd(N)
    u = Vt[-1] / np.linalg.norm(Vt[-1])
    Cp = C - np.outer(C @ u, u)
    x0 = Cp.mean(0)
    # opposite pairs: most anti-parallel normals
    pairs = []
    used = set()
    for i in range(len(ids)):
        if i in used:
            continue
        j = min((j for j in range(len(ids)) if j != i and j not in used), key=lambda j: N[i] @ N[j], default=None)
        if j is None:
            continue
        used |= {i, j}
        sep = abs((C[i] - C[j]) @ ((N[i] - N[j]) / np.linalg.norm(N[i] - N[j])))
        pairs.append({"markers": (ids[i], ids[j]), "separation_mm": float(sep), "normal": ((N[i] - N[j]) / np.linalg.norm(N[i] - N[j])).tolist(),
                      "normal_dot": float(N[i] @ N[j])})
    pairs.sort(key=lambda p: p["separation_mm"])
    out = {"axis_u": u.tolist(), "axis_point_mm": x0.tolist(), "normals_singular_values": sv.tolist(), "opposite_pairs": pairs}
    if len(pairs) == 2:
        thick, wide = pairs                                # thickness pair (wide faces) / width pair (narrow faces)
        e_elev = np.array(thick["normal"])
        e_lat = np.array(wide["normal"])
        e_elev -= (e_elev @ u) * u
        e_lat -= (e_lat @ u) * u
        out.update(thickness_mm=thick["separation_mm"], width_mm=wide["separation_mm"],
                   elevation_dir=(e_elev / np.linalg.norm(e_elev)).tolist(), lateral_dir=(e_lat / np.linalg.norm(e_lat)).tolist(),
                   wide_faces=list(thick["markers"]), narrow_faces=list(wide["markers"]))
    return out


def image_to_probe(geo: dict, tip_sign: int, tip_distance_mm: float, lateral_flip: bool = False) -> np.ndarray:
    """T_probe<-image (4x4)."""
    u = np.array(geo["axis_u"])
    y = tip_sign * u                                        # depth: out of the transducer face
    x = np.array(geo["lateral_dir"]) * (-1 if lateral_flip else 1)
    x -= (x @ y) * y
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    O = np.array(geo["axis_point_mm"]) + tip_sign * tip_distance_mm * u
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, O
    return T


# ------------------------------------------------------------------ US pixels <-> image mm
def pixels_to_image_mm(px: np.ndarray, us_geo: dict, sos_correct: bool = True) -> np.ndarray:
    """US screen pixels (N,2) -> image-frame mm (N,3), z = 0. Convex geometry from phase 0:
    apex (virtual centre of the array), face radius r_top, px/mm; radial distances below
    the face are scaled by c_medium/c_scanner."""
    px = np.atleast_2d(px).astype(float)
    a = np.array(us_geo["apex_px"])
    d = px - a
    r = np.linalg.norm(d, axis=1) / us_geo["px_per_mm"]
    th = np.arctan2(d[:, 0], d[:, 1])
    R = us_geo["r_top_px"] / us_geo["px_per_mm"]
    k = us_geo.get("speed_of_sound_scale", 1.0) if sos_correct else 1.0
    rr = R + (r - R) * k
    return np.stack([rr * np.sin(th), rr * np.cos(th) - R, np.zeros(len(r))], 1)


def image_mm_to_pixels(P: np.ndarray, us_geo: dict, sos_correct: bool = True) -> np.ndarray:
    P = np.atleast_2d(P).astype(float)
    R = us_geo["r_top_px"] / us_geo["px_per_mm"]
    k = us_geo.get("speed_of_sound_scale", 1.0) if sos_correct else 1.0
    x, y = P[:, 0], P[:, 1] + R
    rr = np.hypot(x, y)
    th = np.arctan2(x, y)
    r = R + (rr - R) / k
    a = np.array(us_geo["apex_px"])
    return np.stack([a[0] + r * us_geo["px_per_mm"] * np.sin(th), a[1] + r * us_geo["px_per_mm"] * np.cos(th)], 1)


def sector_outline_mm(us_geo: dict, n: int = 40, sos_correct: bool = True) -> np.ndarray:
    """Closed outline of the imaged sector in image-frame mm (z = 0)."""
    R = us_geo["r_top_px"] / us_geo["px_per_mm"]
    k = us_geo.get("speed_of_sound_scale", 1.0) if sos_correct else 1.0
    Rb = R + us_geo["depth_mm"] * k
    th = np.linspace(us_geo["theta_left_rad"], us_geo["theta_right_rad"], n)
    top = np.stack([R * np.sin(th), R * np.cos(th) - R], 1)
    bot = np.stack([Rb * np.sin(th[::-1]), Rb * np.cos(th[::-1]) - R], 1)
    P = np.concatenate([top, bot, top[:1]])
    return np.concatenate([P, np.zeros((len(P), 1))], 1)
