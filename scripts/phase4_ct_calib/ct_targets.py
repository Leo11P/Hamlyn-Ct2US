"""Clinical targets on the CT: trifurcation and measurement plane of the main vessel."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .ct_centerline import main_path, path_points
from .ct_io import mm2vox


def trifurcation(cl: dict, cluster_mm: float = 15.0) -> dict | None:
    """Cluster junction nodes closer than `cluster_mm`; the cluster with the most outgoing
    branches (>= 4 = 1 inflow + 3 outflows) is the trifurcation."""
    junc = [(n, v) for n, v in cl["nodes"].items() if v["degree"] >= 3]
    if not junc:
        return None
    clusters = []
    for n, v in junc:
        for c in clusters:
            if min(np.linalg.norm(v["position_mm"] - cl["nodes"][m]["position_mm"]) for m in c) < cluster_mm:
                c.append(n)
                break
        else:
            clusters.append([n])
    best = None
    for c in clusters:
        out = [b for b in cl["branches"] if (b["node_a"] in c) != (b["node_b"] in c)]   # branches leaving the cluster
        if best is None or len(out) > len(best[1]):
            best = (c, out)
    c, out = best
    centre = np.mean([cl["nodes"][n]["position_mm"] for n in c], axis=0)
    dirs = []
    for b in out:
        P = b["points_mm"] if b["node_a"] in c else b["points_mm"][::-1]
        k = min(len(P) - 1, max(1, int(10.0 / max(cl["voxel_mm"], 1e-6))))
        d = P[k] - P[0]
        dirs.append({"branch": b["id"], "direction": (d / (np.linalg.norm(d) + 1e-9)).tolist(), "length_mm": b["length_mm"],
                     "radius_mm_median": float(np.median(b["radius_mm"]))})
    return {"centre_mm": centre.tolist(), "n_branches": len(out), "is_trifurcation": len(out) >= 4,
            "junction_nodes": [int(n) for n in c], "branches": dirs}


def _tangents(P: np.ndarray, half_mm: float = 8.0) -> np.ndarray:
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    T = np.zeros_like(P)
    for i in range(len(P)):
        a = np.searchsorted(s, s[i] - half_mm)
        b = min(len(P) - 1, np.searchsorted(s, s[i] + half_mm))
        d = P[b] - P[max(0, a)]
        T[i] = d / (np.linalg.norm(d) + 1e-9)
    return T, s


def cross_section(lumen: np.ndarray, A: np.ndarray, centre: np.ndarray, normal: np.ndarray, half_mm: float = 30.0,
                  step_mm: float = 0.25) -> dict:
    """Lumen cut by the plane (centre, normal): area, equivalent / major / minor diameters."""
    n = normal / np.linalg.norm(normal)
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    g = np.arange(-half_mm, half_mm + 1e-9, step_mm)
    X, Y = np.meshgrid(g, g)
    P = centre + X[..., None] * u + Y[..., None] * v
    ijk = mm2vox(A, P.reshape(-1, 3)).T
    lo = np.maximum(np.floor(ijk.min(1)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(ijk.max(1)).astype(int) + 3, lumen.shape)
    sub = lumen[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    vals = ndi.map_coordinates(sub, ijk - lo[:, None], order=1, mode="constant").reshape(X.shape) > 0.5
    lab, _ = ndi.label(vals)
    c = lab[len(g) // 2, len(g) // 2]
    if c == 0:
        d = ndi.distance_transform_edt(lab == 0)
        c = lab.flat[np.argmin(np.where(lab > 0, d, np.inf))] if lab.max() else 0
    region = lab == c if c else np.zeros_like(vals)
    area = float(region.sum() * step_mm ** 2)
    out = {"area_mm2": area, "equivalent_diameter_mm": float(2 * np.sqrt(area / np.pi)), "image": region,
           "axes_u": u.tolist(), "axes_v": v.tolist(), "step_mm": step_mm, "half_mm": half_mm}
    if region.sum() > 10:
        q = np.stack([X[region], Y[region]], 1)
        q -= q.mean(0)
        ev, evec = np.linalg.eigh(np.cov(q.T))
        proj = q @ evec
        out["major_diameter_mm"] = float(np.ptp(proj[:, 1]))
        out["minor_diameter_mm"] = float(np.ptp(proj[:, 0]))
        out["major_axis_mm"] = (evec[0, 1] * u + evec[1, 1] * v).tolist()
    return out


def measurement_plane(cl: dict, lumen: np.ndarray, A: np.ndarray, *, window_mm: float = 30.0,
                      junction_clear_mm: float = 15.0, end_clear_mm: float = 15.0) -> dict:
    """Straightest `window_mm` stretch of the main vessel, away from junctions and ends;
    the measurement plane is orthogonal to the centerline at its middle (diameter protocol)."""
    path = main_path(cl)
    P, R = path_points(cl, path)
    T, s = _tangents(P)
    junc = np.array([v["position_mm"] for v in cl["nodes"].values() if v["degree"] >= 3]) if cl["nodes"] else np.zeros((0, 3))
    best = None
    for i in range(len(P)):
        a = np.searchsorted(s, s[i] - window_mm / 2)
        b = np.searchsorted(s, s[i] + window_mm / 2)
        if a <= 0 or b >= len(P) or s[i] < end_clear_mm or s[-1] - s[i] < end_clear_mm:
            continue
        if len(junc) and np.min(np.linalg.norm(junc - P[i], axis=1)) < junction_clear_mm:
            continue
        curv = float(np.degrees(np.arccos(np.clip(np.sum(T[a:b] * T[i], axis=1), -1, 1))).mean())
        if best is None or curv < best[0]:
            best = (curv, i)
    if best is None:
        best = (np.nan, len(P) // 2)
    curv, i = best
    cs = cross_section(lumen, A, P[i], T[i])
    # max-diameter position along the main vessel (alternative protocol)
    j = int(np.argmax(R))
    return {"main_path_branches": path, "main_path_length_mm": float(s[-1]),
            "point_mm": P[i].tolist(), "normal": T[i].tolist(), "arc_position_mm": float(s[i]),
            "mean_tangent_deviation_deg": curv, "cross_section": {k: v for k, v in cs.items() if k != "image"},
            "expected_diameter_mm": cs["equivalent_diameter_mm"], "radius_edt_mm": float(R[i]),
            "max_radius_point_mm": P[j].tolist(), "max_radius_mm": float(R[j]),
            "_image": cs["image"], "_path": (P, R, s)}
