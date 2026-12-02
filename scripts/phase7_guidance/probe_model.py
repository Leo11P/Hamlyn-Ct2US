"""Probe 3D model (parametric C4-1-like convex probe, or a user STL) and a small software renderer used by
the guidance display.

The parametric model is built directly in the US *image frame* (mm): origin at the centre of the transducer
face, x lateral, y depth (beam, away from the probe), z elevation. The body therefore extends towards -y.
The four ArUco markers are placed at their real positions (phase-3 marker map + phase-4 calibration), so the
rendered probe shows the same marker layout the operator sees.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..common.io import load_json

PART_BODY, PART_FACE, PART_CABLE, PART_MARKER = 0, 1, 2, 3


def _quad(F, a, b, c, d):
    F += [(a, b, c), (a, c, d)]


def _add_prism(V, F, P, part, parts, cap=True):
    """Prism through a list of closed cross-sections P (list of (m,3) rings, same m)."""
    base = len(V)
    m = len(P[0])
    for ring in P:
        V += [tuple(p) for p in ring]
    nf0 = len(F)
    for r in range(len(P) - 1):
        for i in range(m):
            j = (i + 1) % m
            _quad(F, base + r * m + i, base + r * m + j, base + (r + 1) * m + j, base + (r + 1) * m + i)
    if cap:
        for r in (0, len(P) - 1):
            c = len(V)
            V.append(tuple(np.mean(P[r], axis=0)))
            for i in range(m):
                j = (i + 1) % m
                F.append((c, base + r * m + j, base + r * m + i) if r == 0 else (c, base + r * m + i, base + r * m + j))
    parts += [part] * (len(F) - nf0)


def parametric_probe(cfg, session, geo: dict, *, width_mm=45.0, thickness_mm=24.0, length_mm=150.0, cable_len_mm=40.0):
    """Returns V (n,3), F (m,3), part (m,), markers {id: (centre, normal, u, v)} in image-frame mm."""
    R = geo["r_top_px"] / geo["px_per_mm"]
    w, t = width_mm / 2, thickness_mm / 2
    th_max = min(np.arcsin(min(0.95, (w - 2) / R)), max(abs(geo["theta_left_rad"]), abs(geo["theta_right_rad"])))
    V, F, part = [], [], []
    # head: convex face (arc in x-y), extruded along z
    th = np.linspace(-th_max, th_max, 17)
    arc = np.stack([R * np.sin(th), R * np.cos(th) - R], 1)            # face at y ~ 0, centre at (0, -R)
    y_shoulder = arc[0, 1] - 6.0
    # head cross-section (x-y outline) closed by the shoulder line, extruded in z
    outline = np.vstack([arc, [[w, y_shoulder], [-w, y_shoulder]]])
    rings = [np.c_[outline, np.full(len(outline), z)] for z in (-t, t)]
    nf = len(F)
    _add_prism(V, F, [r for r in rings], PART_BODY, part, cap=True)
    # recolour the face quads (first len(arc)-1 quads of the side band)
    for q in range(len(arc) - 1):
        part[nf + 2 * q] = PART_FACE
        part[nf + 2 * q + 1] = PART_FACE
    # handle: rounded-rectangle cross-section, slight taper towards the cable
    def rrect(hw, ht, r=4.0, n=4):
        pts = []
        for cx, cy, a0 in ((hw - r, ht - r, 0), (-hw + r, ht - r, 90), (-hw + r, -ht + r, 180), (hw - r, -ht + r, 270)):
            for a in np.radians(np.linspace(a0, a0 + 90, n)):
                pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
        return np.array(pts)

    ys = np.linspace(y_shoulder, y_shoulder - length_mm, 6)
    rings = []
    for y in ys:
        s = 1.0 - 0.18 * (y_shoulder - y) / length_mm
        q = rrect(w * s, t * (0.95 + 0.05 * s))
        rings.append(np.c_[q[:, 0], np.full(len(q), y), q[:, 1]])
    _add_prism(V, F, rings, PART_BODY, part)
    # cable
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    y0 = ys[-1]
    rings = [np.c_[5 * np.cos(a), np.full(12, y), 5 * np.sin(a)] for y in (y0, y0 - cable_len_mm)]
    _add_prism(V, F, rings, PART_CABLE, part)
    markers = marker_layout(cfg, session)
    V = np.array(V, float)
    # markers: thin squares on the body surface, at the real positions
    for mid, (c, n, u, v) in markers.items():
        h = 7.0
        b = len(V)
        q = np.array([c + n * 0.6 + s1 * h * u + s2 * h * v for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        V = np.vstack([V, q])
        F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
        part += [PART_MARKER, PART_MARKER]
    return V, np.array(F, int), np.array(part, int), markers


def marker_layout(cfg, session) -> dict:
    """Marker centres / outward normals / in-plane axes in the image frame, from the marker map."""
    try:
        cal = load_json(cfg.out("phase4_probe_calib", "probe_calibration.json", mkdir=False))
        mm = load_json(cfg.out("phase3_tracking", session, "fused", "marker_map_refined.json", mkdir=False))
    except FileNotFoundError:
        return {}
    Ti = np.linalg.inv(np.array(cal["T_probe_image"]))
    out = {}
    for mid, v in mm["markers"].items():
        T = Ti @ np.array(v["T_ref_marker"])
        c, n = T[:3, 3], T[:3, 2]
        # ArUco z points out of the marker plane towards the viewer = outwards from the probe
        if (c - np.array([0, c[1], 0])) @ n < 0:
            n = -n
        out[int(mid)] = (c, n, T[:3, 0], T[:3, 1])
    return out


def resolve_path(cfg, path: str):
    """Absolute path, or relative to the project folder, or relative to DATA/."""
    from pathlib import Path

    p = Path(str(path).strip().strip('"').strip("'"))
    if p.is_absolute():
        return p
    root = cfg.data_dir.parent
    return (root / p) if (root / p).exists() else cfg.data_path(p)


def decimate(V: np.ndarray, F: np.ndarray, cell_mm: float = 2.5):
    """Vertex-clustering decimation (for fast software rendering only)."""
    q = np.floor((V - V.min(0)) / cell_mm).astype(np.int64)
    key = (q[:, 0] * 100003 + q[:, 1]) * 100003 + q[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    Vn = np.zeros((len(uk), 3))
    np.add.at(Vn, inv, V)
    Vn /= np.bincount(inv)[:, None]
    Fn = inv[F]
    ok = (Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])
    Fn = Fn[ok]
    _, idx = np.unique(np.sort(Fn, axis=1), axis=0, return_index=True)
    return Vn, Fn[np.sort(idx)]


def align_stl(V: np.ndarray, notch_side: str = "left", snap_deg: float = 15.0) -> tuple[np.ndarray, dict]:
    """Rigid transform model -> US image frame for a probe STL in an arbitrary CAD frame.
      long axis  = 1st principal axis; the transducer face is the end with the wider cross-section (the head),
                   image y (beam) points out of the face
      lateral    = 2nd principal axis (head width); its sign from the orientation notch (asymmetric bump on the
                   head), which by the screen convention is on the image *left* (notch_side = "left": -x)
      elevation  = z = x cross y (right-handed image frame)
      origin     = apex of the convex face on the probe mid-plane
    """
    c = V.mean(0)
    _, _, Vt = np.linalg.svd(V - c, full_matrices=False)
    a1, a2 = Vt[0], Vt[1]
    # CAD exports are usually axis-aligned; asymmetric details (notch, cable) tilt the principal axes by a few
    # degrees, so snap to the model axes when they are within snap_deg
    E = np.eye(3)
    for i, a in enumerate((a1, a2)):
        j = int(np.argmax(np.abs(a)))
        if abs(a[j]) > np.cos(np.radians(snap_deg)):
            a = np.sign(a[j]) * E[j]
        if i == 0:
            a1 = a
        else:
            a2 = a - (a @ a1) * a1
            a2 /= np.linalg.norm(a2)
    t = (V - c) @ a1
    L = np.ptp(t)
    lo, hi = t < t.min() + 0.25 * L, t > t.max() - 0.25 * L
    w_lo, w_hi = np.ptp((V[lo] - c) @ a2), np.ptp((V[hi] - c) @ a2)
    y = -a1 if w_lo > w_hi else a1                      # beam points out of the head end
    head = lo if w_lo > w_hi else hi
    s2 = (V[head] - c) @ a2
    handle = hi if head is lo else lo
    mid2 = float(np.median((V[handle] - c) @ a2))       # the handle is symmetric: its centre is the reference
    bump_pos = s2.max() - mid2 > (mid2 - s2.min()) + 1.0  # notch protrudes on +a2
    notch_dir = a2 if bump_pos else -a2
    x = -notch_dir if notch_side == "left" else notch_dir
    x -= (x @ y) * y
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    # face apex: on the mid-plane (x ~ 0, z ~ 0 around the head centre), most extreme along y
    px, pz = (V - c) @ x, (V - c) @ z
    cx = 0.5 * (np.percentile(px[head], 2) + np.percentile(px[head], 98))
    cz = 0.5 * (np.percentile(pz[head], 2) + np.percentile(pz[head], 98))
    # the face is usually tessellated across the full thickness (no vertices on the mid-plane): look for the
    # apex among the head vertices close to the lateral centre, and centre the thickness separately
    py = (V - c) @ y
    m = head & (np.abs(px - cx) < 4)
    origin = c + cx * x + cz * z + (py[m].max() if m.any() else py[head].max()) * y
    R = np.stack([x, y, z])                             # rows: image axes in model coordinates
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ origin
    info = {"length_mm": float(L), "head_width_mm": float(max(w_lo, w_hi)), "notch_found_on": "+a2" if bump_pos else "-a2",
            "notch_side_in_image": notch_side, "face_apex_model_mm": origin.tolist()}
    return T, info


def load_probe(cfg, session, geo, g: dict):
    """User STL ([guidance] probe_stl; pose from probe_stl_T_image_model, else automatic alignment) or the
    parametric model. Returns V, F, part, markers (image frame) and, for a user STL, the alignment info."""
    path = str(g.get("probe_stl", "") or "")
    markers = marker_layout(cfg, session)
    if not path:
        V, F, part, markers = parametric_probe(cfg, session, geo)
        return V, F, part, markers
    from ..phase4_ct_calib.mesh import read_stl

    V0, F0 = read_stl(resolve_path(cfg, path))
    if g.get("probe_stl_T_image_model") is not None:
        T = np.array(g["probe_stl_T_image_model"], float)
        info = {"source": "config"}
    else:
        T, info = align_stl(V0, str(g.get("probe_notch_side", "left")))
        info["source"] = "automatic"
    V = V0 @ T[:3, :3].T + T[:3, 3]
    V, F = decimate(V, F0, float(g.get("probe_render_cell_mm", 3.0)))
    part = np.zeros(len(F), int)
    cen = V[F].mean(1)
    part[cen[:, 1] > -3.0] = PART_FACE                  # the transducer face region
    # marker patches at their real positions
    V = list(map(tuple, V))
    F = [tuple(f) for f in F]
    part = list(part)
    for mid, (c, n, u, v) in markers.items():
        b = len(V)
        V += [tuple(c + n * 0.6 + s1 * 7 * u + s2 * 7 * v) for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
        part += [PART_MARKER, PART_MARKER]
    load_probe.info = {**info, "T_image_model": T.tolist(), "n_render_faces": len(F), "n_stl_faces": int(len(F0))}
    return np.array(V, float), np.array(F, int), np.array(part, int), markers


# ----------------------------------------------------------------------------- renderer
PART_COL = {PART_BODY: (150, 150, 150), PART_FACE: (90, 90, 90), PART_CABLE: (60, 60, 60), PART_MARKER: (255, 255, 255)}
MARKER_COL = {1: (0, 0, 255), 2: (0, 200, 0), 3: (255, 128, 0), 4: (0, 200, 255)}


class ProbeRenderer:
    """Orthographic flat-shaded painter's renderer for one or two probe meshes on a small canvas."""

    def __init__(self, V, F, part, markers, size=(460, 300), scale=1.35):
        self.V, self.F, self.part, self.markers = V, F, part, markers
        self.size, self.scale = size, scale
        # per-face marker id (for colouring)
        self.face_marker = np.full(len(F), -1)
        mids = sorted(markers)
        mf = np.flatnonzero(part == PART_MARKER)
        for j, f in enumerate(mf):
            self.face_marker[f] = mids[j // 2] if j // 2 < len(mids) else -1
        self.centre = V.mean(0)
        self.top = np.array([0.0, 0.7 * float(V[:, 1].min()), 0.0])     # upper handle (image frame): pivot of the rotation arrow

    def project(self, P, view_R):
        return self._project(P, view_R)

    def _project(self, P, view_R):
        Q = (P - self.centre) @ view_R.T                          # camera frame: x right, y down, z into the screen
        W, H = self.size
        return np.c_[W / 2 + self.scale * Q[:, 0], H / 2 + 22 * H / 300 + self.scale * Q[:, 1]], Q[:, 2]

    def _rot(self, P, R):
        return (P - self.centre) @ R.T + self.centre

    def draw(self, img, R_model, view_R, *, ghost=False, colour=(0, 255, 0), alpha=0.45, labels=True):
        """R_model: model (image frame) -> scene rotation about the model centre; view_R: scene -> camera rotation."""
        V = self.V @ R_model.T
        P2, Z = self._project(self._rot(self.V, R_model), view_R)
        Fz = Z[self.F].mean(1)
        N = np.cross(V[self.F[:, 1]] - V[self.F[:, 0]], V[self.F[:, 2]] - V[self.F[:, 0]])
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        Nc = N @ view_R.T
        light = np.array([-0.3, -0.5, -0.8])
        light /= np.linalg.norm(light)
        shade = 0.35 + 0.65 * np.clip(np.abs(Nc @ light), 0, 1)
        order = np.argsort(-Fz)
        if ghost:
            mask = np.zeros(img.shape[:2], np.uint8)
            for f in order:
                cv2.fillPoly(mask, [np.round(P2[self.F[f]]).astype(np.int32)], 255)
            tint = np.zeros_like(img)
            tint[:] = colour
            m = mask > 0
            img[m] = (alpha * tint[m] + (1 - alpha) * img[m]).astype(np.uint8)
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, colour, 2, cv2.LINE_AA)
            return img
        for f in order:
            m = self.face_marker[f]
            base = MARKER_COL.get(m, PART_COL.get(int(self.part[f]), (150, 150, 150))) if m >= 0 else PART_COL.get(int(self.part[f]), (150, 150, 150))
            col = tuple(int(c * shade[f]) for c in base)
            cv2.fillPoly(img, [np.round(P2[self.F[f]]).astype(np.int32)], col, cv2.LINE_AA)
        if labels and not ghost:
            for mid, (c, n, _, _) in self.markers.items():
                q2, _ = self._project(self._rot((c + 9 * n)[None], R_model), view_R)
                if (R_model @ n) @ view_R[2] < 0.3:                # marker facing the camera
                    cv2.putText(img, str(mid), tuple(np.round(q2[0]).astype(int) - [5, -5]), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 2, cv2.LINE_AA)
        return img


def write_stl_model(path, V, F):
    from ..phase4_ct_calib.mesh import write_stl

    return write_stl(path, V, F, name="probe_parametric_image_frame")


def alignment_qc(path, V, F, part, markers, sector=None):
    """Three orthographic views of the probe in the image frame, with the markers and the US sector."""
    tiles = []
    for name, (a, b, d) in {"look along z (elevation): x right, y down": (0, 1, 2),
                            "look along x (lateral): z right, y down": (2, 1, 0),
                            "top: x right, z down": (0, 2, 1)}.items():
        sc = 2.5
        P = V[:, [a, b]]
        lo = P.min(0) - 10
        hi = P.max(0) + 10
        if sector is not None and (a, b) == (0, 1):
            hi[1] = max(hi[1], 60)
        img = np.full((int((hi[1] - lo[1]) * sc) + 30, int((hi[0] - lo[0]) * sc) + 20, 3), 30, np.uint8)
        N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        for f in np.argsort(V[F][:, :, d].mean(1)):
            q = ((P[F[f]] - lo) * sc + [10, 25]).astype(np.int32)
            g = int(60 + 160 * abs(N[f, d]))
            col = (g, g, g) if part[f] != PART_FACE else (g // 2, g // 2, g)
            cv2.fillPoly(img, [q], col)
        if sector is not None and (a, b) == (0, 1):
            o = sector.outline(40)
            o = o[o[:, 1] < hi[1] - 2]
            cv2.polylines(img, [((o - lo) * sc + [10, 25]).astype(np.int32)], False, (0, 200, 255), 1, cv2.LINE_AA)
        for mid, (c, n, _, _) in markers.items():
            q = ((np.array([c[a], c[b]]) - lo) * sc + [10, 25]).astype(int)
            cv2.circle(img, tuple(q), 5, MARKER_COL.get(mid, (255, 255, 255)), -1)
            cv2.putText(img, str(mid), tuple(q + [6, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        q = ((np.array([0.0, 0.0]) - lo) * sc + [10, 25]).astype(int)
        cv2.drawMarker(img, tuple(q), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(img, name, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 8, cv2.BORDER_CONSTANT) for t in tiles]
    cv2.imwrite(str(path), np.hstack(tiles))


def marker_surface_check(V, markers) -> dict:
    """Distance of each marker centre from the probe surface (small = markers sit on the model)."""
    out = {}
    for mid, (c, n, _, _) in markers.items():
        d = np.linalg.norm(V - c, axis=1)
        out[str(mid)] = float(d.min())
    return out
