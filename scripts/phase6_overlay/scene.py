"""Shared scene for phases 6-10: final per-frame poses, US geometry, CT meshes / centreline / targets,
mesh-plane intersection (expected contours) and CT reslicing on the US image plane.

Conventions
  image frame (mm): origin at the centre of the transducer face, x lateral, y depth, z elevation
  T_ct_image (4x4): image mm -> CT mm, from phase 5b (`us_frames_ct.npz`)
  contours are stored in image mm with, per vertex, the CT lumen-surface normal expressed in the image frame
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..common.io import load_json

P4 = "phase4_ct"
P5 = "phase5_registration"
P5B = "phase5b_refine"
PHASE = "phase6_overlay"


# ----------------------------------------------------------------------------- US sector geometry
class Sector:
    """Convex sector in image mm (speed-of-sound corrected radial scale, as phase 4/5)."""

    def __init__(self, geo: dict):
        self.geo = geo
        self.R = geo["r_top_px"] / geo["px_per_mm"]                    # probe radius (mm)
        self.k = geo.get("speed_of_sound_scale", 1.0)
        self.depth = geo["depth_mm"] * self.k                          # imaging depth below the face (corrected mm)
        self.th0, self.th1 = geo["theta_left_rad"], geo["theta_right_rad"]

    def polar(self, x, y):
        yy = np.asarray(y) + self.R
        return np.hypot(x, yy), np.arctan2(x, yy)

    def inside(self, x, y, margin_mm: float = 0.0) -> np.ndarray:
        r, th = self.polar(x, y)
        dm = margin_mm / np.maximum(r, 1e-6)
        return (r >= self.R + margin_mm) & (r <= self.R + self.depth - margin_mm) & (th >= self.th0 + dm) & (th <= self.th1 - dm)

    def beam_dir(self, x, y) -> np.ndarray:
        """Unit scan-line direction (away from the probe) at image points: radial from the virtual apex."""
        yy = np.asarray(y) + self.R
        r = np.hypot(x, yy)
        return np.stack([np.asarray(x) / r, yy / r], -1)

    def outline(self, n: int = 60) -> np.ndarray:
        th = np.linspace(self.th0, self.th1, n)
        top = np.stack([self.R * np.sin(th), self.R * np.cos(th) - self.R], 1)
        Rb = self.R + self.depth
        bot = np.stack([Rb * np.sin(th[::-1]), Rb * np.cos(th[::-1]) - self.R], 1)
        return np.vstack([top, bot])


# ----------------------------------------------------------------------------- mesh slicing
def slice_mesh(V: np.ndarray, F: np.ndarray, FN: np.ndarray, o: np.ndarray, n: np.ndarray):
    """Intersect a triangle mesh with the plane (o, n). Returns a list of (points (m,3), normals (m,3), closed)."""
    s = (V - o) @ n
    sf = s[F]
    cross = (sf.min(1) < 0) & (sf.max(1) > 0)
    fi = np.flatnonzero(cross)
    if len(fi) == 0:
        return []
    Fc = F[fi]
    Sc = sf[fi]
    # for each crossing face, the two edges whose endpoints change sign
    E = np.stack([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]], 1)          # (m,3,2)
    SE = np.stack([Sc[:, [0, 1]], Sc[:, [1, 2]], Sc[:, [2, 0]]], 1)
    ch = (SE[..., 0] < 0) != (SE[..., 1] < 0)                                 # (m,3)
    # exactly two per face (vertices exactly on the plane are vanishingly rare with float coords)
    ok = ch.sum(1) == 2
    fi, E, SE, ch = fi[ok], E[ok], SE[ok], ch[ok]
    idx = np.argsort(~ch, axis=1, kind="stable")[:, :2]                       # the two crossing edges
    rows = np.arange(len(fi))[:, None]
    e2 = E[rows, idx]                                                         # (m,2,2) vertex ids
    s2 = SE[rows, idx]
    a, b = e2[..., 0], e2[..., 1]
    tpar = s2[..., 0] / (s2[..., 0] - s2[..., 1])
    P = V[a] + (V[b] - V[a]) * tpar[..., None]                               # (m,2,3)
    keys = np.sort(e2, axis=2)
    k0 = keys[:, 0, 0].astype(np.int64) * (len(V) + 1) + keys[:, 0, 1]
    k1 = keys[:, 1, 0].astype(np.int64) * (len(V) + 1) + keys[:, 1, 1]
    # adjacency edge-key -> segments
    from collections import defaultdict

    adj = defaultdict(list)
    for i, (u, w) in enumerate(zip(k0.tolist(), k1.tolist())):
        adj[u].append(i)
        adj[w].append(i)
    pt = {}
    for i, (u, w) in enumerate(zip(k0.tolist(), k1.tolist())):
        pt[u] = P[i, 0]
        pt[w] = P[i, 1]
    used = np.zeros(len(fi), bool)
    segs_k = np.stack([k0, k1], 1)
    out = []
    for start in range(len(fi)):
        if used[start]:
            continue
        used[start] = True
        chain_k = [int(segs_k[start, 0]), int(segs_k[start, 1])]
        chain_f = [start]
        closed = False
        for direction in (1, 0):                                              # grow forward, then backward
            while True:
                end = chain_k[-1] if direction else chain_k[0]
                nxt = [j for j in adj[end] if not used[j]]
                if not nxt:
                    if end == (chain_k[0] if direction else chain_k[-1]) and len(chain_k) > 3:
                        closed = True
                    break
                j = nxt[0]
                used[j] = True
                other = int(segs_k[j, 1]) if int(segs_k[j, 0]) == end else int(segs_k[j, 0])
                if direction:
                    chain_k.append(other)
                    chain_f.append(j)
                else:
                    chain_k.insert(0, other)
                    chain_f.insert(0, j)
            if closed:
                break
        if chain_k[0] == chain_k[-1]:
            closed = True
            chain_k = chain_k[:-1]
        pts = np.array([pt[k] for k in chain_k])
        fn = FN[fi[np.array(chain_f)]]
        # vertex normal = mean of the two adjacent segment normals
        if closed:
            vn = fn + np.roll(fn, 1, axis=0)
        else:
            vn = np.vstack([fn[:1], fn[:-1] + fn[1:], fn[-1:]])[: len(pts)]
            if len(vn) < len(pts):
                vn = np.vstack([vn, fn[-1:]])
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        out.append((pts, vn, closed))
    return out


def face_normals(V, F):
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------- contours container
@dataclass
class Contour:
    frame: int
    kind: str                 # "lumen" | "wall"
    label: str
    branch: int
    closed: bool
    xy: np.ndarray            # (m,2) image mm
    normal: np.ndarray        # (m,3) surface normal in the image frame (outward from the lumen)
    inside: np.ndarray = field(default=None)    # (m,) inside the visible sector

    @property
    def area_mm2(self) -> float:
        if not self.closed or len(self.xy) < 3:
            return 0.0
        x, y = self.xy[:, 0], self.xy[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @property
    def eq_diameter_mm(self) -> float:
        return float(2 * np.sqrt(self.area_mm2 / np.pi))


# ----------------------------------------------------------------------------- scene
class Scene:
    def __init__(self, cfg, session: str, *, need_cbct: bool = False):
        from ..phase0_inventory import us_geometry
        from ..phase4_ct_calib import ct_io

        self.cfg, self.session = cfg, session
        z = np.load(cfg.out(P5B, session, "us_frames_ct.npz", mkdir=False))
        self.frames = z["us_frame"].astype(int)
        self.t = z["t_ref"].astype(float)
        self.T = z["T_ct_image"]
        self.weight = z["robust_weight"] if "robust_weight" in z.files else np.ones(len(self.frames))
        self.pos = {int(f): k for k, f in enumerate(self.frames)}
        self.geo, self.mask = us_geometry.load(cfg, session)
        self.sector = Sector(self.geo)
        self.lumen, self.A = ct_io.load_mask(cfg.out(P4, "lumen.nii.gz", mkdir=False))
        self.targets = load_json(cfg.out(P4, "targets.json", mkdir=False))
        self.cl = load_json(cfg.out(P4, "centerline.json", mkdir=False))
        self._labels()
        self._meshes()
        self.cbct = None
        if need_cbct:
            self.load_cbct()

    # -------------------------------------------------------------- geometry per frame
    def plane(self, k: int):
        T = self.T[k]
        return T[:3, 3], T[:3, 0], T[:3, 1], T[:3, 2]               # origin, lateral, depth, elevation (CT)

    def to_image(self, k: int, P_ct: np.ndarray) -> np.ndarray:
        Ti = np.linalg.inv(self.T[k])
        return P_ct @ Ti[:3, :3].T + Ti[:3, 3]

    def to_ct(self, k: int, P_img: np.ndarray) -> np.ndarray:
        P = np.c_[P_img, np.zeros(len(P_img))] if P_img.shape[1] == 2 else P_img
        return P @ self.T[k][:3, :3].T + self.T[k][:3, 3]

    # -------------------------------------------------------------- labels from the centreline
    def _labels(self):
        mp = set(self.targets.get("measurement_plane", {}).get("main_path_branches", []))
        tri = self.targets.get("trifurcation") or {}
        tri_small = [b["branch"] for b in tri.get("branches", []) if b["branch"] not in mp]
        self.tri_centre = np.array(tri["centre_mm"]) if tri else None
        names = {}
        for b in self.cl["branches"]:
            if b["id"] in mp:
                names[b["id"]] = "main vessel"
            elif b["id"] in tri_small:
                names[b["id"]] = f"trifurcation branch {tri_small.index(b['id']) + 1}"
            else:
                names[b["id"]] = "side branch"
        self.branch_name = names
        P, B, Rr = [], [], []
        for b in self.cl["branches"]:
            q = np.array(b["points_mm"])
            P.append(q)
            B += [b["id"]] * len(q)
            Rr += list(b["radius_mm"]) if len(b["radius_mm"]) == len(q) else [np.median(b["radius_mm"])] * len(q)
        from scipy.spatial import cKDTree

        self.cl_pts, self.cl_branch, self.cl_radius = np.vstack(P), np.array(B), np.array(Rr, float)
        self.cl_tree = cKDTree(self.cl_pts)
        # tangents along each branch
        T = np.zeros_like(self.cl_pts)
        i0 = 0
        for b in self.cl["branches"]:
            q = np.array(b["points_mm"])
            g = np.gradient(q, axis=0) if len(q) > 1 else np.array([[1.0, 0, 0]])
            T[i0:i0 + len(q)] = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
            i0 += len(q)
        self.cl_tangent = T

    def label_for(self, P_ct: np.ndarray) -> tuple[str, int]:
        _, j = self.cl_tree.query(P_ct)
        br = int(np.bincount(self.cl_branch[j]).argmax())
        name = self.branch_name.get(br, "vessel")
        if self.tri_centre is not None and np.linalg.norm(P_ct.mean(0) - self.tri_centre) < 20:
            name = "trifurcation"
        return name, br

    def nearest_centerline(self, p_ct: np.ndarray):
        _, j = self.cl_tree.query(p_ct)
        return self.cl_pts[j], self.cl_tangent[j], float(self.cl_radius[j]), int(self.cl_branch[j])

    # -------------------------------------------------------------- meshes (cached)
    def _meshes(self):
        from ..phase4_ct_calib import ct_io
        from ..phase4_ct_calib.mesh import mask_to_mesh

        cache = self.cfg.out(PHASE, "meshes.npz")
        if cache.exists():
            z = np.load(cache)
            self.mesh = {"lumen": (z["lumen_V"], z["lumen_F"]), "wall": (z["wall_V"], z["wall_F"])}
        else:
            Vl, Fl = mask_to_mesh(self.lumen, self.A, smooth_vox=1.0)
            wall, _ = ct_io.load_mask(self.cfg.out(P4, "wall.nii.gz", mkdir=False))
            Vw, Fw = mask_to_mesh(wall | self.lumen, self.A, smooth_vox=1.0, step=2)
            np.savez_compressed(cache, lumen_V=Vl, lumen_F=Fl, wall_V=Vw, wall_F=Fw)
            self.mesh = {"lumen": (Vl, Fl), "wall": (Vw, Fw)}
        # outward orientation, decided on the lumen mesh (marching cubes is consistent across masks):
        # a point 1 mm along the normal of most faces must be outside the lumen
        V, F = self.mesh["lumen"]
        N = face_normals(V, F)
        sub = np.random.default_rng(0).choice(len(F), min(3000, len(F)), replace=False)
        ijk = np.round(ct_io.mm2vox(self.A, V[F[sub]].mean(1) + 1.0 * N[sub])).astype(int)
        ijk = np.clip(ijk, 0, np.array(self.lumen.shape) - 1)
        sign = -1.0 if self.lumen[ijk[:, 0], ijk[:, 1], ijk[:, 2]].mean() > 0.5 else 1.0
        self.mesh_fn = {k: sign * face_normals(V_, F_) for k, (V_, F_) in self.mesh.items()}

    # -------------------------------------------------------------- expected contours
    def contours(self, k: int, kinds=("lumen", "wall"), min_len: int = 6) -> list[Contour]:
        o, x, y, z = self.plane(k)
        out = []
        Ri = self.T[k][:3, :3].T
        for kind in kinds:
            V, F = self.mesh[kind]
            for pts, nrm, closed in slice_mesh(V, F, self.mesh_fn[kind], o, z):
                if len(pts) < min_len:
                    continue
                q = self.to_image(k, pts)
                lab, br = self.label_for(pts) if kind == "lumen" else ("wall", -1)
                c = Contour(int(self.frames[k]), kind, lab, br, bool(closed), q[:, :2], nrm @ Ri.T)
                c.inside = self.sector.inside(c.xy[:, 0], c.xy[:, 1])
                if c.inside.any():
                    out.append(c)
        return out

    # -------------------------------------------------------------- CT reslice
    def load_cbct(self):
        from ..phase4_ct_calib import ct_io

        V, A = ct_io.load(self.cfg.data_path(self.cfg.section("ct")["file"]), 1)
        # crop to the lumen bounding box + 70 mm (keeps the plate and the posts) to save memory
        from scipy import ndimage as ndi

        sl = ndi.find_objects(self.lumen.astype(np.uint8))[0]
        m = int(70 / float(np.linalg.norm(A[:3, 0])))
        sl = tuple(slice(max(0, s.start - m), min(V.shape[i], s.stop + m)) for i, s in enumerate(sl))
        self.cbct = np.ascontiguousarray(V[sl]).astype(np.float32)
        S = np.eye(4)
        S[:3, 3] = [s.start for s in sl]
        self.cbct_A = A @ S
        lo, hi = np.percentile(self.cbct[::4, ::4, ::4], [1, 99.7])
        self.cbct_window = (float(lo), float(hi))

    def reslice(self, k: int, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """CBCT intensities (0-255) on an image-mm grid of the US plane."""
        from scipy import ndimage as ndi

        P = self.to_ct(k, np.stack([X.ravel(), Y.ravel()], 1))
        Ai = np.linalg.inv(self.cbct_A)
        ijk = P @ Ai[:3, :3].T + Ai[:3, 3]
        v = ndi.map_coordinates(self.cbct, ijk.T, order=1, mode="constant", cval=self.cbct_window[0]).reshape(X.shape)
        lo, hi = self.cbct_window
        return np.clip((v - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- contour storage (npz)
def save_contours(path, cs: list[Contour]):
    rows, X, N = [], [], []
    for i, c in enumerate(cs):
        rows.append((c.frame, i, c.kind, c.label, c.branch, int(c.closed)))
        X.append(np.c_[np.full(len(c.xy), i), c.xy, c.inside.astype(float)])
        N.append(c.normal)
    np.savez_compressed(path, frame=np.array([r[0] for r in rows]), cid=np.array([r[1] for r in rows]),
                        kind=np.array([r[2] for r in rows]), label=np.array([r[3] for r in rows]),
                        branch=np.array([r[4] for r in rows]), closed=np.array([r[5] for r in rows]),
                        pts=np.vstack(X) if X else np.zeros((0, 4)), normals=np.vstack(N) if N else np.zeros((0, 3)))


def load_contours(path) -> dict[int, list[Contour]]:
    z = np.load(path, allow_pickle=False)
    by_frame: dict[int, list[Contour]] = {}
    P, N = z["pts"], z["normals"]
    order = np.argsort(P[:, 0], kind="stable")
    P, N = P[order], N[order]
    bounds = np.searchsorted(P[:, 0], np.arange(len(z["cid"]) + 1))
    for i in range(len(z["cid"])):
        a, b = bounds[i], bounds[i + 1]
        c = Contour(int(z["frame"][i]), str(z["kind"][i]), str(z["label"][i]), int(z["branch"][i]), bool(z["closed"][i]),
                    P[a:b, 1:3], N[a:b], P[a:b, 3] > 0.5)
        by_frame.setdefault(c.frame, []).append(c)
    return by_frame
