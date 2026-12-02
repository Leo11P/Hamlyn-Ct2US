"""Surface meshes from binary masks (marching cubes) written as binary STL in CT millimetres."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def mask_to_mesh(mask: np.ndarray, A: np.ndarray, smooth_vox: float = 1.0, step: int = 1):
    from skimage.measure import marching_cubes

    sl = ndi.find_objects(mask.astype(np.uint8))[0]
    sl = tuple(slice(max(0, s.start - 3), s.stop + 3) for s in sl)
    m = mask[sl].astype(np.float32)
    if smooth_vox:
        m = ndi.gaussian_filter(m, smooth_vox)
    verts, faces, _, _ = marching_cubes(m, 0.5, step_size=step)
    verts = verts + np.array([s.start for s in sl])
    verts_mm = verts @ A[:3, :3].T + A[:3, 3]
    # keep outward normals after a possible reflection in the affine
    if np.linalg.det(A[:3, :3]) < 0:
        faces = faces[:, ::-1]
    return verts_mm, faces


def write_stl(path: str | Path, verts: np.ndarray, faces: np.ndarray, name: str = "ct2us") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b"\0"))
        f.write(struct.pack("<I", len(faces)))
        data = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        data["n"], data["v"] = n, tri
        f.write(data.tobytes())
    return path


def read_stl(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        data = np.frombuffer(f.read(n * 50), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    tri = data["v"].reshape(-1, 3).astype(float)
    return tri, np.arange(len(tri)).reshape(-1, 3)
