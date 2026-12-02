"""Segmentation of the vascular phantom in the CBCT.

The CBCT is not in HU: two intensity classes matter, background (air/water,
~100-700) and phantom/support material (~4000-6500). The vessel lumen is dark and
OPEN at the branch ends, so plain hole filling fails. Instead each dark voxel gets
an *enclosure* score: the fraction of 26 directions in which a ray meets material
within `max_ray_mm`. Inside a tube almost every direction hits the wall (only the
ones along the axis escape); outside the phantom, or between the posts of the
platform, many directions escape. Lumen = dark voxels with high enclosure, largest
connected component. Wall = material within `wall_mm` of the lumen. Other = the
remaining material (posts, platform, pins).
"""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy import ndimage as ndi


def material_threshold(v: np.ndarray) -> float:
    """Otsu threshold on log-intensities of the voxels clearly above the background
    (> 4x the median, i.e. the noise tail of air/water + the material class)."""
    from skimage.filters import threshold_otsu

    bg = float(np.median(v))
    x = v[v > 4 * bg]
    x = x[x < np.percentile(x, 99.9)]
    return float(np.exp(threshold_otsu(np.log(np.maximum(x, 1.0)))))


def _directions() -> np.ndarray:
    d = np.array([p for p in product((-1, 0, 1), repeat=3) if any(p)], float)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def enclosure(material: np.ndarray, region: np.ndarray, vox_mm: float, max_ray_mm: float) -> np.ndarray:
    """Fraction of 26 directions in which a ray from each voxel of `region` hits material.
    Rays are sampled every voxel up to 4 mm, then every ~2.5 mm against a 1-voxel dilated
    material mask (so that thin walls cannot be stepped over)."""
    dirs = _directions()
    near_steps = np.arange(1, int(np.ceil(4.0 / vox_mm)) + 1)
    far_steps = np.round(np.arange(4.0 + 2.5, max_ray_mm + 1e-6, 2.5) / vox_mm).astype(int)
    mat_far = ndi.binary_dilation(material, iterations=1)
    hits = np.zeros(material.shape, np.uint8)
    for d in dirs:
        hit = np.zeros(material.shape, bool)
        for steps, m in ((near_steps, material), (far_steps, mat_far)):
            for s in steps:
                off = np.round(d * s).astype(int)
                src = tuple(slice(max(0, o), material.shape[k] + min(0, o)) for k, o in enumerate(off))
                dst = tuple(slice(max(0, -o), material.shape[k] + min(0, -o)) for k, o in enumerate(off))
                hit[dst] |= m[src]
        hits += (hit & region).astype(np.uint8)
    return hits / len(dirs)


def _largest(mask: np.ndarray, keep_frac: float = 0.0) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sz = ndi.sum(mask, lab, range(1, n + 1))
    keep = np.where(sz >= max(sz.max() * keep_frac, 1))[0] + 1 if keep_frac > 0 else [int(np.argmax(sz)) + 1]
    return np.isin(lab, keep)


def segment(v: np.ndarray, vox_mm: float, *, threshold: float | None = None, max_ray_mm: float = 30.0,
            min_enclosure: float = 0.8, wall_mm: float = 5.0, smooth_vox: float = 0.7) -> dict:
    vs = ndi.gaussian_filter(v, smooth_vox) if smooth_vox else v
    thr = threshold or material_threshold(vs)
    material = _largest(vs > thr, keep_frac=0.02)
    # work inside the bounding box of the phantom (+ margin) for speed
    sl = ndi.find_objects(material.astype(np.uint8))[0]
    m = int(np.ceil(max_ray_mm / vox_mm)) + 2
    sl = tuple(slice(max(0, s.start - m), min(v.shape[k], s.stop + m)) for k, s in enumerate(sl))
    mat = material[sl]
    near = ndi.binary_dilation(mat, iterations=int(np.ceil(max_ray_mm / vox_mm))) & ~mat
    enc = enclosure(mat, near, vox_mm, max_ray_mm)
    cand = (enc >= min_enclosure) & ~mat
    cand = ndi.binary_opening(cand, iterations=1) if vox_mm > 1.0 else ndi.binary_opening(cand, structure=ndi.generate_binary_structure(3, 1))
    lumen_c = _largest(cand, keep_frac=0.01)
    lumen_c = ndi.binary_closing(lumen_c, iterations=1) & ~mat
    wall_c = mat & ndi.binary_dilation(lumen_c, iterations=max(1, int(round(wall_mm / vox_mm))))
    lumen, wall = np.zeros_like(material), np.zeros_like(material)
    enc_full = np.zeros(v.shape, np.float32)
    lumen[sl], wall[sl], enc_full[sl] = lumen_c, wall_c, enc
    other = material & ~wall
    return {"threshold": thr, "material": material, "lumen": lumen, "wall": wall, "other": other, "enclosure": enc_full,
            "stats": {"threshold": thr, "voxel_mm": vox_mm,
                      "lumen_ml": float(lumen.sum() * vox_mm ** 3 / 1000), "wall_ml": float(wall.sum() * vox_mm ** 3 / 1000),
                      "other_ml": float(other.sum() * vox_mm ** 3 / 1000),
                      "lumen_components": int(ndi.label(lumen)[1])}}
