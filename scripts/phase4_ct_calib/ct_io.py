"""CT loading / resampling / saving helpers (NIfTI, voxel <-> mm)."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


def load(path: str | Path, factor: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Volume (float32) and its 4x4 voxel->mm affine. `factor` > 1 block-averages the volume."""
    img = nib.load(str(path))
    a = np.asarray(img.dataobj, dtype=np.float32)
    A = img.affine.copy()
    if factor > 1:
        s = [d // factor * factor for d in a.shape]
        a = a[: s[0], : s[1], : s[2]]
        a = a.reshape(s[0] // factor, factor, s[1] // factor, factor, s[2] // factor, factor).mean(axis=(1, 3, 5))
        S = np.diag([factor, factor, factor, 1.0])
        S[:3, 3] = (factor - 1) / 2.0
        A = A @ S
    return a, A


def spacing(A: np.ndarray) -> np.ndarray:
    return np.linalg.norm(A[:3, :3], axis=0)


def vox2mm(A: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    ijk = np.atleast_2d(ijk).astype(float)
    return ijk @ A[:3, :3].T + A[:3, 3]


def mm2vox(A: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    xyz = np.atleast_2d(xyz).astype(float)
    return (xyz - A[:3, 3]) @ np.linalg.inv(A[:3, :3]).T


def save_mask(path: str | Path, mask: np.ndarray, A: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), A), str(path))
    return path


def load_mask(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(str(path))
    return np.asarray(img.dataobj) > 0, img.affine.copy()
