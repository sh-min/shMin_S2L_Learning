"""ARCTIC MANO reconstruction with the official non-flat, no-PCA convention."""

from functools import lru_cache
import pickle

import numpy as np
from scipy.sparse import csc_matrix
from scipy.spatial.transform import Rotation

from hot3d_preprocess.geometry import SIDES, vertex_normals


class _LegacyArray:
    """Read plain numeric fields of MANO v1.2 without importing legacy Chumpy."""


class _ModelReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("chumpy.ch", "Ch"), ("chumpy.reordering", "Select")}:
            return _LegacyArray
        if module in {"scipy.sparse.csc", "scipy.sparse._csc"} and name == "csc_matrix":
            return csc_matrix
        if (module, name) in {
            ("numpy", "dtype"),
            ("numpy", "ndarray"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("__builtin__", "set"),
            ("builtins", "set"),
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected MANO field {module}.{name}")


def units(weights):
    # MANO joint 0 is the wrist. Remaining chains run index, middle, little,
    # ring, thumb. Sum all three bone weights before assigning each vertex.
    mass = np.column_stack((weights[:, 1:].reshape(-1, 5, 3).sum(2)[:, [4, 0, 1, 3, 2]], weights[:, 0]))
    ids = mass.argmax(1).astype(np.uint8)
    if not np.array_equal(ids[[745, 317, 444, 556, 673]], np.arange(5)):
        raise ValueError("Unexpected MANO finger layout")
    return ids


@lru_cache(maxsize=2)
def model(path):
    with path.open("rb") as stream:
        d = _ModelReader(stream, encoding="latin1").load()
    shapes = d["shapedirs"]
    if isinstance(shapes, _LegacyArray):
        shapes = np.take(shapes.a.x, shapes.idxs).reshape(shapes.preferred_shape)
    d["shapedirs"] = np.asarray(shapes)
    if (
        d["shapedirs"].shape != (778, 3, 10)
        or d["weights"].shape != (778, 16)
        or d["posedirs"].shape != (778, 3, 135)
        or not np.allclose(d["weights"].sum(1), 1, atol=1.0e-5)
    ):
        raise ValueError("Unsupported MANO model")
    d["unit_ids"] = units(d["weights"])
    return d


def reconstruct(params, d, frames):
    """Linear blend skinning in the MoCap world frame. Global translation is in metres."""
    beta = np.asarray(params["shape"], dtype=np.float64).reshape(-1, 10)
    if len(beta) > 1 and not np.allclose(beta, beta[0]):
        raise ValueError("Expected a constant subject-specific hand shape")
    template = d["v_template"] + d["shapedirs"] @ beta[0]
    rest = d["J_regressor"] @ template
    parents = d["kintree_table"][0].astype(int)
    root = params["rot"][frames]
    pose = params["pose"][frames] + d["hands_mean"]
    rot = (
        Rotation.from_rotvec(np.column_stack((root, pose)).reshape(-1, 3))
        .as_matrix()
        .reshape(-1, 16, 3, 3)
    )
    feature = (rot[:, 1:] - np.eye(3)).reshape(len(root), 135)
    xyz = template + (feature @ d["posedirs"].reshape(-1, 135).T).reshape(-1, 778, 3)
    R = rot.copy()
    pos = np.broadcast_to(rest, (len(rot), 16, 3)).copy()
    for i, p in enumerate(parents[1:], 1):
        if p >= i:
            raise ValueError("Joint order must be parent-first")
        pos[:, i] = pos[:, p] + R[:, p] @ (rest[i] - rest[p])
        R[:, i] = R[:, p] @ rot[:, i]
    t = pos - np.einsum("bjik,jk->bji", R, rest)
    motion = np.concatenate((R, t[..., None]), axis=-1)
    blend = d["weights"] @ motion.reshape(len(rot), 16, 12)
    blend = blend.reshape(len(rot), 778, 3, 4)
    verts = (
        np.einsum("bvik,bvk->bvi", blend[..., :3], xyz) + blend[..., 3] + params["trans"][frames, None]
    )
    if not np.isfinite(verts).all():
        raise ValueError("Non-finite hand mesh")
    return verts


def hands(params, model_dir, frames):
    xyz = []
    normals = []
    ids = []
    for side in SIDES:
        d = model(model_dir / f"MANO_{side.upper()}.pkl")
        v = reconstruct(params[side], d, frames)
        # Each MANO hand has its own properly oriented triangle list.
        n = vertex_normals(v, d["f"].astype(int), right=False)
        xyz.append(v)
        normals.append(n)
        ids.append(d["unit_ids"])
    return np.stack(xyz, 1), np.stack(normals, 1), np.stack(ids)
