"""HOT3D-Clips geometry in metres. No MANO assets or rendering required."""
from functools import lru_cache

import igl
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation
import trimesh

SIDES = ("left", "right")
UNITS = ("thumb", "index", "middle", "ring", "little", "palm")


def transforms(poses):
    """Stack T_world_from_local. HOT3D stores scalar-first quaternions."""
    out = np.tile(np.eye(4), (len(poses), 1, 1))
    if poses:
        q = np.array([p["quaternion_wxyz"] for p in poses])
        out[:, :3, :3] = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        out[:, :3, 3] = [p["translation_xyz"] for p in poses]
    if not np.isfinite(out).all():
        raise ValueError("Non-finite pose")
    return out


def unit_ids(weights):
    # Combine all skinning weights belonging to one anatomical region.
    fingers = weights[:, 2:].reshape(-1, 5, 3).sum(axis=2)
    palm = weights[:, :2].sum(axis=1)
    return np.column_stack((fingers, palm)).argmax(axis=1).astype(np.uint8)


def skin(shape, poses, right):
    """Batched UmeTrack FK and linear blend skinning in world coordinates.

    Convention reference: facebookresearch/hand_tracking_toolkit,
    hand_models/umetrack_hand_model.py and umetrack_skinning.py.
    """
    wrist = transforms([p["T_world_from_wrist"] for p in poses])
    if right:
        wrist[:, :3, 0] *= -1
    axes = np.asarray(shape["joint_rotation_axes"])[:20]
    centers = np.asarray(shape["joint_rest_positions"])[:20] * 0.001
    angles = np.array([p["joint_angles"][:20] for p in poses])
    rotvecs = angles[:, :, None] * axes
    rot = Rotation.from_rotvec(rotvecs.reshape(-1, 3)).as_matrix()
    rot = rot.reshape(len(poses), 20, 3, 3)
    local = np.tile(np.eye(4), (len(poses), 20, 1, 1))
    local[:, :, :3, :3] = rot
    local[:, :, :3, 3] = centers - (rot @ centers[..., None])[..., 0]

    # Two wrist frames, then three skinning transforms per four-DoF finger.
    bones = [wrist, wrist]
    for start in range(0, 20, 4):
        t = wrist @ local[:, start]
        for j in range(start + 1, start + 4):
            t = t @ local[:, j]
            bones.append(t)
    bones = np.stack(bones, axis=1)
    xyz = np.asarray(shape["mesh_vertices"]) * 0.001
    homogeneous = np.column_stack((xyz, np.ones(len(xyz))))
    weights = np.asarray(shape["dense_bone_weights"])
    weighted = weights[:, :, None] * homogeneous[:, None, :]
    # Combine bone and homogeneous dimensions for one matrix multiply.
    matrices = bones[:, :, :3, :].transpose(1, 3, 0, 2).reshape(68, -1)
    vertices = (weighted.reshape(-1, 68) @ matrices).reshape(len(xyz), -1, 3)
    vertices = np.ascontiguousarray(vertices.transpose(1, 0, 2))
    if not np.isfinite(vertices).all():
        raise ValueError("Non-finite hand vertices")
    return vertices


def vertex_normals(vertices, triangles, right):
    """Area-weighted hand normals. Mirroring reverses the winding."""
    a, b, c = triangles.T
    face = np.cross(vertices[:, b] - vertices[:, a], vertices[:, c] - vertices[:, a])
    rows = triangles.ravel()
    cols = np.repeat(np.arange(len(triangles)), 3)
    incidence = csr_matrix((np.ones(len(rows)), (rows, cols)),
                           shape=(vertices.shape[1], len(triangles)))
    normals = incidence @ face.transpose(1, 0, 2).reshape(len(triangles), -1)
    normals = normals.reshape(vertices.shape[1], -1, 3).transpose(1, 0, 2)
    if right:
        normals *= -1
    return normals / np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-15)


def hands_world(shape, hands):
    weights = np.asarray(shape["dense_bone_weights"])
    if weights.shape[1] != 17 or not np.allclose(weights.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Unexpected UmeTrack bone weights")
    triangles = np.asarray(shape["mesh_triangles"], dtype=np.int64)
    vertices = np.zeros((len(hands), 2, len(weights), 3))
    normals = np.zeros_like(vertices)
    present = np.zeros((len(hands), 2), dtype=bool)
    for side, key in enumerate(SIDES):
        poses = [(h.get(key) or {}).get("umetrack_pose") for h in hands]
        present[:, side] = [bool(p) for p in poses]
        valid = present[:, side]
        if valid.any():
            v = skin(shape, [p for p in poses if p], right=bool(side))
            vertices[valid, side] = v
            normals[valid, side] = vertex_normals(v, triangles, right=bool(side))
    return vertices, normals, present, unit_ids(weights)


def load_mesh(path):
    # Apply the GLB scene graph (including its scale) exactly once.
    m = trimesh.load(path, force="mesh", process=False, skip_materials=True)
    m.update_faces(m.nondegenerate_faces())
    if not 0.01 < m.extents.max() < 1.0 or not m.is_winding_consistent or m.volume <= 0:
        raise ValueError(f"Check mesh scale or winding: {path}")
    return m


@lru_cache(maxsize=12)
def surface(path):
    m = load_mesh(path)
    v = np.ascontiguousarray(m.vertices, dtype=np.float64)
    f = np.ascontiguousarray(m.faces, dtype=np.int64)
    tree = igl.AABB()
    tree.init(v, f)
    return tree, v, f, np.asarray(m.face_normals), np.asarray(m.bounds)


def project(path, poses, xyz, normals, present, distance, max_dot, min_vertices):
    """One batch per object. Return row, hand, vertex, surface point and metrics."""
    tree, v, f, face_normals, bounds = surface(path)
    rot, trans = poses[:, :3, :3], poses[:, :3, 3]
    # Row vectors: (p_world - t) @ R. Cull outside the expanded object bounds.
    local = (xyz - trans[:, None, None, :]) @ rot[:, None]
    inside = ((local >= bounds[0] - distance) & (local <= bounds[1] + distance)).all(-1)
    row, side, vertex = np.nonzero(inside & present[:, :, None])
    if not len(row):
        return None
    hand_p = local[row, side, vertex]
    d2, tri, closest = tree.squared_distance(v, f, hand_p)
    if np.any(tri < 0) or not np.isfinite(d2).all():
        raise ValueError(f"Invalid surface projection: {path}")
    obj_n = face_normals[tri]
    hand_n = np.einsum("ni,nij->nj", normals[row, side, vertex], rot[row])
    dot = np.einsum("ij,ij->i", obj_n, hand_n)
    keep = (d2 <= distance**2) & (dot <= max_dot) & (np.linalg.norm(hand_n, axis=1) > 0.99)
    # Suppress isolated hits independently for each (object row, hand).
    group = row * 2 + side
    count = np.bincount(group[keep], minlength=len(poses) * 2)
    keep &= count[group] >= min_vertices
    if not keep.any():
        return None
    return dict(row=row[keep], hand_id=side[keep], vertex_id=vertex[keep],
                contact_xyz=closest[keep], contact_normal=obj_n[keep],
                hand_xyz=hand_p[keep], hand_normal=hand_n[keep],
                distance_m=np.sqrt(d2[keep]), normal_dot=dot[keep])
