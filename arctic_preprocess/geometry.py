"""ARCTIC raw sequences to two explicitly identified links in their canonical frames."""

from functools import lru_cache

import igl
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .mano import hands
from hot3d_preprocess.clips import modes, pack
from hot3d_preprocess.geometry import SIDES

PARTS = ("bottom", "top")
NAMES = (
    "box",
    "capsulemachine",
    "espressomachine",
    "ketchup",
    "laptop",
    "microwave",
    "mixer",
    "notebook",
    "phone",
    "scissors",
    "waffleiron",
)


def object_id(name, link):
    return 101 + 2 * NAMES.index(name) + link


def poses(params):
    """Two T_world_from_link per frame. Top rotates around minus local z through the origin."""
    if params.ndim != 2 or params.shape[1] != 7 or not np.isfinite(params).all():
        raise ValueError("Invalid ARCTIC pose")
    T = np.broadcast_to(np.eye(4), (len(params), 2, 4, 4)).copy()
    T[:, :, :3, 3] = params[:, None, 4:] / 1000.0
    base = Rotation.from_rotvec(params[:, 1:4]).as_matrix()
    T[:, 0, :3, :3] = base
    T[:, 1, :3, :3] = (
        base @ Rotation.from_rotvec(params[:, :1] * np.array([[0.0, 0.0, -1.0]])).as_matrix()
    )
    return T


def mesh(path):
    v, f = igl.read_triangle_mesh(str(path))
    m = trimesh.Trimesh(vertices=v / 1000.0, faces=f, process=True)
    m.update_faces(m.nondegenerate_faces() & m.unique_faces())
    m.remove_unreferenced_vertices()
    # Merge UV seams before orienting connected patches. Choose the sign
    # matching the majority of each original patch, retaining open components.
    if not m.is_winding_consistent:
        original = m.face_normals.copy()
        faces, components = igl.bfs_orient(np.asarray(m.faces, dtype=np.int64))
        m.faces = faces
        agreement = (m.face_normals * original).sum(1)
        flip = np.bincount(components, weights=agreement)[components] < 0
        faces[flip] = faces[flip, ::-1]
        m.faces = faces
    if m.volume < 0:
        m.invert()
    if (
        not 0.01 < m.extents.max() < 1
        or m.volume <= 0
        or not np.allclose(np.linalg.norm(m.face_normals, axis=1), 1.0, atol=1.0e-5)
    ):
        raise ValueError(f"Review mesh orientation or units {path}")
    return m


@lru_cache(maxsize=4)
def surface(path):
    m = mesh(path)
    v = np.ascontiguousarray(m.vertices, dtype=np.float64)
    f = np.ascontiguousarray(m.faces, dtype=np.int64)
    tree = igl.AABB()
    tree.init(v, f)
    return tree, v, f, np.asarray(m.face_normals), np.asarray(m.bounds)


def matches(path, T, xyz, normals, link, radius, max_dot):
    tree, v, f, normal, bounds = surface(path)
    R = T[:, :3, :3]
    hand = (xyz - T[:, None, None, :3, 3]) @ R[:, None]
    near = np.all((hand >= bounds[0] - radius) & (hand <= bounds[1] + radius), axis=-1)
    frame, side, vid = np.nonzero(near)
    if not len(vid):
        return None
    p = hand[frame, side, vid]
    d2, tri, closest = tree.squared_distance(v, f, p)
    if not np.isfinite(d2).all() or np.any(tri < 0):
        raise ValueError("Invalid projection")
    h = np.einsum("bi,bij->bj", normals[frame, side, vid], R[frame])
    n = normal[tri]
    dot = (n * h).sum(1)
    valid = (d2 <= radius**2) & (dot <= max_dot) & (np.linalg.norm(h, axis=1) > 0.99)
    if not np.any(valid):
        return None
    return dict(
        row=2 * frame[valid] + link,
        hand_id=side[valid],
        vertex_id=vid[valid],
        contact_xyz=closest[valid],
        contact_normal=n[valid],
        hand_xyz=p[valid],
        hand_normal=h[valid],
        distance_m=np.sqrt(np.maximum(d2[valid], 0.0)),
        normal_dot=dot[valid],
    )


def unique_matches(groups, min_vertices):
    """Keep at most one link per hand vertex. Separate contacts of one finger may span links."""
    if not groups:
        return None
    data = {k: np.concatenate([g[k] for g in groups]) for k in groups[0]}
    row, side, vid = (data[k] for k in ("row", "hand_id", "vertex_id"))
    key = (row // 2 * 2 + side) * 778 + vid
    order = np.lexsort((row, data["distance_m"], key))
    idx = order[np.r_[True, np.diff(key[order]) != 0]]
    hand = 2 * row[idx] + side[idx]
    idx = idx[np.bincount(hand)[hand] >= min_vertices]
    return {k: v[idx] for k, v in data.items()}


def process(root, sequence, cfg, signature):
    data = root / "arctic_data/data"
    name = sequence.split("/")[1].split("_")[0]
    folder = data / "meta/object_vtemplates" / name
    # Trusted, locally installed official ARCTIC records.
    params = np.load(data / "raw_seqs" / (sequence + ".mano.npy"), allow_pickle=True).item()
    obj = np.load(data / "raw_seqs" / (sequence + ".object.npy"), allow_pickle=False)
    n = len(obj)
    T = poses(obj)
    fitting = np.stack([params[s]["fitting_err"] for s in SIDES], 1)
    if fitting.shape != (n, 2) or not np.isfinite(fitting).all():
        raise ValueError(f"Invalid hand record {sequence}")
    groups = []
    for start in range(0, n, 64):
        frames = np.arange(start, min(start + 64, n))
        xyz, normals, units = hands(params, root / "body_models/mano", frames)
        raw = [
            matches(
                folder / (part + ".obj"),
                T[frames, link],
                xyz,
                normals,
                link,
                cfg["distance_mm"] * 0.001,
                cfg["max_dot"],
            )
            for link, part in enumerate(PARTS)
        ]
        group = unique_matches([g for g in raw if g is not None], cfg["min_vertices"])
        if group is not None and len(group["row"]):
            group["row"] += 2 * start
            groups.append(group)
    if not np.array_equal(units[0], units[1]):
        raise ValueError("Left/right anatomy labels differ")
    packed = pack(groups, 2 * n, units[0])
    frames = np.arange(n)
    ids = np.tile([object_id(name, j) for j in (0, 1)], n)
    links = np.tile([0, 1], n)
    idx = np.repeat(frames, 2)
    # The one-link pilot wrench acts at the link surface centroid. Retain
    # both original hinge transforms for later multi-link balance tests.
    centers = np.array([cfg["links"][name + "." + k]["surface_center_m"] for k in PARTS])
    centering = centers[np.repeat(links, np.diff(packed["offsets"]))]
    for key in ("contact_xyz", "hand_xyz"):
        packed[key] -= centering
    X = T.copy()
    X[:, :, :3, 3] += np.einsum("blij,lj->bli", T[:, :, :3, :3], centers)
    packed.update(
        participant_id=sequence.split("/")[0],
        sequence_id=sequence,
        signature=signature,
        frame_id=frames,
        frame_index=idx,
        object_id=ids,
        link_id=links,
        object_uid=np.tile([name + "." + part for part in PARTS], n),
        timestamp_ns=np.rint(frames * 1.0e9 / 30).astype(np.int64),
        hand_present=np.ones((n, 2), bool),
        fitting_error=fitting.astype("f"),
        T_world_from_object=X.reshape(2 * n, 4, 4),
        T_world_from_hinge=T[:, 0],
        joint_angle_rad=obj[:, 0],
        frame_mode=modes(idx, packed["active_mask"], n),
    )
    return packed
