"""Generate local parallel pinch sites from observed mesh geometry, without labels."""

from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
import igl
import fcl
from scipy.spatial import cKDTree
from hot3d_preprocess.geometry import load_mesh
from arctic_preprocess.geometry import mesh, NAMES, PARTS
from arctic_preprocess.cli import DEFAULT
from .native import ROOT

from .profile import ACTIVE as DEST, NATIVE

PARAM = dict(
    rolls=16,
    min_width=0.0035,
    preopen=0.006,
    approach=0.050,
    clearance=0.00035,
    pad_compression=0.001,
    cosine=0.94,
    version=1,
)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def native():
    with np.load(NATIVE, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["settings"] = json.loads(str(data["settings"]))
    data["digest"] = file_hash(NATIVE)
    return data


@lru_cache(maxsize=3)
def object_model(oid):
    if oid >= 101:
        j, part = divmod(oid - 101, 2)
        source = DEFAULT / "arctic_data/data/meta/object_vtemplates" / NAMES[j] / (PARTS[part] + ".obj")
        obj = mesh(source)
        obj.apply_translation(-obj.centroid)
    else:
        source = ROOT / "datasets/hot3d/object_models" / f"obj_{oid:06d}.glb"
        obj = load_mesh(source)
    return obj, file_hash(source)


def surface(oid):
    data = "arctic" if oid >= 101 else "hot3d"
    path = ROOT / "processed" / data / "objects" / f"obj_{oid:06d}.npz"
    with np.load(path, allow_pickle=False) as s:
        x, n = s["object_xyz"], s["object_normal"]
        return x.astype(float), n.astype(float), sha256(x.tobytes() + n.tobytes()).hexdigest()


@lru_cache(maxsize=3)
def obstacle(oid):
    m, _ = object_model(oid)
    return bvh(m)


def bvh(m):
    shape = fcl.BVHModel()
    shape.beginModel(len(m.faces), len(m.vertices))
    shape.addSubModel(np.ascontiguousarray(m.vertices), np.ascontiguousarray(m.faces, dtype=np.int32))
    shape.endModel()
    return fcl.CollisionObject(shape)


@lru_cache(maxsize=512)
def sweep(index, target):
    """A conservative union of boxes for the sampled closing branch and 50 mm approach.

    The TCP stays fixed during closing. Only the inside pad surface on the
    intended link can indent. No pad exception applies to the other link.
    """
    d = native()
    stop = int(np.searchsorted(d["aperture"], d["aperture"][index] + PARAM["preopen"]))
    if stop >= len(d["boxes"]):
        raise ValueError("Insufficient preopening")
    pad = np.char.endswith(d["names"], "_pad")
    raw = d["boxes"][index : stop + 1]
    closed = np.stack((raw[:, :, 0].min(0), raw[:, :, 1].max(0)), axis=1)
    early = raw[-1].copy()
    early[:, 0, 2] -= PARAM["approach"]
    for box in (closed, early):
        box[:, 0] -= PARAM["clearance"]
        box[:, 1] += PARAM["clearance"]
    if target:
        pos = pad & (closed[:, 0, 1] > 0)
        neg = pad & (closed[:, 1, 1] < 0)
        closed[pos, 0, 1] = raw[:, pos, 0, 1].min(0) + PARAM["pad_compression"]
        closed[neg, 1, 1] = raw[:, neg, 1, 1].max(0) - PARAM["pad_compression"]
    # Merge the two co-linear pad halves of each jaw.
    regions = []
    for boxes in (closed, early):
        for side in ("left_pad", "right_pad"):
            pair = boxes[d["names"] == side]
            regions.append([pair[:, 0].min(0), pair[:, 1].max(0)])
        regions.extend(boxes[~pad])
    regions = np.array(regions)
    size = regions[:, 1] - regions[:, 0]
    if np.any(size <= 0):
        raise ValueError("Nonpositive collision box")
    objects = [fcl.CollisionObject(fcl.Box(*v)) for v in size]
    return regions.mean(1), size / 2, objects


REQUEST = fcl.CollisionRequest(num_max_contacts=1, enable_contact=False)


def clear(body, center, R, index, target):
    offsets, _, boxes = sweep(index, target)
    points = offsets @ R.T + center
    for point, box in zip(points, boxes):
        box.setTransform(fcl.Transform(R, point))
        if fcl.collide(body, box, REQUEST, fcl.CollisionResult()):
            return False
    return True


def unit(x):
    return x / np.maximum(1.0e-10, np.linalg.norm(x, axis=-1, keepdims=True))


def rays(m, xyz, n, tilts=(), principal=False):
    v = np.ascontiguousarray(m.vertices, dtype=np.float64)
    f = np.ascontiguousarray(m.faces, dtype=np.int64)
    tree = igl.AABB()
    tree.init(v, f)
    # Evaluate both the face normal and a smoothed estimate to reduce sensitivity
    # to scanning noise. Ray intersections supply actual triangle positions.
    near = cKDTree(xyz).query(xyz, k=12)[1]
    similar = (n[near] * n[:, None]).sum(-1) > 0.75
    avg = unit((n[near] * similar[:, :, None]).sum(1))
    directions = [-unit(n), -avg]
    if principal:
        # On a scanned panel the global thickness axis is often more stable
        # than the normal of a single triangle. Keep both normal tests.
        axis = np.linalg.eigh(np.asarray(m.moment_inertia))[1][:,-1]
        directions.append(np.where((n @ axis)[:,None] >= 0., -axis, axis))
    if tilts:
        ortho = unit(np.cross(avg, np.eye(3)[np.abs(avg).argmin(1)]))
        other = np.cross(avg, ortho)
        for angle in tilts:
            phi = np.deg2rad(angle)
            for theta in np.arange(8) * (np.pi / 4):
                directions.append(
                    -avg * np.cos(phi) + (ortho * np.cos(theta) + other * np.sin(theta)) * np.sin(phi)
                )
    dirs = np.vstack(directions)
    start = np.tile(xyz, (len(directions), 1))
    eps = 1.0e-5
    hits = tree.intersect_ray(v, f, start + eps * dirs, dirs)
    choices = [[] for _ in xyz]
    native_data = native()
    widths = native_data["aperture"]
    cap = min(widths[-1], native_data["settings"]["manufacturer_stroke_m"]) - PARAM["preopen"]
    for j, row in enumerate(hits):
        i = j % len(xyz)
        for tri, t, u, w in row:
            if t + eps < PARAM["min_width"] or t + eps > cap:
                continue
            end = np.array([1 - u - w, u, w]) @ v[f[tri]]
            a = xyz[i] - end
            length = np.linalg.norm(a)
            if not PARAM["min_width"] <= length <= cap:
                continue
            axis = a / length
            align = min(axis @ n[i], -axis @ m.face_normals[tri])
            if align < PARAM["cosine"]:
                continue
            k = int(np.argmin(abs(widths - length)))
            if abs(widths[k] - length) > 0.00028 or widths[k] + PARAM["preopen"] > widths[-1]:
                continue
            choices[i].append((align, end, tri, k))
    return choices


def orientations(y, center, centroid, rolls):
    z = centroid - center
    z = z - y * (y @ z)
    if np.linalg.norm(z) < 1.0e-6:
        z = np.cross(y, np.eye(3)[np.argmin(abs(y))])
    z = unit(z)
    x = np.cross(y, z)
    # Cover the circle before filling intermediate angles.
    for j in range(rolls):
        angle = 2 * np.pi * ((j * 5) % rolls) / rolls
        zz = z * np.cos(angle) + x * np.sin(angle)
        yield np.column_stack((np.cross(y, zz), y, zz))


def candidates(oid, limit, extra_rotations, *, tilts=(), rolls=None, skip=()):
    m, signature = object_model(oid)
    body = obstacle(oid)
    xyz, normal, digest = surface(oid)
    return candidates_for(oid, m, signature, body, xyz, normal, digest, limit, extra_rotations,
                          tilts=tilts, rolls=rolls, skip=skip)


def candidates_for(oid, m, signature, body, xyz, normal, digest, limit, extra_rotations,
                   *, tilts=(), rolls=None, skip=(), principal=False):
    """Use the same pad geometry and collision checks with a supplied object mesh."""
    options = rays(m, xyz, normal, tilts, principal)
    d = native()
    centroid = m.centroid
    rows = []
    touched = set()
    # Randomized but deterministic coverage; reject identical directions.
    for i in np.random.default_rng(oid).permutation(len(xyz)):
        if i in skip:
            continue
        if limit and len(touched) >= limit:
            break
        known = []
        for align, end, tri, k in sorted(options[i], key=lambda r: -r[0]):
            if any(np.linalg.norm(v - end) < 0.0001 for v in known):
                continue
            known.append(end)
            x = xyz[i]
            center = (x + end) / 2
            y = unit(x - end)
            accepted = 0
            for R in orientations(y, center, centroid, rolls or PARAM["rolls"]):
                pad = d["pad_normals"][k] @ R.T
                normals = np.stack((normal[i], m.face_normals[tri]))
                if np.min((normals * pad).sum(1)) < PARAM["cosine"]:
                    continue
                if not clear(body, center, R, k, True):
                    continue
                rows.append((i, tri, k, np.stack((x, end)), normals, R, align))
                touched.add(i)
                accepted += 1
                if accepted >= 1 + extra_rotations:
                    break
            if accepted:
                break

    def col(i, shape, dtype):
        return np.asarray([r[i] for r in rows], dtype=dtype).reshape(-1, *shape)

    data = dict(
        oid=oid,
        points=col(0, (), int),
        tri=col(1, (), int),
        index=col(2, (), int),
        xyz=col(3, (2, 3), float),
        normal=col(4, (2, 3), float),
        rotation=col(5, (3, 3), float),
        align=col(6, (), float),
        mesh=signature,
        surface=digest,
        params=json.dumps(PARAM, sort_keys=True),
        native=d["digest"],
        limit=limit,
        extra_rotations=extra_rotations,
    )
    return data, dict(paired=sum(bool(v) for v in options), anchors=len(touched), poses=len(rows))
