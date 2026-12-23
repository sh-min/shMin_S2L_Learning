"""Object-frame inputs from packed HOT3D clips. No labels are used to build the inputs."""

from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np
from scipy.spatial import cKDTree

PATCHES = 128
SLOTS = 12
NORMAL_WEIGHT = 0.10
CONTEXT = 6 + 36 + 2 + 6 + 2  # wrench, padded ED, mu/cap, desired twist, phase + known


def surface_features(x, n):
    """Resolve nearby opposite faces using a soft normal penalty in the lookup metric."""
    return np.column_stack((x, n)) * np.array([1.0] * 3 + [NORMAL_WEIGHT] * 3)


def surface(path):
    return _surface(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=40)
def _surface(path, mtime_ns):
    with np.load(path, allow_pickle=False) as z:
        xyz, normal = z["object_xyz"], z["object_normal"]
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or len(xyz) < PATCHES
        or not np.isfinite(xyz).all()
        or normal.shape != xyz.shape
        or not np.allclose(np.linalg.norm(normal, axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError(f"Invalid surface {path}")
    origin = xyz.mean(0)
    radius = np.linalg.norm(xyz - origin, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError(f"Degenerate surface {path}")
    x = (xyz - origin) / radius
    # Deterministic farthest-point patch centers and local surface neighborhoods.
    features = surface_features(x, normal)
    indices = [int(np.argmax(np.linalg.norm(features, axis=1)))]
    sq = np.full(len(x), np.inf)
    for _ in range(PATCHES - 1):
        sq = np.minimum(sq, np.square(features - features[indices[-1]]).sum(1))
        indices.append(int(sq.argmax()))
    tree = cKDTree(features[indices])
    near = cKDTree(features).query(features[indices], k=16)[1]
    d, interp = tree.query(features, k=3)
    w = 1 / np.maximum(d, 1e-6)
    points = np.column_stack((x, normal))
    local = points[near].copy()
    local[:, :, :3] -= x[indices, None]
    inputs = dict(
        patches=points[indices], local=local, log_radius=np.array([np.log(radius)], np.float32)
    )
    return dict(
        xyz=xyz,
        normal=normal,
        tree=tree,
        origin=origin,
        radius=radius,
        points=points,
        features=features,
        interp=interp,
        weights=(w / w.sum(1, keepdims=True)).astype("f"),
        inputs=inputs,
        fingerprint=hashlib.sha256(xyz.tobytes() + normal.tobytes()).hexdigest(),
    )


@lru_cache(maxsize=4)
def load_clip(path, mtime_ns):
    with np.load(path, allow_pickle=False) as z:
        d = {
            k: z[k]
            for k in (
                "participant_id",
                "sequence_id",
                "timestamp_ns",
                "frame_id",
                "frame_index",
                "object_id",
                "object_uid",
                "hand_present",
                "offsets",
                "active_mask",
                "slot_id",
                "contact_xyz",
                "contact_normal",
                "T_world_from_object",
                "signature",
            )
        }
        if "joint_angle_rad" in z:
            for name in ("joint_angle_rad", "T_world_from_hinge", "link_id", "split"):
                d[name] = z[name]
    d["lookup"] = {
        (int(f), str(uid)): i for i, (f, uid) in enumerate(zip(d["frame_index"], d["object_uid"]))
    }
    return d


def clip(path):
    return load_clip(path, path.stat().st_mtime_ns)


def observation(root, key, *, surface_path=None):
    if len(key) == 3 and key[2] == "hinge":
        if surface_path is not None:
            raise ValueError("Choose surface paths per link")
        from .articulated import assemble

        return assemble(root, key[0], key[1])
    rel, row = key
    path = root / rel
    d = clip(path)
    if not 0 <= row < len(d["object_id"]):
        raise IndexError(f"Invalid object row {row} in {rel}")
    oid, uid = int(d["object_id"][row]), str(d["object_uid"][row])
    f = int(d["frame_index"][row])
    surf = surface(surface_path if surface_path is not None else root / "objects" / f"obj_{oid:06}.npz")
    sel = slice(*d["offsets"][row : row + 2])
    slot = d["slot_id"][sel]
    x = (d["contact_xyz"][sel] - surf["origin"]) / surf["radius"]
    n = d["contact_normal"][sel]
    active = d["active_mask"][row]
    if not np.array_equal(np.flatnonzero(active), np.unique(slot)):
        raise ValueError(f"Active mask disagrees with contact slots in {rel} row {row}")
    units = np.zeros((SLOTS, 8), np.float32)
    incidence = np.zeros((SLOTS, PATCHES), np.float32)
    features = surface_features(x, n)
    np.add.at(incidence, (slot, surf["tree"].query(features)[1]), 1)
    incidence /= incidence.sum(1, keepdims=True).clip(1)
    for u in np.flatnonzero(active):
        pts, ns = x[slot == u], n[slot == u]
        units[u] = np.r_[
            pts.mean(0),
            ns.mean(0),
            np.log1p(len(pts)),
            np.linalg.norm(pts - pts.mean(0), axis=1).mean(),
        ]
    history = np.zeros((SLOTS, 4), np.float32)
    for j in range(2):
        prev = f - j - 1
        r = d["lookup"].get((prev, uid))
        if r is not None:
            history[:, 2 * j] = d["active_mask"][r]
            history[:, 2 * j + 1] = np.repeat(d["hand_present"][prev], 6)
    inputs = dict(
        **surf["inputs"],
        units=units,
        active=active,
        incidence=incidence,
        history=history,
        context=np.zeros(CONTEXT, np.float32),
        profile=np.zeros(4, dtype=np.int64),
    )
    meta = dict(
        clip=rel,
        row=int(row),
        object_id=oid,
        object_uid=uid,
        frame=int(d["frame_id"][f]),
        sequence=str(d["sequence_id"]),
        participant=str(d["participant_id"]),
        timestamp_ns=int(d["timestamp_ns"][f]),
        signature=str(d["signature"]),
        surface=surf["fingerprint"],
    )
    if "link_id" in d:
        meta.update(scene="single_link", link=int(d["link_id"][row]), split=str(d["split"]))
    return dict(
        inputs=inputs,
        surf=surf,
        meta=meta,
        x=x,
        features=features,
        slot=slot,
        pose=d["T_world_from_object"][row],
    )


def split_paths(root, val_people, test_people=()):
    parts = {"train": [], "val": []}
    if test_people:
        parts["test"] = []
    sequences = {}
    for path in sorted(root.glob("train_*/clip-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            person, seq = str(z["participant_id"]), str(z["sequence_id"])
            protocol_split = str(z["split"]) if "joint_angle_rad" in z else None
        split = "test" if person in test_people else ("val" if person in val_people else "train")
        if protocol_split and protocol_split != split:
            raise ValueError("Use ARCTIC P1 with --val-people s05 --val-objects")
        if sequences.setdefault(seq, split) != split:
            raise ValueError(f"Sequence in both splits: {seq}")
        parts[split].append(str(path.relative_to(root)))
    return parts


def select_rows(d, val, val_objects, mode, stride, min_units):
    """Apply scene constraints before dropping objects outside the split."""
    if mode.startswith("arctic-"):
        if val_objects:
            raise ValueError("ARCTIC P1 uses a subject split. Provide --val-objects with no IDs.")
        from .articulated import select

        return select(d, mode, min_units, stride)
    if "link_id" in d and mode in {"all", "both", "single-per-object"}:
        raise ValueError("Use arctic-single, arctic-hinge or arctic-mixed for ARCTIC")
    mask = d["active_mask"]
    frame = d["frame_index"]
    keep = (mask.sum(1) >= min_units) & (d["frame_id"][frame] % stride == 0)
    both = mask[:, :6].any(1) & mask[:, 6:].any(1)
    if mode == "single":
        count = np.bincount(frame[mask.any(1)], minlength=len(d["frame_id"]))
        keep &= ~both & (count[frame] == 1)
    elif mode == "single-per-object":
        keep &= ~both
    elif mode == "both":
        keep &= both
    elif mode != "all":
        raise ValueError(f"Unknown contact mode {mode}")
    if val_objects:
        keep &= np.isin(d["object_id"], list(val_objects)) == val
    return np.flatnonzero(keep)


def shuffled(items, capacity, seed):
    """Shuffle a bounded window so a minibatch can include different demonstrations."""
    from itertools import islice

    rng = np.random.default_rng(seed)
    items = iter(items)
    pool = list(islice(items, capacity))
    for new in items:
        i = rng.integers(len(pool))
        yield pool[i]
        pool[i] = new
    rng.shuffle(pool)
    yield from pool


def example_keys(root, paths, val, val_objects, mode, stride, seed=None, min_units=1, per_clip=None):
    """Split before frame selection. Exclude person/object cross-split pairs."""
    rng = np.random.default_rng(seed)
    paths = list(paths)
    if seed is not None:
        rng.shuffle(paths)
    for rel in paths:
        d = clip(root / rel)
        rows = select_rows(d, val, val_objects, mode, stride, min_units)
        if seed is not None:
            rng.shuffle(rows)
        if mode == "arctic-mixed" and per_clip:
            on_both = d["active_mask"].reshape(-1, 2, SLOTS).any(2).all(1)[rows // 2]
            chosen = np.r_[np.flatnonzero(~on_both)[:per_clip], np.flatnonzero(on_both)[:per_clip]]
            rows = rows[np.sort(chosen)]
        else:
            rows = rows[:per_clip]
        for r in rows:
            if mode.startswith("arctic-") and not r % 2 and d["active_mask"][r : r + 2].any(1).all():
                yield rel, int(r), "hinge"
            else:
                yield rel, int(r)


def examples(root, *args, **kwargs):
    for item in example_keys(root, *args, **kwargs):
        yield observation(root, item)


def key(meta):
    if meta.get("scene") == "hinge":
        return meta["clip"], meta["row"], "hinge"
    return meta["clip"], meta["row"]
