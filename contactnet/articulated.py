"""ARCTIC base and moving link in a common metric frame with distinct local tokens."""

import hashlib

import numpy as np

from .data import SLOTS, PATCHES, surface_features


def select(d, mode, min_units, stride):
    """Return a single row for each eligible frame, regardless of how many links are active."""
    slots = d["active_mask"]
    if "joint_angle_rad" not in d or len(slots) != 2 * len(d["frame_id"]):
        raise ValueError("ARCTIC conversion required")
    if not np.array_equal(d["link_id"].reshape(-1, 2), np.broadcast_to([0, 1], (len(slots) // 2, 2))):
        raise ValueError("Expected bottom/top row pairs")
    active = slots.reshape(-1, 2, SLOTS)
    occupied = active.any(-1)
    both = active[:, :, :6].any((1, 2)) & active[:, :, 6:].any((1, 2))
    shared = (occupied.sum(1) == 1) & both
    hinged = occupied.all(1) & both
    if mode == "arctic-single":
        keep = shared
    elif mode == "arctic-hinge":
        keep = hinged
    elif mode == "arctic-mixed":
        keep = shared | hinged
    else:
        raise ValueError(mode)
    keep &= (active.sum((1, 2)) >= min_units) & (d["frame_id"] % stride == 0)
    pos = np.flatnonzero(keep)
    # For two-link observations choose the bottom row as the scene key.
    return 2 * pos + (~occupied[pos, 0]).astype(int)


def assemble(root, rel, row):
    from .data import clip, observation

    d = clip(root / rel)
    if row % 2 or "joint_angle_rad" not in d or not d["active_mask"][row : row + 2].any(1).all():
        raise ValueError("Hinge scenes require two contacted links and the bottom row")
    local = [observation(root, (rel, row + j)) for j in range(2)]
    f = int(d["frame_index"][row])
    T = d["T_world_from_hinge"][f]
    angle = float(d["joint_angle_rad"][f])
    links = np.linalg.inv(T)[None] @ d["T_world_from_object"][row : row + 2]
    # Origin at halfway point of the two canonical surface centroids. A force
    # applied equally at both centroids has zero net moment about this origin.
    mid = links[:, :3, 3].mean(0)
    links[:, :3, 3] -= mid
    pose = T.copy()
    pose[:3, 3] += T[:3, :3] @ mid
    axis = np.array([0.0, 0.0, -1.0])
    pivot = -mid
    centers = links[:, :3, 3].copy()
    if not np.allclose(links[0, :3, :3], np.eye(3), atol=1.0e-6):
        raise ValueError("Incorrect ARCTIC reference frame")
    # Top rotation is about the negative local z axis.
    c, s = np.cos(angle), np.sin(angle)
    if not np.allclose(links[1, :3, :3], [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], atol=1.0e-6):
        raise ValueError("Hinge angle disagrees with link poses")
    return merge_links(local, links, pose, angle, axis, pivot)


def merge_links(local, links, pose, angle, axis, pivot):
    """Assemble two observed links expressed about the midpoint of their surface centroids."""
    centers = links[:, :3, 3].copy()
    c, s = np.cos(angle), np.sin(angle)
    if not np.allclose(centers.sum(0), 0.0, atol=1.0e-6) or not np.isclose(np.linalg.norm(axis), 1.0):
        raise ValueError("Invalid hinge reference frame")
    xyz = []
    normal = []
    for j, b in enumerate(local):
        R = links[j, :3, :3]
        xyz.append(b["surf"]["xyz"] @ R.T + centers[j])
        normal.append(b["surf"]["normal"] @ R.T)
    xyz = np.concatenate(xyz).astype("f")
    n = np.concatenate(normal).astype("f")
    origin = xyz.mean(0)
    radius = np.linalg.norm(xyz - origin, axis=1).max()
    x = (xyz - origin) / radius
    patches = []
    blocks = []
    interp = []
    weights = []
    units = []
    clouds = []
    normals = []
    slots = []
    incidence = np.zeros((2 * SLOTS, 2 * PATCHES), np.float32)
    for j, b in enumerate(local):
        R = links[j, :3, :3]
        surf = b["surf"]

        def pos(v):
            return ((v * surf["radius"] + surf["origin"]) @ R.T + centers[j] - origin) / radius

        def rotation(v):
            return v @ R.T

        pa = surf["inputs"]["patches"]
        patches.append(np.column_stack((pos(pa[:, :3]), rotation(pa[:, 3:]))))
        block = surf["inputs"]["local"]
        blocks.append(
            np.concatenate(
                (rotation(block[:, :, :3]) * surf["radius"] / radius, rotation(block[:, :, 3:])),
                axis=-1,
            )
        )
        interp.append(surf["interp"] + j * PATCHES)
        weights.append(surf["weights"])
        inputs = b["inputs"]
        seg = slice(j * SLOTS, (j + 1) * SLOTS)
        incidence[seg, j * PATCHES : (j + 1) * PATCHES] = inputs["incidence"]
        u = inputs["units"].copy()
        u[:, :3] = pos(u[:, :3])
        u[:, 3:6] = rotation(u[:, 3:6])
        u[:, 7] *= surf["radius"] / radius
        u[~inputs["active"]] = 0.0
        units.append(u)
        clouds.append(pos(b["x"]))
        normals.append(rotation(b["features"][:, 3:]))
        slots.append(b["slot"] + j * SLOTS)
    inputs = dict(local[0]["inputs"])
    for key in ("active", "history"):
        inputs[key] = np.concatenate([b["inputs"][key] for b in local])
    inputs.update(
        units=np.concatenate(units),
        incidence=incidence,
        patches=np.concatenate(patches).astype("f"),
        local=np.concatenate(blocks).astype("f"),
        log_radius=np.array([np.log(radius)], np.float32),
        joint=np.r_[s, c, (pivot - origin) / radius, axis, centers.flatten() / radius].astype("f"),
    )
    point_link = np.repeat(np.arange(2), [len(b["surf"]["xyz"]) for b in local])
    fingerprint = hashlib.sha256(xyz.tobytes() + n.tobytes()).hexdigest()
    surface = dict(
        xyz=xyz,
        normal=n,
        origin=origin,
        radius=radius,
        features=surface_features(x, n),
        points=np.column_stack((x, n)),
        interp=np.concatenate(interp),
        weights=np.concatenate(weights),
        fingerprint=fingerprint,
    )
    contact = np.concatenate(clouds)
    meta = dict(
        local[0]["meta"],
        scene="hinge",
        surface=fingerprint,
        link_ids=[b["meta"]["object_id"] for b in local],
        link_uids=[b["meta"]["object_uid"] for b in local],
        angle_rad=angle,
    )
    return dict(
        inputs=inputs,
        surf=surface,
        meta=meta,
        x=contact,
        pose=pose,
        features=np.column_stack((contact, np.concatenate(normals))),
        slot=np.concatenate(slots),
        joint=dict(axis=axis, pivot=pivot, centers=centers, transforms=links),
        slot_link=np.repeat(np.arange(2), SLOTS),
        point_link=point_link,
    )


def group_links(obs, part):
    if "slot_link" not in obs:
        return None
    labels = np.asarray(part)
    if labels.shape != obs["slot_link"].shape or not np.array_equal(
        labels >= 0, obs["inputs"]["active"]
    ):
        raise ValueError("Partition is inconsistent with active links")
    ids = []
    for i in range(len(obs["profile"])):
        links = np.unique(obs["slot_link"][labels == i])
        if len(links) != 1:
            raise ValueError("A group must represent one link")
        ids.append(int(links[0]))
    return np.asarray(ids)
