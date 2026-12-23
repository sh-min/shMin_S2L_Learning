"""Read annotation members only. One packed array file per HOT3D training clip."""
from collections import defaultdict
import json
import tarfile

import numpy as np

from .geometry import hands_world, project, transforms

FRAME_MODES = ("none", "left_only", "right_only", "both_same", "both_different", "mixed")
CONTACT_FIELDS = {
    "hand_id": (np.uint8, ()), "vertex_id": (np.int32, ()),
    "contact_xyz": (np.float32, (3,)), "contact_normal": (np.float32, (3,)),
    "hand_xyz": (np.float32, (3,)), "hand_normal": (np.float32, (3,)),
    "distance_m": (np.float32, ()), "normal_dot": (np.float32, ()),
}


def annotations(path, stride):
    fields = defaultdict(dict)
    shape = None
    # Iterate once in archive order, skipping images and camera/crop records.
    with tarfile.open(path, "r:") as tar:
        for member in tar:
            if member.name == "__hand_shapes.json__":
                shape = json.load(tar.extractfile(member))["umetrack"]
            elif member.name.endswith((".info.json", ".hands.json", ".objects.json")):
                num, name, _ = member.name.split(".")
                frame = int(num)
                if frame % stride == 0:
                    fields[frame][name] = json.load(tar.extractfile(member))
    # The official clip_definitions.json has 150 frames per training tar.
    frames = list(range(0, 150, stride))
    if not shape or sorted(fields) != frames:
        raise ValueError("Missing UmeTrack shape or incomplete HOT3D clip")
    infos = [fields[i]["info"] for i in frames]
    hands = [fields[i]["hands"] or {} for i in frames]
    rows = []
    for index, i in enumerate(frames):
        for items in (fields[i]["objects"] or {}).values():
            for obj in items:
                if obj.get("T_world_from_object"):
                    rows.append((index, int(obj["object_bop_id"]), str(obj["object_uid"]),
                                 obj["T_world_from_object"]))
    rows.sort(key=lambda r: r[:3])
    return shape, frames, infos, hands, rows


def modes(frame_idx, active, nframes):
    """Use per-instance rows to distinguish same/different object contacts."""
    lr = active.reshape(-1, 2, 6).any(axis=2)
    totals = np.zeros((nframes, 2), dtype=np.int32)
    np.add.at(totals, frame_idx, lr)
    shared = np.bincount(frame_idx[lr.all(axis=1)], minlength=nframes)
    # Number of choices of one touched object per hand, excluding shared pairs.
    different = totals[:, 0] * totals[:, 1] > shared
    mode = (totals[:, 0] > 0).astype(np.uint8) + 2 * (totals[:, 1] > 0).astype(np.uint8)
    mode[different] = 4
    mode[(shared > 0) & different] = 5
    return mode


def pack(groups, nrows, units):
    """Stable grouping by frame-object row. Empty rows have identical offsets."""
    if groups:
        row = np.concatenate([g["row"] for g in groups])
        order = np.argsort(row, kind="stable")
        contacts = {k: np.concatenate([g[k] for g in groups])[order].astype(dtype)
                    for k, (dtype, _) in CONTACT_FIELDS.items()}
        row = row[order]
    else:
        row = np.empty(0, dtype=np.int64)
        contacts = {k: np.empty((0,) + shape, dtype=dtype)
                    for k, (dtype, shape) in CONTACT_FIELDS.items()}
    contacts["unit_id"] = units[contacts["vertex_id"]]
    contacts["slot_id"] = 6 * contacts["hand_id"] + contacts["unit_id"]
    active = np.zeros((nrows, 12), dtype=bool)
    active[row, contacts["slot_id"]] = True
    counts = np.bincount(row, minlength=nrows)
    contacts["offsets"] = np.concatenate(([0], np.cumsum(counts)))
    contacts["active_mask"] = active
    return contacts


def process_clip(path, model_dir, config):
    shape, frames, infos, hands, rows = annotations(path, config["stride"])
    xyz, normal, present, units = hands_world(shape, hands)
    idx = np.array([r[0] for r in rows], dtype=np.int32)
    ids = np.array([r[1] for r in rows], dtype=np.int32)
    poses = transforms([r[3] for r in rows])
    groups = []
    for obj_id in np.unique(ids):
        selected = np.flatnonzero(ids == obj_id)
        which = idx[selected]
        if not present[which].any():
            continue
        result = project(model_dir / f"obj_{obj_id:06d}.glb", poses[selected],
                         xyz[which], normal[which], present[which],
                         config["distance_mm"] / 1000, config["max_dot"], config["min_vertices"])
        if result is not None:
            result["row"] = selected[result["row"]]
            groups.append(result)

    data = pack(groups, len(rows), units)
    data.update(frame_id=np.asarray(frames, dtype=np.int32),
                timestamp_ns=np.array([i["ref_timestamp_ns"] for i in infos], dtype=np.int64),
                hand_present=present,
                frame_mode=modes(idx, data["active_mask"], len(frames)),
                frame_index=idx, object_id=ids,
                object_uid=np.array([r[2] for r in rows], dtype=str),
                T_world_from_object=poses,
                clip_id=int(path.stem.split("-")[1]), split=path.parent.name)
    for k in ("participant_id", "sequence_id", "device"):
        if len({info[k] for info in infos}) != 1:
            raise ValueError(f"Multiple {k} values in a single clip")
        data[k] = infos[0][k]
    return data


def stats(data):
    counts = np.bincount(data["frame_mode"], minlength=len(FRAME_MODES))
    return dict(frames=len(data["frame_id"]), object_rows=len(data["object_id"]),
                contact_rows=int(data["active_mask"].any(axis=1).sum()),
                contacts=len(data["contact_xyz"]),
                missing_hand_frames=int((~data["hand_present"].all(axis=1)).sum()),
                **dict(zip(FRAME_MODES, map(int, counts))))
