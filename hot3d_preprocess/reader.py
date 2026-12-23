"""Read a processed clip once and iterate over its frame-object samples."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .clips import CONTACT_FIELDS, FRAME_MODES


@lru_cache(maxsize=33)
def cloud(path):
    with np.load(path, allow_pickle=False) as z:
        xyz, normal = z["object_xyz"], z["object_normal"]
    xyz.flags.writeable = normal.flags.writeable = False
    return xyz, normal


def samples(clip_path, include_empty=False):
    """Yield one object instance at a time, in chronological order."""
    path = Path(clip_path)
    with np.load(path, allow_pickle=False) as z:
        clip = dict(z)
    fields = (*CONTACT_FIELDS, "unit_id", "slot_id")
    for row, oid in enumerate(clip["object_id"]):
        start, end = clip["offsets"][row:row + 2]
        if not include_empty and start == end:
            continue
        f = clip["frame_index"][row]
        xyz, normal = cloud(path.parents[1] / "objects" / f"obj_{oid:06d}.npz")
        yield dict(
            split=clip["split"].item(), clip_id=int(clip["clip_id"]),
            participant_id=clip["participant_id"].item(), sequence_id=clip["sequence_id"].item(),
            frame_id=int(clip["frame_id"][f]), timestamp_ns=int(clip["timestamp_ns"][f]),
            frame_mode=FRAME_MODES[clip["frame_mode"][f]], hand_present=clip["hand_present"][f],
            object_id=int(oid), object_uid=str(clip["object_uid"][row]),
            object_xyz=xyz, object_normal=normal, T_world_from_object=clip["T_world_from_object"][row],
            active_mask=clip["active_mask"][row],
            **{key: clip[key][start:end] for key in fields},
        )
