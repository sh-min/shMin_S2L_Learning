"""Broaden the pose catalog without changing pad tolerances, stroke or collision margins."""

import time
import argparse
from collections import defaultdict
import json
import numpy as np
from .geometry import (
    PARAM,
    native,
    surface,
    object_model,
    candidates,
    orientations,
    clear,
    obstacle,
    file_hash,
)
from .profile import PROFILE, BASE, ACTIVE
from .sites import ids
from .frames import QUOTA

FIELDS = ("points", "tri", "index", "xyz", "normal", "rotation", "align")
CONFIG = dict(tilt_deg=[5.0, 11.0], rolls=32, max_rolls=6, threshold=QUOTA, revision=1)


def enrich_poses(data, oid):
    # Preserve every original row. Additional rolls can provide clearance
    # when the other link obscures the preferred path at the current angle.
    by_anchor = defaultdict(list)
    for i, a in enumerate(data["points"]):
        by_anchor[a].append(i)
    d = native()
    centroid = object_model(oid)[0].centroid
    obj = obstacle(oid)
    extra = []
    for indices in by_anchor.values():
        j = indices[0]
        center = data["xyz"][j].mean(0)
        y = data["rotation"][j, :, 1]
        k = int(data["index"][j])
        normals = data["normal"][j]
        seen = [data["rotation"][i, :, 2] for i in indices]
        for R in orientations(y, center, centroid, CONFIG["rolls"]):
            if any(t @ R[:, 2] > 0.99999 for t in seen):
                continue
            if np.min((normals * (d["pad_normals"][k] @ R.T)).sum(1)) < PARAM["cosine"]:
                continue
            if not clear(obj, center, R, k, True):
                continue
            seen.append(R[:, 2])
            extra.append((j, R))
            if len(seen) >= CONFIG["max_rolls"]:
                break
    if extra:
        take, rots = zip(*extra)
        for k in FIELDS:
            delta = np.stack(rots) if k == "rotation" else data[k][list(take)]
            data[k] = np.concatenate((data[k], delta))
    return len(extra)


def one(oid):
    name = f"obj_{oid:06d}.npz"
    src = BASE / "sites" / name
    dst = ACTIVE / "sites" / name
    signature = file_hash(src)
    if dst.exists():
        with np.load(dst, allow_pickle=False) as z:
            if z["source_sha"] != signature or json.loads(str(z["extension"])) != CONFIG:
                raise ValueError("Proposal catalog changed")
            return json.loads(str(z["stats"]))
    with np.load(src, allow_pickle=False) as z:
        data = dict(z)
    if (
        data["mesh"] != object_model(oid)[1]
        or data["native"] != native()["digest"]
        or data["surface"] != surface(oid)[2]
        or json.loads(str(data["params"])) != PARAM
        or data["limit"] != 0
    ):
        raise ValueError("Original data changed")
    old = set(data["points"])
    if len(old) < CONFIG["threshold"]:
        extra, _ = candidates(
            oid, 0, int(oid >= 101), skip=old, tilts=CONFIG["tilt_deg"], rolls=CONFIG["rolls"]
        )
        if old.intersection(extra["points"]):
            raise ValueError("Anchors repeated")
        for k in FIELDS:
            data[k] = np.concatenate((data[k], extra[k]))
    added_rolls = enrich_poses(data, oid) if oid >= 101 else 0
    count = len(set(data["points"]))
    stats = dict(before=len(old), after=count, extra_rolls=added_rolls, poses=len(data["points"]))
    data.update(source_sha=signature, extension=json.dumps(CONFIG), stats=json.dumps(stats))
    with dst.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **data)
    dst.with_suffix(".tmp").replace(dst)
    return stats


def run(data):
    if PROFILE != "extended" or ACTIVE == BASE:
        raise ValueError("Set TRO_PINCH_CATALOG=extended to isolate output")
    (ACTIVE / "sites").mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    stats = {}
    for oid in sorted(ids(data), key=lambda o: (o < 100, o)):
        stats[oid] = one(oid)
        print(oid, stats[oid], round(time.monotonic() - start, 1), flush=True)
    (ACTIVE / "sites" / f"{data}.json").write_text(json.dumps(stats, indent=2))
    print("totals", {k: sum(s[k] for s in stats.values()) for k in next(iter(stats.values()))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("hot3d", "arctic", "dev", "test"), default="dev")
    run(p.parse_args().data)
