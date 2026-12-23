"""Filter 2F-85 poses against the other moving link, including uncontacted parts."""

import argparse
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
from collections import Counter
import time

import fcl
import numpy as np
from scipy.spatial import cKDTree
from contactnet.data import split_paths, example_keys, clip
from .geometry import ROOT, DEST, PARAM, native, sweep, obstacle, REQUEST, file_hash, surface
from .profile import PROFILE

TIP = 0.003
QUOTA = 64


@lru_cache(maxsize=4)
def catalog(oid):
    path = DEST / "sites" / f"obj_{oid:06d}.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if str(data["surface"]) != surface(oid)[2] or str(data["native"]) != native()["digest"]:
        raise ValueError("Surface or native mechanism mismatch")
    data["hash"] = file_hash(path)
    return data


@lru_cache(maxsize=200)
def expanded(index):
    offsets, h, _ = sweep(index, False)
    return offsets, h + TIP, [fcl.CollisionObject(fcl.Box(*size)) for size in 2 * (h + TIP)]


def obstacle_clear(body, c, R, index):
    offsets, _, boxes = expanded(index)
    for x, box in zip(offsets @ R.T + c, boxes):
        box.setTransform(fcl.Transform(R, x))
        if fcl.collide(body, box, REQUEST, fcl.CollisionResult()):
            return False
    return True


def tip_mask(oid):
    """Mark anchors obstructed by approach or closure, for each reference pose."""
    d = catalog(oid)
    path = DEST / "blocked" / f"obj_{oid:06d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as s:
            if s["hash"] != d["hash"] or s["radius"] != TIP:
                raise ValueError("Stale collision mask")
            return oid, file_hash(path)
    packed = obstruction_bits(d, surface(oid)[0])
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, hash=d["hash"], radius=TIP, packed=packed)
    path.with_suffix(".tmp").replace(path)
    return oid, file_hash(path)


def obstruction_bits(d, p):
    bits = []
    for x, R, k in zip(d["xyz"], d["rotation"], d["index"]):
        points = (p - x.mean(0)) @ R
        offset, h, _ = expanded(int(k))
        lo, hi = offset - h, offset + h
        valid = ((points >= lo.min(0)) & (points <= hi.max(0))).all(1)
        selected = points[valid]
        intersect = np.zeros(len(selected), bool)
        for low, high in zip(lo, hi):
            intersect |= (
                ((selected[:, 0] >= low[0]) & (selected[:, 0] <= high[0]))
                & ((selected[:, 1] >= low[1]) & (selected[:, 1] <= high[1]))
                & ((selected[:, 2] >= low[2]) & (selected[:, 2] <= high[2]))
            )
        valid[valid] = intersect
        bits.append(np.packbits(valid))
    packed = np.array(bits, dtype=np.uint8).reshape(len(bits), len(p) // 8)
    if len(bits) and (
        not np.unpackbits(packed, axis=1)[np.arange(len(bits)), d["points"]].all()
        or np.unpackbits(packed, axis=1).sum(1).max() > len(p) - 4
    ):
        raise ValueError("Invalid pad interference test")
    return packed


def poses(d, row):
    oid = int(d["object_id"][row])
    a = catalog(oid)
    if not len(a["index"]):
        return []
    if oid > 100:
        # Query in the other link's local frame, including the single-link pilot.
        other = obstacle(int(d["object_id"][row ^ 1]))
        T = np.linalg.inv(d["T_world_from_object"][row ^ 1]) @ d["T_world_from_object"][row]
    # Interleave near-contact sites from each active unit. The candidates
    # depend only on the observed cloud, never on the solver or its targets.
    selected = slice(*d["offsets"][row : row + 2])
    xyz, slot = d["contact_xyz"][selected], d["slot_id"][selected]
    if not len(xyz):
        raise ValueError("Empty contacted link")
    dist = np.stack([cKDTree(xyz[slot == s]).query(a["xyz"][:, 0])[0] for s in np.unique(slot)])
    order = np.argsort(dist, axis=1, kind="stable").T.flatten()
    visited = set()
    kept = {}
    for j in order:
        if j in visited:
            continue
        visited.add(j)
        anchor = int(a["points"][j])
        if anchor in kept:
            continue
        if oid > 100:
            center = T[:3, :3] @ a["xyz"][j].mean(0) + T[:3, 3]
            R = T[:3, :3] @ a["rotation"][j]
            if not obstacle_clear(other, center, R, int(a["index"][j])):
                continue
        kept[anchor] = int(j)
        if len(kept) == QUOTA:
            break
    return list(kept.values())


def scene(job):
    data, item = job
    rel, row = item[:2]
    hinge = len(item) == 3
    d = clip(ROOT / "processed" / data / rel)
    rows = list(range(row, row + 1 + int(hinge)))
    entries = [poses(d, r) for r in rows]
    return dict(
        key=list(item),
        links=d["object_id"][rows].tolist(),
        signature=str(d["signature"]),
        poses=entries,
    )


def selection(data, split):
    folder = ROOT / "processed" / data
    with (ROOT / "runs" / (data + "_study") / "labels/train.jsonl").open() as f:
        cfg = json.loads(next(f))
    spec = cfg["split"]
    files = split_paths(folder, spec["val_people"], spec.get("test_people", []))[split]
    objects = (
        spec[split + "_objects"]
        if split != "train"
        else spec["val_objects"] + spec.get("test_objects", [])
    )
    keys = example_keys(
        folder,
        files,
        split != "train",
        objects,
        cfg["mode"],
        cfg["stride"],
        cfg["seed"],
        cfg["min_units"],
        cfg["per_clip"],
    )
    return cfg, list(keys)


def run(workers, data, split):
    from .sites import ids

    folder = DEST / "frames"
    folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with mp.get_context("spawn").Pool(workers) as pool:
        for key in data:
            oids = ids("test" if split == ["test"] else key)
            blocks = dict(pool.imap_unordered(tip_mask, oids))
            print(key, "tip clearance", len(blocks), round(time.monotonic() - start, 1), flush=True)
            for subset in split:
                dst = folder / f"{key}_{subset}.jsonl"
                cfg, keys = selection(key, subset)
                header = dict(
                    dataset=key,
                    split=subset,
                    people_objects=cfg["split"],
                    seed=cfg["seed"],
                    mode=cfg["mode"],
                    quota=QUOTA,
                    tip=TIP,
                    settings=PARAM,
                    native=native()["digest"],
                    blocked=blocks,
                    sites={oid: catalog(oid)["hash"] for oid in oids},
                )
                if PROFILE != "standard":
                    header["catalog"] = PROFILE
                cnt = Counter()
                with dst.with_suffix(".tmp").open("w") as out:
                    out.write(json.dumps(header) + "\n")
                    for i, row in enumerate(
                        pool.imap(scene, ((key, item) for item in keys), chunksize=4), 1
                    ):
                        out.write(json.dumps(row, separators=(",", ":")) + "\n")
                        cnt["observations"] += 1
                        cnt["available"] += int(any(row["poses"]))
                        cnt["both_links"] += int(len(row["poses"]) == 2 and all(row["poses"]))
                        if i % 500 == 0 or i == len(keys):
                            print(
                                key, subset, dict(cnt), round(time.monotonic() - start, 1), flush=True
                            )
                dst.with_suffix(".tmp").replace(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data", choices=["arctic", "hot3d"], nargs="+", default=["hot3d", "arctic"])
    split = p.add_mutually_exclusive_group()
    split.add_argument("--test", action="store_true")
    split.add_argument("--val-only", action="store_true")
    args = p.parse_args()
    if args.test and args.data != ["hot3d"]:
        p.error("Use --data hot3d for the reserved split")
    run(
        args.workers,
        args.data,
        ["test"] if args.test else ["val"] if args.val_only else ["train", "val"],
    )
