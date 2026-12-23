"""CPU audit of patch assignments, independent of the network and the label generator.

Each retained contact vertex counts once. Distances are from the projected object
point to its assigned patch center. The "all" rows also include people/object
combinations excluded by the joint train/validation split. No frame stride,
hand-mode, active-count or teacher-feasibility filters are applied.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def contacts(paths, val_people):
    """Group observed object-local XYZ and outward normals by cloud and subject split."""
    chunks = defaultdict(list)
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            val_person = str(z["participant_id"]) in val_people
            ids = np.repeat(z["object_id"], np.diff(z["offsets"]))
            data = np.column_stack((z["contact_xyz"], z["contact_normal"]))
        for oid in np.unique(ids):
            chunks[(int(oid), val_person)].append(data[ids == oid])
    return {key: np.concatenate(parts) for key, parts in chunks.items()}


def farthest(features, count):
    """Farthest point sampling in the same metric used for assignment."""
    if len(features) < count:
        raise ValueError("Fewer surface points than patches")
    ids = np.empty(count, dtype=np.int64)
    ids[0] = np.linalg.norm(features, axis=1).argmax()
    d2 = np.full(len(features), np.inf)
    for i in range(1, count):
        delta = features - features[ids[i - 1]]
        np.minimum(d2, np.square(delta).sum(1), out=d2)
        ids[i] = d2.argmax()
    return ids


def clouds(root, observations):
    for oid in sorted({k[0] for k in observations}):
        with np.load(root / "objects" / f"obj_{oid:06d}.npz", allow_pickle=False) as z:
            cloud = np.column_stack((z["object_xyz"], z["object_normal"]))
        xyz = cloud[:, :3].copy()
        origin = xyz.mean(0)
        radius = np.linalg.norm(xyz - origin, axis=1).max()
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError(f"Invalid radius for model {oid}")
        cloud[:, :3] = (xyz - origin) / radius
        for person_val in (False, True):
            obs = observations.get((oid, person_val))
            if obs is not None:
                obs[:, :3] = (obs[:, :3] - origin) / radius
        yield oid, (cloud, radius)


def assignments(cloud, radius, features, scale, count):
    ids = farthest(features, count)
    centers = cloud[ids]
    tree = cKDTree(features[ids])

    def measure(points):
        selected = centers[tree.query(points * scale)[1]]
        alignment = (selected[:, 3:] * points[:, 3:]).sum(1)
        distance = np.linalg.norm(selected[:, :3] - points[:, :3], axis=1) * (radius * 1000)
        return int((alignment < 0).sum()), int((alignment < -0.5).sum()), distance

    return measure


def evaluate(surfaces, observations, val_objects, weight, patches):
    scale = np.array([1.0] * 3 + [weight] * 3)
    values = defaultdict(list)
    for oid, (cloud, radius) in surfaces.items():
        measure = assignments(cloud, radius, cloud * scale, scale, patches)
        for person_val in (False, True):
            obs = observations.get((oid, person_val))
            if obs is None:
                continue
            result = measure(obs)
            values["all"].append(result)
            if person_val == (oid in val_objects):
                values["val" if person_val else "train"].append(result)
    for split in ("all", "train", "val"):
        entries = values[split]
        if not entries:
            continue
        opposite = sum(row[0] for row in entries)
        strong = sum(row[1] for row in entries)
        distances = np.concatenate([row[2] for row in entries])
        n = len(distances)
        mean = distances.mean(dtype=np.float64)
        p95 = np.percentile(distances, 95)
        print(
            f"{weight:g},{split},{n},{opposite},{100*opposite/n:.6f},{strong},"
            f"{100*strong/n:.6f},{mean:.6f},{p95:.6f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parents[1] / "processed/hot3d"
    )
    parser.add_argument("--every", type=int, default=1, help="Use sorted clip paths [::N]")
    parser.add_argument("--patches", type=int, default=128)
    parser.add_argument("--weights", type=float, nargs="+", default=[0, 0.06, 0.08, 0.1, 0.12, 0.15])
    parser.add_argument("--val-people", nargs="+", default=["P0002"])
    parser.add_argument("--val-objects", type=int, nargs="+", default=[4, 9, 14, 19, 24, 29])
    args = parser.parse_args()
    if args.every < 1 or args.patches < 1 or not all(0 <= w < np.inf for w in args.weights):
        parser.error("Use positive every and patches, finite nonnegative weights")
    paths = sorted(args.data.glob("train_*/clip-*.npz"))[:: args.every]
    print(f"# clips={len(paths)} every={args.every} patches={args.patches}", flush=True)
    obs = contacts(paths, set(args.val_people))
    if not obs:
        parser.error("No contacts found")
    surfaces = dict(clouds(args.data, obs))
    print("weight,split,n,dot_lt_0,pct_lt_0,dot_lt_minus_half,pct_lt_minus_half,mean_mm,p95_mm")
    for w in args.weights:
        evaluate(surfaces, obs, set(args.val_objects), w, args.patches)


if __name__ == "__main__":
    main()
