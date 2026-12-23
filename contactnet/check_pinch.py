"""Check the entire mixed training and validation corpus and independently rescore a subset."""

from collections import Counter
from itertools import zip_longest
from pathlib import Path
import argparse
import json
import multiprocessing as mp
import numpy as np

from .pinch import ROOT, attach, registry, query, canonical_profile, task_for
from .pinch_teacher import check_split, header, RUN
from .teacher import score, proposals
from .data import observation, key


def audit(job):
    folder, data, split, stride = job
    hd, records = registry(data, split)
    path = folder / f"{data}_{split}.jsonl"
    counts = Counter()
    with path.open() as stream:
        cfg = json.loads(next(stream))
        if cfg != header(data, split, cfg["partitions"], cfg["trials"], cfg["seed"]):
            raise ValueError("Label header")
        task = cfg["task"]
        for i, (k, record) in enumerate(records.items()):
            obs = observation(ROOT / "processed" / data, k)
            check_split(obs["meta"], hd)
            pair = attach(obs, hd, record)
            if pair is not None:
                blocked = np.unpackbits(pair["blocked"], axis=1)
                site = {int(v): j for j, v in enumerate(pair["anchor"])}
            mask = obs["inputs"]["active"]
            for profile in task["mixed_profiles"]:
                row = json.loads(next(stream))
                counts["queries"] += 1
                if row["meta"] != obs["meta"] or row["profile"] != profile:
                    raise ValueError("Unmatched query")
                groups = row["candidates"]
                if pair is None:
                    if groups:
                        raise ValueError("Missing gripper site")
                    continue
                counts["available"] += 1
                if not 0 < len(groups) <= cfg["partitions"]:
                    raise ValueError("Group count")
                if i % stride == 0:
                    q = query(obs, task, profile, pair)
                    if proposals(q, cfg["partitions"], cfg["seed"]) != [r["part"] for r in groups]:
                        raise ValueError("Proposal mismatch")
                for r in groups:
                    part = r["part"]
                    counts[canonical_profile(part)] += 1
                    labels = np.array(part)
                    if not np.array_equal(labels >= 0, mask) or set(labels[mask]) != set(
                        range(len(profile))
                    ):
                        raise ValueError("Group assignment")
                    bodies = [np.unique(np.where(labels == j)[0] // 12) for j in range(len(profile))]
                    if any(len(b) != 1 for b in bodies):
                        raise ValueError("Cross-link partition")
                    anchors = np.array([t["anchors"] for t in r["tuples"]])
                    if (
                        not len(anchors)
                        or np.any(anchors < 0)
                        or np.any(anchors >= len(obs["surf"]["xyz"]))
                    ):
                        raise ValueError("Invalid anchor")
                    if np.any(np.diff(np.sort(anchors, axis=1), axis=1) == 0) or not np.all(
                        anchors // 2048 == np.concatenate(bodies)
                    ):
                        raise ValueError("Link or duplicate")
                    idx = np.array([site[v] for v in anchors[:, 0]])
                    if blocked[idx[:, None], anchors[:, 1:]].any():
                        raise ValueError("Tip in gripper path")
                    for t in r["tuples"]:
                        counts["tuples"] += 1
                        y = t["rho"]
                        if (
                            t["feasible"] != (y is not None)
                            or y is not None
                            and not (y >= 0 and np.isfinite(y))
                        ):
                            raise ValueError("Solver result")
                    if i % stride == 0:
                        t = r["tuples"][-1]
                        v = score(q, t["anchors"], task, part)
                        u = score(q, t["anchors"], task_for(data, True), part)
                        if v != t["rho"] or (u is not None and (v is None or u > v + 1.0e-5)):
                            raise ValueError("Force limit or stored margin")
                        counts["rescored"] += 1
                obs = obs if i % stride else q
        if next(stream, None) is not None:
            raise ValueError("Extra query")
    return data + "/" + split, counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, default=RUN / "labels")
    p.add_argument("--stride", type=int, default=59)
    a = p.parse_args()
    jobs = [(a.labels, d, s, a.stride) for d in ("hot3d", "arctic") for s in ("train", "val")]
    with mp.get_context("spawn").Pool(4) as pool:
        print(json.dumps(dict(pool.map(audit, jobs)), indent=2))
