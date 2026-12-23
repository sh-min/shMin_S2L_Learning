"""Rescore exactly the stored candidate tuples for a 10 N total normal-force sensitivity analysis."""

import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import time
from .data import key, observation
from .pinch import ROOT, digest, query, attach, registry, task_for
from .pinch_teacher import RUN, header_for, check_split, header


def rescore(job):
    data, split, record, rows = job
    hd = header_for(data, split)
    obs = observation(ROOT / "processed" / data, tuple(record["key"]))
    check_split(obs["meta"], hd)
    pair = attach(obs, hd, record)
    from .teacher import score

    task = task_for(data, True)
    counts = Counter()
    for row, p in zip(rows, task["mixed_profiles"], strict=True):
        if row["meta"] != obs["meta"] or row["profile"] != p:
            raise ValueError("Input changes")
        if not row["candidates"]:
            if pair is not None:
                raise ValueError("Missing assignment")
            continue
        q = query(obs, task, p, pair)
        memo = {}
        for g in row["candidates"]:
            for t in g["tuples"]:
                ids = tuple(t["anchors"])
                if ids not in memo:
                    memo[ids] = score(q, ids, task, g["part"])
                original = t["rho"]
                v = memo[ids]
                if v is not None and (original is None or v > original + 1.0e-5):
                    raise ValueError("Reduced capacity enlarged feasible set")
                t["matched_rho"] = v
                counts["tuples"] += 1
                counts["feasible"] += int(v is not None)
                counts["lost_support"] += int(original is not None and v is None)
        obs = q
    return rows, counts


def build(args):
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for split in ("train", "val"):
            for data in ("hot3d", "arctic"):
                _, records = registry(data, split)
                source = args.labels / f"{data}_{split}.jsonl"
                path = args.out / source.name
                if source.resolve() == path.resolve():
                    raise ValueError("Keep original outcomes")
                with source.open() as src:
                    cfg = json.loads(next(src))
                    if cfg != header(data, split, cfg["partitions"], cfg["trials"], cfg["seed"]):
                        raise ValueError("Original protocol changed")
                    config = dict(cfg, matched_task=task_for(data, True), source_sha=digest(source))
                    if path.exists():
                        with path.open() as f:
                            if json.loads(next(f)) != config or sum(1 for _ in f) != 2 * len(records):
                                raise ValueError("Choose new output folder")
                        continue
                    counts = Counter()

                    def jobs():
                        for record in records.values():
                            yield data, split, record, [json.loads(next(src)), json.loads(next(src))]

                    with path.with_suffix(".tmp").open("w") as f:
                        f.write(json.dumps(config) + "\n")
                        for i, (rows, stats) in enumerate(pool.imap(rescore, jobs()), 1):
                            counts.update(stats)
                            for row in rows:
                                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                            if i == 1 or i % 250 == 0 or i == len(records):
                                print(
                                    data,
                                    split,
                                    i,
                                    dict(counts),
                                    round(time.monotonic() - start, 2),
                                    flush=True,
                                )
                    if next(src, None) is not None:
                        raise ValueError("Row count mismatch")
                    path.with_suffix(".tmp").replace(path)
                    path.with_suffix(".json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--labels", type=Path, default=RUN / "labels")
    p.add_argument("--out", type=Path, default=RUN / "dual")
    build(p.parse_args())
