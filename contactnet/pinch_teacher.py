"""Offline mixed-interface supervision on exactly the same source frames as the P pilot."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
import json
import multiprocessing as mp
import time
from .data import observation, key
from .pinch import GEOM, ROOT, digest, attach, query, task_for, registry, VERSION
from .teacher import label

RUN = ROOT / "runs/robotiq_study"


def enrichment(cfg, src, split):
    if "enrichment" not in cfg:
        return {}
    meta = cfg["enrichment"]
    if (
        split != "train"
        or meta.get("limit") is not None
        or meta["algorithm"] != "regional_dual_v1"
        or meta["parent_sha256"] != digest(RUN / "dual" / src.name)
        or meta["quality_sha256"] != digest(RUN / "quality/score.best.pt")
        or meta["draws"] < 1
        or meta["per_part"] not in (1, 2)
    ):
        raise ValueError("Incompatible train-only enrichment")
    return dict(enrichment=meta)


def check_split(meta, header):
    data, split = header["dataset"], header["split"]
    rules = header["people_objects"]
    pid, oid = meta["participant"], meta["object_id"]
    if data == "arctic":
        if (
            split != meta["split"]
            or split == "test"
            or pid == "s03"
            or (pid == "s05") != (split == "val")
        ):
            raise ValueError("Invalid P1 split")

    def match(name, k):
        return (name in rules.get("val_" + k, [])) == (split == "val") and (
            name in rules.get("test_" + k, [])
        ) == (split == "test")

    if not match(pid, "people") or (data == "hot3d" and not match(oid, "objects")):
        raise ValueError("Mixed-interface data leakage")


@lru_cache(maxsize=4)
def header_for(data, split):
    with (GEOM / "frames" / f"{data}_{split}.jsonl").open() as f:
        return json.loads(next(f))


@lru_cache(maxsize=2)
def task_cached(data):
    return task_for(data)


def generate(row):
    data, split, record, partitions, trials, seed = row
    header = header_for(data, split)
    task = task_cached(data)
    obs = observation(ROOT / "processed" / data, tuple(record["key"]))
    check_split(obs["meta"], header)
    pair = attach(obs, header, record)
    results = []
    for profile in task["mixed_profiles"]:
        if pair is None:
            results.append(dict(meta=obs["meta"], profile=profile, candidates=[]))
            continue
        q = query(obs, task, profile, pair)
        r = label(q, task, partitions, trials, seed)
        if not r["candidates"]:
            raise ValueError("No compatible assignment despite usable sites")
        results.append(r)
        obs = q
    return results


def header(data, split, partitions, trials, seed):
    return dict(
        schema=VERSION,
        registry_sha=digest(GEOM / "frames" / f"{data}_{split}.jsonl"),
        data=data,
        split=split,
        partitions=partitions,
        trials=trials,
        seed=seed,
        task=task_for(data),
    )


def build(a):
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for split in ("train", "val"):
            for data in a.data:
                path = a.out / f"{data}_{split}.jsonl"
                cfg = header(data, split, a.partitions, a.trials, a.seed)
                hd, records = registry(data, split)
                if path.exists():
                    with path.open() as f:
                        if json.loads(next(f)) != cfg or sum(1 for _ in f) != 2 * len(records):
                            raise ValueError("Choose a fresh output directory")
                    print("cached", path, flush=True)
                    continue
                jobs = ((data, split, row, a.partitions, a.trials, a.seed) for row in records.values())
                counts = Counter()
                original = ROOT / "runs" / (data + "_study") / "labels" / (split + ".jsonl")
                with path.with_suffix(".tmp").open("w") as f, original.open() as source:
                    f.write(json.dumps(cfg) + "\n")
                    if json.loads(next(source))["split"] != hd["people_objects"]:
                        raise ValueError("Source population changed")
                    for i, results in enumerate(pool.imap(generate, jobs), 1):
                        for r in results:
                            source_row = json.loads(next(source))
                            if source_row["meta"] != r["meta"] or len(source_row["profile"]) != len(
                                r["profile"]
                            ):
                                raise ValueError("Point and mixed query order differ")
                            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
                            y = [v for g in r["candidates"] for v in g["tuples"]]
                            counts["queries"] += 1
                            counts["available"] += int(len(y) > 0)
                            counts["tuples"] += len(y)
                            counts["feasible"] += sum(t["feasible"] for t in y)
                            counts["supported_" + r["profile"]] += int(any(t["feasible"] for t in y))
                        if i == 1 or i % 100 == 0 or i == len(records):
                            print(
                                data,
                                split,
                                i,
                                dict(counts),
                                round(time.monotonic() - start, 1),
                                "s",
                                flush=True,
                            )
                    if next(source, None) is not None:
                        raise ValueError("Missing observations")
                path.with_suffix(".tmp").replace(path)
                path.with_suffix(".json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--data", choices=["arctic", "hot3d"], nargs="+", default=["hot3d", "arctic"])
    p.add_argument("--out", type=Path, default=RUN / "labels")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--partitions", type=int, default=8)
    p.add_argument("--trials", type=int, default=5)
    args = p.parse_args()
    if min(args.partitions, args.trials, args.workers) <= 0:
        p.error("Need positive search budgets and workers")
    build(args)
