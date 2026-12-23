"""Add verified high-margin local proposals to training only. Never edit existing labels."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time
import numpy as np

from .data import observation
from .pinch import ROOT, registry, task_for, attach, query, digest
from .pinch_teacher import RUN, check_split
from .teacher import score, proposals
from .pinch_search import sample_regions


def add(q, groups, scorer, tasks, seed, draws, per_part):
    from .pinch_quality import estimate

    parts = [g["part"] for g in groups]
    candidates = sample_regions(q, parts, draws, seed)
    estimate(scorer, q, candidates)
    # The surrogate only chooses which tuples to send through the original LP.
    # No predicted value is used as a target.
    new = []
    for j, g in enumerate(groups):
        seen = {tuple(t["anchors"]) for t in g["tuples"]}
        possible = candidates[j :: len(parts)]
        for limit in ("full", "low")[:per_part]:

            def objective(c):
                delta = 0.015 * (c["distance_mm"] + max(0.0, c["max_distance_mm"] - 10.0))
                return np.log1p(c[limit]) - delta

            choice = max(
                (c for c in possible if tuple(c["anchors"]) not in seen), key=objective, default=None
            )
            if choice is not None:
                ids = tuple(choice["anchors"])
                seen.add(ids)
                new.append((j, ids))
    totals = Counter()
    memo = {}
    for j, ids in new:
        g = groups[j]
        if ids not in memo:
            memo[ids] = tuple(score(q, ids, t, g["part"]) for t in tasks)
        y, z = memo[ids]
        if z is not None and (y is None or y < z - 1.0e-5):
            raise ValueError("Inconsistent solver margin")
        g["tuples"].append(dict(anchors=list(ids), rho=y, matched_rho=z, feasible=y is not None))
        totals.update(added=1, feasible=int(y is not None), matched=int(z is not None))
    return totals


def check_or_resume(path, cfg):
    if not path.exists():
        path.write_text(json.dumps(cfg) + "\n")
        return 0
    with path.open("rb+") as f:
        if json.loads(next(f)) != cfg:
            raise ValueError("Mismatched partial file")
        n = 0
        while True:
            position = f.tell()
            pair = [f.readline(), f.readline()]
            if not all(v.endswith(b"\n") for v in pair):
                f.truncate(position)
                break
            for v in pair:
                json.loads(v)
            n += 1
    return n


def run(data, a, scorer):
    from .pinch_quality import file_info

    src = RUN / "dual" / f"{data}_train.jsonl"
    target = a.out / src.name
    if src.resolve() == target.resolve() or target.resolve() == (RUN / "labels" / src.name).resolve():
        raise ValueError("Separate output required")
    info = file_info(data, "train", src)
    hd, records = registry(data, "train")
    start = time.monotonic()
    if a.limit:
        records = dict(list(records.items())[: a.limit])
    with src.open() as f:
        cfg = json.loads(next(f))
        cfg["enrichment"] = dict(
            algorithm="regional_dual_v1",
            quality_sha256=digest(RUN / "quality/score.best.pt"),
            parent_sha256=info["sha256"],
            draws=a.draws,
            seed=a.seed,
            per_part=a.per_part,
            limit=a.limit,
        )
        tasks = [cfg["task"], cfg["matched_task"]]
        if target.exists():
            with target.open() as done:
                if json.loads(next(done)) != cfg or sum(1 for _ in done) != len(records) * 2:
                    raise ValueError("Mismatched final file")
            print("cached", target, flush=True)
            return
        temp = target.with_suffix(".tmp")
        resume = check_or_resume(temp, cfg)
        print("starting", data, len(records), "resume", resume, flush=True)
        totals = Counter()
        with temp.open("a") as dest:
            for i, (k, rec) in enumerate(records.items(), 1):
                if i <= resume:
                    next(f)
                    next(f)
                    continue
                obs = observation(ROOT / "processed" / data, k)
                check_split(obs["meta"], hd)
                pair = attach(obs, hd, rec)
                for profile in tasks[0]["mixed_profiles"]:
                    r = json.loads(next(f))
                    if r["meta"] != obs["meta"] or r["profile"] != profile:
                        raise ValueError("Scene changed")
                    groups = r["candidates"]
                    if (pair is None) != (not groups):
                        raise ValueError("Site availability mismatch")
                    if groups:
                        q = query(obs, tasks[0], profile, pair)
                        if proposals(q, cfg["partitions"], cfg["seed"]) != [g["part"] for g in groups]:
                            raise ValueError("Group search changed")
                        totals.update(add(q, groups, scorer, tasks, a.seed, a.draws, a.per_part))
                        obs = q
                    dest.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
                if i == resume + 1 or i % 50 == 0 or i == len(records):
                    dest.flush()
                    print(data, i, dict(totals), round(time.monotonic() - start, 1), flush=True)
            if not a.limit and next(f, None) is not None:
                raise ValueError("Trailing records")
    temp.replace(target)
    if not a.limit:
        val = RUN / "dual" / f"{data}_val.jsonl"
        target = a.out / val.name
        if not target.exists():
            shutil.copyfile(val, target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target)
        if digest(val) != digest(target):
            raise ValueError("Validation data changed")


def verify(data, a):
    from .pinch_teacher import enrichment

    src = RUN / "dual" / f"{data}_train.jsonl"
    hd, records = registry(data, "train")
    tasks = [task_for(data, v) for v in (False, True)]
    totals = Counter()
    target = a.out / src.name
    with src.open() as old, target.open() as new:
        cfg = json.loads(next(new))
        expected = json.loads(next(old))
        expected.update(enrichment(cfg, src, "train"))
        if cfg != expected or cfg["enrichment"]["limit"]:
            raise ValueError("Unexpected training file")
        for i, (k, rec) in enumerate(records.items()):
            if i % a.stride == 0:
                obs = observation(ROOT / "processed" / data, k)
                pair = attach(obs, hd, rec)
            for profile in tasks[0]["mixed_profiles"]:
                r = json.loads(next(new))
                b = json.loads(next(old))
                if r["meta"] != b["meta"] or r["profile"] != b["profile"] or r["profile"] != profile:
                    raise ValueError("Original meta or query changed")
                if i % a.stride == 0 and r["candidates"]:
                    q = query(obs, tasks[0], profile, pair)
                for g, h in zip(r["candidates"], b["candidates"], strict=True):
                    n = len(h["tuples"])
                    ts = g["tuples"]
                    if (
                        ts[:n] != h["tuples"]
                        or len(ts) > n + cfg["enrichment"]["per_part"]
                        or g["part"] != h["part"]
                    ):
                        raise ValueError("Original labels altered")
                    if len({tuple(t["anchors"]) for t in ts}) != len(ts):
                        raise ValueError("Repeated candidate")
                    for t in ts[n:]:
                        y, z = t["rho"], t["matched_rho"]
                        if (
                            (y is not None) != t["feasible"]
                            or z is not None
                            and (y is None or z > y + 1.0e-5)
                        ):
                            raise ValueError("Solver bounds")
                        totals.update(added=1, feasible=int(y is not None), matched=int(z is not None))
                        if i % a.stride == 0:
                            for task, v in zip(tasks, (y, z)):
                                u = score(q, t["anchors"], task, g["part"])
                                if u != v:
                                    raise ValueError("Changed LP result")
                                totals.update(recomputed=1)
                for key in ("rho", "matched_rho"):

                    def best(row):
                        return max(
                            (t[key] or 0.0 for g in row["candidates"] for t in g["tuples"]), default=0.0
                        )

                    totals[key + "_better"] += int(best(r) > best(b) + 1.0e-6)
                    totals[key + "_new_positive"] += int(best(r) > 0.0 and best(b) == 0.0)
                totals["queries"] += 1
        if next(old, None) is not None or next(new, None) is not None:
            raise ValueError("Rows")
    val = RUN / "dual" / f"{data}_val.jsonl"
    if digest(val) != digest(a.out / val.name):
        raise ValueError("Unexpected validation labels")
    print(data, dict(totals), flush=True)
    target.with_suffix(".json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["hot3d", "arctic"], nargs="+", default=["hot3d", "arctic"])
    p.add_argument("--out", type=Path, default=RUN / "enriched")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--draws", type=int, default=192)
    p.add_argument("--per-part", type=int, default=2, choices=(1, 2))
    p.add_argument("--device", default="cpu")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--stride", type=int, default=83)
    a = p.parse_args()
    if a.verify:
        for d in a.data:
            verify(d, a)
    else:
        import torch
        from .pinch_quality import load_scorer

        model = load_scorer(RUN / "quality/score.best.pt", a.device)
        a.out.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            for d in a.data:
                run(d, a, model)
