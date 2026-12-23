"""Training-only refinement on observed contact regions for single_mix.

Generate two matched label sets. For each feasible partition try to add an
improved, nearby tuple with every representative no farther than the specified
Euclidean distance from its own group. Keep the existing tuple count, all
negative examples and all validation observations. No scorer is consulted.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import multiprocessing as mp
import time
import numpy as np
from scipy.spatial import cKDTree
from .data import observation, key
from .one_hand import ROOT, STUDY, check_record, header, sha
from .teacher import score, search_rng, condition, proposals
from .decoding import geometry
from .fit_restart import write_atomic

DIR = STUDY / "region_search"
SOURCE = STUDY / "single_mix"
DATA = ROOT / "processed/hot3d"
LIMITS = (10, 30)
OPTS = dict(version=1, trials=5, seed=461, thresholds_mm=list(LIMITS), passes=1)


def read_case(row, cfg):
    m = row["meta"]
    obs = observation(DATA, key(m))
    if m != obs["meta"]:
        raise ValueError("Changed training data")
    q = condition(obs, cfg["task"], row["profile"])
    if proposals(q, cfg["partitions"], cfg["seed"]) != [g["part"] for g in row["candidates"]]:
        raise ValueError("Partition order changed")
    return q


def euclidean(q):
    xyz = q["surf"]["points"][:, :3]
    n = len(q["inputs"]["active"])
    d = np.full((n, len(xyz)), np.inf)
    for j in np.unique(q["slot"]):
        d[j] = cKDTree(q["x"][q["slot"] == j]).query(xyz)[0] * float(q["surf"]["radius"]) * 1000
    return d


def distances(mm, part, p):
    return np.stack([mm[np.asarray(part) == i].min(0) for i in range(len(p))])


def nearest_unique(ids, d):
    """Complete a short assignment, preserving room for later small groups."""
    order = sorted(range(len(ids)), key=lambda j: (len(ids[j]), j))
    taken = set()
    result = [-1] * len(ids)

    def extend(depth):
        if depth == len(ids):
            return True
        j = order[depth]
        choices = ids[j]
        # Among the first P sites, at least one is unused by any other P-1 sites.
        for a in choices[np.argsort(d[j, choices], kind="stable")[: len(ids)]]:
            if int(a) in taken:
                continue
            taken.add(int(a))
            result[j] = int(a)
            if extend(depth + 1):
                return True
            taken.remove(int(a))
        return False

    return result if extend(0) else None


def explore(q, task, g, d, radius, cache):
    part = g["part"]
    p = q["profile"]
    idx = np.arange(len(p))
    sets = [np.flatnonzero(v <= radius - 1e-4) for v in d]
    if any(not len(v) for v in sets):
        return None, "missing"
    old = [t for t in g["tuples"] if t["feasible"]]
    if not old:
        return None, "negative"

    def cost(a):
        k = tuple(a)
        if k not in cache:
            cache[k] = score(q, a, task, part)
        v = cache[k]
        return -1.0 if v is None else v

    in_region = [t for t in old if d[idx, t["anchors"]].max() <= radius - 1e-4]
    previous = max([t["rho"] for t in in_region], default=-1.0)
    if in_region:
        best = max(in_region, key=lambda t: t["rho"])
        anchors = best["anchors"].copy()
        if cost(anchors) != previous:
            raise ValueError("Teacher mismatch")
    else:
        anchors = nearest_unique(sets, d)
        if anchors is None:
            return None, "no_matching"
    start = cost(anchors)
    rng = search_rng(q, OPTS["seed"], part)
    xyz = q["surf"]["xyz"]
    for j in rng.permutation(len(p)):
        avail = sets[j][~np.isin(sets[j], anchors)]
        if not len(avail):
            continue
        if len(avail) > OPTS["trials"]:
            near = np.linalg.norm(xyz[avail] - xyz[anchors[j]], axis=1)
            seed = [avail[near.argmin()], avail[d[j, avail].argmin()]]
            selected = list(dict.fromkeys(map(int, seed)))
            pool = avail[~np.isin(avail, selected)]
            selected += rng.choice(pool, OPTS["trials"] - len(selected), replace=False).tolist()
        else:
            selected = avail.tolist()
        keep = anchors[j]
        for a in selected:
            anchors[j] = a
            v = cost(anchors)
            if v > start + 1e-9:
                start = v
                keep = a
        anchors[j] = keep
    if start < 0:
        return None, "no_support"
    if start <= previous + 1e-9:
        return None, "unchanged"
    if any(t["anchors"] == anchors for t in g["tuples"]):
        raise ValueError("Invalid duplicate")
    # Replace only a weaker positive target, preserving labels for feasibility.
    k = min(
        (i for i, t in enumerate(g["tuples"]) if t["feasible"]), key=lambda i: g["tuples"][i]["rho"]
    )
    if start <= g["tuples"][k]["rho"] + 1e-9:
        return None, "weaker"
    if np.max(d[idx, anchors]) > radius:
        raise ValueError("Bad radius")
    return dict(k=k, anchors=anchors, rho=start, previous=previous), "updated"


def solve(job):
    i, row, cfg = job
    check_record(row, "train", cfg, set())
    q = read_case(row, cfg)
    mm = euclidean(q)
    cache = {}
    changes = {str(t): [] for t in LIMITS}
    counts = Counter()
    for j, g in enumerate(row["candidates"]):
        d = distances(mm, g["part"], row["profile"])
        for t in LIMITS:
            rec, why = explore(q, cfg["task"], g, d, t, cache)
            counts[str(t) + "_" + why] += 1
            if rec:
                changes[str(t)].append(dict(group=j, **rec))
    return dict(
        index=i,
        meta=row["meta"],
        profile=row["profile"],
        changes=changes,
        checks=len(cache),
        counts=dict(counts),
    )


def write_json(p, record):
    write_atomic(
        p, lambda f: f.write((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
    )


def config_for(limit):
    cfg = header(SOURCE)
    if cfg["mode"] != "both-and-single" or cfg["partitions"] != 8:
        raise ValueError("Unexpected source")
    folder = DIR if not limit else DIR / ("debug" + str(limit))
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(
        source={s: sha(SOURCE / (s + ".jsonl")) for s in ("train", "val")}, recipe=OPTS, limit=limit
    )
    return cfg, folder, meta


def generate(limit, workers):
    cfg, folder, meta = config_for(limit)
    path = folder / "search.jsonl"
    info = path.with_suffix(".json")
    if info.is_file() and json.loads(info.read_text()) != meta:
        raise ValueError("Source changed")
    if path.is_file() and not info.exists():
        raise ValueError("Unknown search records")
    write_json(info, meta)
    offset = 0
    if path.exists():
        with path.open() as f:
            for r in map(json.loads, f):
                if r["index"] != offset:
                    raise ValueError("Bad restart")
                offset += 1

    def jobs():
        with (SOURCE / "train.jsonl").open() as f:
            if json.loads(next(f)) != cfg:
                raise ValueError("Changed configuration")
            seen = set()
            for i, row in enumerate(map(json.loads, f)):
                if limit and i >= limit:
                    break
                check_record(row, "train", cfg, seen)
                if i >= offset:
                    yield i, row, cfg

    start = time.monotonic()
    total = 0
    with mp.get_context("fork").Pool(workers) as pool, path.open("a") as stream:
        for j, row in enumerate(pool.imap(solve, jobs(), chunksize=1), offset):
            if j != row["index"]:
                raise ValueError("Changed order")
            total += row["checks"]
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            if (j + 1) % 100 == 0 or j == offset:
                print(
                    "search",
                    j + 1,
                    "checks",
                    total,
                    "s",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    print("search complete", total, round(time.monotonic() - start, 1), flush=True)


def replace(row, items):
    groups = [dict(g, tuples=g["tuples"].copy()) for g in row["candidates"]]
    for item in items:
        group = groups[item["group"]]
        old = group["tuples"][item["k"]]
        if not old["feasible"] or item["rho"] <= old["rho"]:
            raise ValueError("Incorrect replacement")
        if any(t["anchors"] == item["anchors"] for t in group["tuples"]):
            raise ValueError("Repeated label")
        group["tuples"][item["k"]] = dict(anchors=item["anchors"], rho=item["rho"], feasible=True)
    return dict(row, candidates=groups)


def profile_stats(row, q, t):
    best = local = -1.0
    for group in row["candidates"]:
        for c in group["tuples"]:
            if not c["feasible"]:
                continue
            best = max(best, c["rho"])
            if q is not None:
                d = q[tuple(group["part"])]
                if d[np.arange(len(c["anchors"])), c["anchors"]].max() <= t:
                    local = max(local, c["rho"])
    return max(best, 0.0), int(local >= 0), max(local, 0.0)


def verify_job(job):
    i, row, r, cfg = job
    if (
        r["index"] != i
        or r["meta"] != row["meta"]
        or r["profile"] != row["profile"]
        or set(r["changes"]) != set(map(str, LIMITS))
    ):
        raise ValueError("Search and source do not match")
    check_record(row, "train", cfg, set())
    q = read_case(row, cfg)
    stats = Counter(checks=r["checks"], queries=1, groups=len(row["candidates"]))
    stats.update(r["counts"])
    mm = euclidean(q)
    by_part = {
        tuple(g["part"]): distances(mm, g["part"], row["profile"]) for g in row["candidates"]
    }
    stats["labels"] = sum(len(g["tuples"]) for g in row["candidates"])
    stats["pos"] = sum(t["feasible"] for g in row["candidates"] for t in g["tuples"])
    scores = {}
    for t in LIMITS:
        changes = r["changes"][str(t)]
        if (
            len(changes) != len(set(a["group"] for a in changes))
            or len(changes) != stats[str(t) + "_updated"]
        ):
            raise ValueError("Invalid group assignments")
        tags = []
        for rec in changes:
            group = row["candidates"][rec["group"]]
            path = dict(part=group["part"], anchors=rec["anchors"])
            geometry(q, [path])
            ids = tuple(rec["anchors"])
            if ids not in scores:
                scores[ids] = score(q, ids, cfg["task"], group["part"])
            if path["max_distance_mm"] > t or scores[ids] != rec["rho"]:
                raise ValueError(("Incorrect motion or LP", i, rec))
            tags.append(path["max_distance_mm"])
        out = replace(row, changes)
        check_record(out, "train", cfg, set())
        if stats["labels"] != sum(len(g["tuples"]) for g in out["candidates"]) or stats[
            "pos"
        ] != sum(t["feasible"] for g in out["candidates"] for t in g["tuples"]):
            raise ValueError("Training count changed")
        if tags:
            stats[str(t) + "_distance_sum_mm"] = sum(tags)
        for name, case in [("old", row), ("new", out)]:
            for feature, v in zip(
                ("best", "near_support", "near_best"), profile_stats(case, by_part, t)
            ):
                stats[f"{t}_{name}_{feature}"] = v
    return stats


def join(limit, workers):
    cfg, folder, meta = config_for(limit)
    path = folder / "search.jsonl"
    if json.loads(path.with_suffix(".json").read_text()) != meta:
        raise ValueError("Source changed")
    fingerprint = sha(path)
    destinations = {
        t: (STUDY / f"region{t}" if not limit else folder / f"region{t}") for t in LIMITS
    }
    for d in destinations.values():
        d.mkdir(parents=True, exist_ok=True)
    expected = limit or 6375

    def jobs():
        with (SOURCE / "train.jsonl").open() as inp, path.open() as results:
            if json.loads(next(inp)) != cfg:
                raise ValueError("Different metadata")
            seen = set()
            for i in range(expected):
                row = json.loads(next(inp))
                r = json.loads(next(results))
                check_record(row, "train", cfg, seen)
                yield i, row, r, cfg
            if next(results, None) or (not limit and next(inp, None)):
                raise ValueError("Surplus rows")

    total = Counter()
    start = time.monotonic()
    with mp.get_context("fork").Pool(workers) as pool:
        for i, stats in enumerate(pool.imap(verify_job, jobs(), chunksize=1)):
            total.update(stats)
            if (i + 1) % 500 == 0:
                print("validated", i + 1, round(time.monotonic() - start, 1), flush=True)
    if total["queries"] != expected or fingerprint != sha(path):
        raise ValueError("Incomplete search")
    headers = {
        t: dict(
            cfg,
            coordinate_refinement=dict(
                recipe=OPTS, threshold_mm=t, source=meta["source"], search=fingerprint
            ),
        )
        for t in LIMITS
    }
    digests = {}
    for split in ("train", "val"):
        with ExitStack() as stack:
            streams = {
                t: stack.enter_context((d / (split + ".tmp")).open("wb"))
                for t, d in destinations.items()
            }
            for t, f in streams.items():
                f.write((json.dumps(headers[t], allow_nan=False) + "\n").encode())
            if split == "val":
                seen = set()
                with (SOURCE / "val.jsonl").open("rb") as inp:
                    next(inp)
                    for line in inp:
                        check_record(json.loads(line), "val", cfg, seen)
                        for f in streams.values():
                            f.write(line)
                if len(seen) != 756:
                    raise ValueError("Unexpected validation size")
            else:
                for i, row, r, _ in jobs():
                    for t, f in streams.items():
                        new = replace(row, r["changes"][str(t)])
                        f.write(
                            (
                                json.dumps(new, separators=(",", ":"), allow_nan=False) + "\n"
                            ).encode()
                        )
        for t, d in destinations.items():
            temp = d / (split + ".tmp")
            dst = d / (split + ".jsonl")
            if dst.is_file() and sha(dst) != sha(temp):
                raise ValueError("Refusing to replace a different dataset")
            temp.replace(dst)
            digests[f"{t}_{split}"] = sha(dst)
    for t, d in destinations.items():
        if header(d) != headers[t]:
            raise ValueError("Changed output")
        with (d / "val.jsonl").open("rb") as a, (SOURCE / "val.jsonl").open("rb") as b:
            next(a)
            next(b)
            if a.read() != b.read():
                raise ValueError("Changes in validation")
    audit = dict(info=meta, search=fingerprint, files=digests, totals=dict(total))
    write_json(folder / "summary.json", audit)
    print(json.dumps(total), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not 0 <= a.limit <= 6375 or a.workers <= 0:
        p.error("Invalid work size")
    if a.verify:
        join(a.limit, a.workers)
    else:
        generate(a.limit, a.workers)


if __name__ == "__main__":
    main()
