"""Neural local search with a fixed proposal budget and no intermediate LP solves."""

import argparse
import gzip
import json
import time
from pathlib import Path
import numpy as np
import torch

from .decoding import geometry
from .pinch import PROFILE, VERSION, digest, task_for
from .pinch_rerank import distinct, rank, physical_id
from .pinch_quality import load_scorer, estimate
from .pinch_metrics import frames, queries, summarize, summarize_candidates
from .pinch_teacher import RUN
from .teacher import eligible, group_dist, search_rng


def parents(pool, limit):
    ordered = rank(pool, limit)
    near = [c for c in ordered if c["max_distance_mm"] <= 10.0]
    soft = sorted(
        ordered,
        key=lambda c: 0.05 * c["distance_mm"] + 0.015 * c["max_distance_mm"] - np.log1p(c[limit]),
    )
    return distinct(distinct(near, 3) + distinct(soft, 2) + distinct(ordered, 3), 8)


def children(q, pool, limit, count, seed):
    """Replace just one group at a time. A new G must clear all existing tips."""
    if not pool or not count:
        return []
    seq = parents(pool, limit)
    rng = search_rng(q, seed)
    radius = float(q["surf"]["radius"]) * 1000.0
    pair = q["pinch"]
    sites = pair["anchor"]
    blocked = np.unpackbits(pair["blocked"], axis=1).astype(bool)
    choices = []
    occupied = {physical_id(c) for c in pool}
    # Rank neighbors by proximity, then explore wider areas with a
    # deterministic random stream. A new tip cannot duplicate a later one.
    distances = {}
    for p in seq:
        part = p["part"]
        old = p["anchors"]
        if tuple(part) not in distances:
            distances[tuple(part)] = group_dist(q, part) * radius
        dist = distances[tuple(part)]
        for i, src in enumerate(old):
            ok = eligible(q, i, old[:i], part)
            ok[old] = False
            if i == 0:
                ok[sites] &= ~blocked[:, old[1:]].any(1)
            ids = np.flatnonzero(ok)
            if not len(ids):
                continue
            shift = 1000.0 * np.linalg.norm(q["surf"]["xyz"][ids] - q["surf"]["xyz"][src], axis=-1)
            # Small spatial updates and alternative normals near the same demonstration.
            cost = 0.75 * dist[i, ids] + 0.25 * shift
            scale = 2.5 if len(choices) % 2 else 5.0
            order = np.argsort(cost - scale * rng.gumbel(size=len(ids)))
            nearest = int(np.argmin(cost))
            order = np.r_[nearest, order[order != nearest]]
            choices.append((p, i, iter(ids[order].tolist())))
    new = []
    while choices and len(new) < count:
        todo = []
        for p, i, ids in choices:
            for idx in ids:
                anchors = p["anchors"].copy()
                anchors[i] = idx
                c = dict(part=p["part"], anchors=anchors, changed=i)
                key = physical_id(c)
                if key in occupied:
                    continue
                occupied.add(key)
                new.append(c)
                todo.append((p, i, ids))
                break
            if len(new) >= count:
                break
        choices = todo
    geometry(q, new)
    return new


def plans(pool, limit, budget=8):
    ranked = rank(pool, limit)
    local = [c for c in ranked if c["max_distance_mm"] <= 10.0]
    if not local and ranked:
        bound = min(c["max_distance_mm"] for c in ranked) + 1.0
        local = [c for c in ranked if c["max_distance_mm"] <= bound]
    compact = sorted(
        ranked,
        key=lambda c: 0.05 * c["distance_mm"] + 0.015 * c["max_distance_mm"] - np.log1p(c[limit]),
    )
    return dict(
        combined=distinct(ranked, budget),
        local=distinct(local, budget),
        compact=distinct(compact, budget),
    )


def refine(scorer, q, base, limit, count=64, seed=73, rounds=1):
    if not 0 <= count <= 128 or not 1 <= rounds <= max(1, count):
        raise ValueError("Invalid neighborhood search budget")
    if q is None:
        return plans([], limit)
    pool = list(base)
    each, remainder = divmod(count, rounds)
    for j in range(rounds):
        size = each + (j < remainder)
        offspring = children(q, pool, limit, size, seed + j)
        if not offspring:
            break
        estimate(scorer, q, offspring)
        pool.extend(offspring)
    return plans(pool, limit)


@torch.no_grad()
def run(args):
    base = args.src
    reference = json.loads((base / "summary.json").read_text())
    options = reference["options"]
    if reference.get("catalog", "standard") != PROFILE:
        raise ValueError("Use the same gripper catalog as the candidate generator")
    if reference["schema"] != VERSION or options.get("limit") or options.get("redecode"):
        raise ValueError("Expected full search and common proposals")
    if options["draws"] != 128 or options["beam"] * options["top"] != 8:
        raise ValueError("Expected 8+128 proposal baseline")
    if reference["quality_sha256"] != digest(args.quality) and not args.rescore:
        raise ValueError("A changed scorer requires explicit re-evaluation")
    scorer = load_scorer(args.quality, args.device)
    tasks = {d: [task_for(d, e) for e in (False, True)] for d in options["data"]}
    if tasks != reference["tasks"]:
        raise ValueError("Different evaluation tasks")
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / "metrics.jsonl"
    if dest.exists():
        raise ValueError("Choose a new experiment folder")
    rows = []
    start = time.monotonic()
    with (
        gzip.open(base / "pools.jsonl.gz", "rt") as source,
        dest.with_suffix(".tmp").open("w") as stream,
    ):
        for i, (data, obs, pair) in enumerate(frames(options["data"], options["split"], None), 1):
            for profile, q in queries(obs, tasks[data][0], pair):
                row = json.loads(next(source))
                if (
                    row["dataset"] != data
                    or row["meta"] != obs["meta"]
                    or row["profile"] != profile
                ):
                    raise ValueError("Mismatched candidate pool")
                raw, samples, near = row.pop("raw_pool")
                if row.pop("alt_pool") is not None:
                    raise ValueError("Unexpected alternate decoding")
                first = raw + samples[: 128 - args.refine] + near
                if any("rho" in c or "feasible" in c for c in first):
                    raise ValueError("Training outcomes cannot enter inference")
                if args.rescore and first:
                    estimate(scorer, q, first)
                decisions = [
                    refine(scorer, q, first, head, args.refine, args.seed, args.rounds)
                    for head in ("full", "low")
                ]
                out = {}
                for prefix, task, plan in zip(("", "low_"), tasks[data], decisions, strict=True):
                    memo = {}
                    for k, v in plan.items():
                        out[prefix + k] = summarize_candidates(q, v, task, memo)
                row.update(out=out, T_world_from_object=obs["pose"].tolist())
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                for v in out.values():
                    for k in ("selected", "gripper", "tips_xyz_m", "tips_normal"):
                        v.pop(k, None)
                rows.append(row)
            if i == 1 or i % 50 == 0:
                print(i, data, round(time.monotonic() - start, 2), flush=True)
        if next(source, None) is not None:
            raise ValueError("Unmatched inputs")
    dest.with_suffix(".tmp").replace(dest)
    stats = summarize(rows)
    info = dict(
        schema=VERSION,
        catalog=PROFILE,
        options=vars(args),
        tasks=tasks,
        stats=stats,
        seconds=time.monotonic() - start,
        quality_sha256=digest(args.quality),
        checkpoint_sha256=reference["checkpoint_sha256"],
        input_sha256=digest(base / "pools.jsonl.gz"),
    )
    (args.out / "summary.json").write_text(json.dumps(info, indent=2, default=str, allow_nan=False))
    for k, models in stats.items():
        if k.endswith("/all"):
            for m, d in models.items():
                print(
                    k,
                    m,
                    *[
                        round(d["combined"][v], 4)
                        for v in (
                            "top1",
                            "beam",
                            "support",
                            "dbest",
                            "gdist",
                            "within10",
                            "rho10",
                            "cost",
                        )
                    ],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quality", type=Path, default=RUN / "quality/score.best.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--refine", type=int, default=64)
    p.add_argument(
        "--rounds", type=int, default=1, help="Split the same neighbor budget over rounds"
    )
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--seed", type=int, default=73)
    a = p.parse_args()
    if not 0 <= a.refine <= 128 or not 1 <= a.rounds <= max(1, a.refine):
        p.error("Out of range refinement budget")
    run(a)
