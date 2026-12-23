"""Select at most eight 2F-85 plans per condition, without using verification labels."""

import argparse
import gzip
import json
from pathlib import Path
import time
import numpy as np
import torch

from .decoding import draw, geometry
from .pinch import PROFILE, VERSION, digest, task_for, query
from .pinch_model import load_mixed
from .pinch_quality import estimate, load_scorer
from .pinch_metrics import frames, queries, nearest, summarize_candidates, summarize
from .pinch_teacher import RUN
from .teacher import proposals
from .pinch_search import sample_regions


def physical_id(c):
    # The G pad and the identical round tips are different actuators.
    g, *p = c["anchors"]
    return g, tuple(sorted(p))


def distinct(seq, n):
    result = []
    used = set()
    for c in seq:
        key = physical_id(c)
        if key in used:
            continue
        result.append(c)
        used.add(key)
        if len(result) == n:
            break
    return result


def rank(pool, limit):
    if limit not in ("full", "low"):
        raise ValueError("Unexpected quality head")
    # Favor the more local representation in case of duplicate physical tuples.
    return sorted(pool, key=lambda c: (-c[limit], c["max_distance_mm"], c["distance_mm"]))


def shortlist(raw, samples, anchors, limit, budget=8, controls=False):
    """All decisions here precede the LP. Locality is defined per represented region."""
    if budget < 1 or len(raw) > budget:
        raise ValueError("Unexpected raw budget")
    joint = raw + samples
    all_ranked = rank(joint + anchors, limit)
    local = [c for c in all_ranked if c["max_distance_mm"] <= 10.0]
    # If the region has no compatible site, return poses in the smallest
    # reachable band. Empty queries still count as zero in the evaluation.
    if not local and all_ranked:
        bound = min(c["max_distance_mm"] for c in all_ranked) + 1.0
        local = [c for c in all_ranked if c["max_distance_mm"] <= bound]
    compact = distinct(local, budget)
    unrestricted = distinct(all_ranked, budget)
    # Preserve four slots for near-demonstration plans and four for
    # high estimated margin. Duplicates are replaced from the full list.
    balanced = distinct(
        unrestricted[: (budget + 1) // 2] + compact[: budget // 2] + all_ranked, budget
    )
    plans = dict(
        base=raw,
        rank=rank(raw, limit),
        sample=distinct(rank(joint, limit), budget),
        combined=unrestricted,
        local=compact,
        balanced=balanced,
    )
    if controls:
        plans.update(
            probability=distinct(sorted(joint, key=lambda c: -c["log_probability"]), budget),
            diverse=distinct(samples + raw, budget),
            geometry=distinct(
                sorted(joint + anchors, key=lambda c: (c["max_distance_mm"], c["distance_mm"])),
                budget,
            ),
        )
    return plans


def generate(model, scorer, q, parts, a, *, keep=None):
    if q is None:
        return [], [], []
    if model is None:
        k = a.beam * a.top
        regions = sample_regions(q, parts, k + a.draws, a.seed)
        raw, samples = regions[:k], regions[k:][:keep]
    else:
        raw = model.predict(q, parts, beam=a.beam, top=a.top)
        samples = draw(
            model,
            q,
            parts,
            a.draws,
            a.seed,
            a.sample_top,
            a.temperature,
            a.extra_prior,
            batch=a.batch,
            keep=keep,
        )
        geometry(q, raw + samples)
    if not raw:
        raise ValueError("No result for eligible frame")
    anchors = nearest(q, parts, len(parts))
    pool = raw + samples + anchors
    estimate(scorer, q, pool)
    if any(not np.isfinite([c["full"], c["low"]]).all() for c in pool):
        raise ValueError("Invalid prediction")
    return raw, samples, anchors


def evaluate(q, task, plans, keep, prior=None, prefix=""):
    memo = {}
    if prior is not None:
        # Only reuse scores after regenerating every shortlist independently.
        # Reject any changes in candidate order, physics inputs or selection.
        for name, candidates in plans.items():
            old = prior[prefix + name]
            if len(candidates) != old["cost"]:
                raise ValueError("Recovered shortlist length changed")
            if "selected" in old:
                for c, v in zip(candidates, old["selected"], strict=True):
                    if c != {k: x for k, x in v.items() if k != "rho"}:
                        raise ValueError("Recovered proposal changed")
                    memo[tuple(c["anchors"])] = v["rho"]
    out = {
        name: summarize_candidates(
            q, v, task, memo, keep=keep or name in {"combined", "balanced", "local"}
        )
        for name, v in plans.items()
    }
    if abs(out["base"]["beam"] - out["rank"]["beam"]) > 1.0e-5:
        raise ValueError("Permuting the same hypotheses changed the maximum")
    return out


def previous(path):
    if path:
        with path.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                yield json.loads(line)


@torch.no_grad()
def run(a):
    torch.manual_seed(a.seed)
    model, ckpt = load_mixed(a.model, a.device) if a.model else (None, dict(splits=None))
    scorer = load_scorer(a.quality, a.device)
    tasks = {d: [task_for(d, e) for e in (False, True)] for d in a.data}
    if model is not None and any(ckpt["tasks"][d] != tasks[d][0] for d in a.data):
        raise ValueError("Unexpected task")
    if a.redecode and (model is None or not model.conditional):
        raise ValueError("Re-decoding is only meaningful with a conditional generator")
    a.out.mkdir(exist_ok=True, parents=True)
    dest = a.out / "metrics.jsonl"
    pools = a.out / "pools.jsonl.gz"
    if dest.exists():
        raise ValueError("Use a fresh output directory")
    start = time.monotonic()
    budget = a.top * a.beam
    rows = []
    old = previous(a.recover)
    recovered = 0
    signature = dict(
        tasks=tasks, model=digest(a.model) if a.model else None, quality=digest(a.quality)
    )
    protocol = a.out / "protocol.json"
    if PROFILE != "standard":
        signature.update(catalog=PROFILE)
    if protocol.exists() and json.loads(protocol.read_text()) != signature:
        raise ValueError("Changed model or task")
    protocol.write_text(json.dumps(signature, indent=2))
    if a.recover and a.recover.resolve() == dest.with_suffix(".tmp").resolve():
        raise ValueError("Preserve the previous partial results in a separate file")
    with (
        dest.with_suffix(".tmp").open("w") as f,
        gzip.open(pools.with_suffix(".tmp"), "wt", compresslevel=2) as g,
    ):
        for i, (data, obs, pair) in enumerate(frames(a.data, a.split, ckpt["splits"], a.limit), 1):
            task, tight = tasks[data]
            for profile, q in queries(obs, task, pair):
                parts = proposals(q, a.partitions, a.seed) if q is not None else []
                pools1 = generate(model, scorer, q, parts, a)
                alt = q
                pools2 = pools1
                if a.redecode and q is not None:
                    alt = query(q, tight, profile, pair)
                    pools2 = generate(model, scorer, alt, parts, a)
                # Pick every method's shortlist before the first physical solve.
                primary = shortlist(*pools1, "full", budget, a.controls)
                matched = shortlist(*pools2, "low", budget, a.controls)
                base = dict(dataset=data, profile=profile, meta=obs["meta"])
                g.write(
                    json.dumps(
                        dict(**base, raw_pool=pools1, alt_pool=pools2 if a.redecode else None),
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
                prev = next(old, None)
                if prev is not None:
                    if not all(prev[k] == v for k, v in base.items()):
                        raise ValueError("Previous data do not align")
                    recovered += 1
                out = evaluate(q, task, primary, a.keep_all, prev["out"] if prev else None)
                other = evaluate(
                    alt, tight, matched, a.keep_all, prev["out"] if prev else None, "low_"
                )
                out.update({"low_" + k: v for k, v in other.items()})
                if alt is q and other["base"]["beam"] > out["base"]["beam"] + 1.0e-5:
                    raise ValueError(
                        "Tightening load limits on identical plans improved the optimum"
                    )
                row = dict(**base, T_world_from_object=obs["pose"].tolist(), out=out)
                if prev is not None and row != prev:
                    raise ValueError("Recovered summary differs")
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                # Discard selected tuples and joint angles after streaming to disk.
                for v in row["out"].values():
                    for key in ("selected", "gripper", "tips_xyz_m", "tips_normal"):
                        v.pop(key, None)
                rows.append(row)
            if i == 1 or i % 25 == 0:
                print(i, data, round(time.monotonic() - start, 2), "s", flush=True)
    dest.with_suffix(".tmp").replace(dest)
    pools.with_suffix(".tmp").replace(pools)
    stats = summarize(rows)
    info = dict(
        schema=VERSION,
        catalog=PROFILE,
        options=vars(a),
        tasks=tasks,
        stats=stats,
        recovered=recovered,
        seconds=round(time.monotonic() - start, 2),
        checkpoint_sha256=digest(a.model) if a.model else None,
        quality_sha256=digest(a.quality),
    )
    (a.out / "summary.json").write_text(json.dumps(info, indent=2, default=str))
    for k, models in stats.items():
        if not k.endswith("/all"):
            continue
        for method, d in models.items():
            print(
                k,
                method,
                *[
                    round(d["combined"][x], 4) if d["combined"][x] is not None else None
                    for x in (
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
    generator = p.add_mutually_exclusive_group(required=True)
    generator.add_argument("--model", type=Path)
    generator.add_argument(
        "--regions-only", action="store_true", help="Ablation without the learned PRN and CAN"
    )
    p.add_argument("--quality", type=Path, default=RUN / "quality/score.best.pt")
    p.add_argument("--data", nargs="+", choices=["hot3d", "arctic"], default=["hot3d", "arctic"])
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--partitions", type=int, default=8)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--sample-top", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.15)
    p.add_argument("--extra-prior", type=float, default=20.0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--keep-all", action="store_true")
    p.add_argument("--redecode", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--recover", type=Path, help="Recompute all proposals and reuse verified partial LP results"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.split == "test" and (a.data != ["hot3d"] or a.limit):
        p.error("Only full reserved HOT3D evaluation is supported")
    if (
        min(a.partitions, a.beam, a.top, a.draws, a.sample_top, a.temperature, a.batch) <= 0
        or a.extra_prior < 0
    ):
        p.error("Unexpected settings")
    run(a)
