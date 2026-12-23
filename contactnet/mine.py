"""Add policy-generated, LP-verified point-contact tuples to training observations only."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import torch

from .data import surface, NORMAL_WEIGHT
from .decoding import draw, estimate, select
from .experiment import create_model, labeled
from .quality import load_scorer
from .teacher import group_dist, LABEL_VERSION, score

ROOT = Path(__file__).resolve().parents[1]


def propose(q, groups, model, scorer, config, options):
    """Draw independently of the original teacher choices, with a per-grouping quota."""
    parts = [g["part"] for g in groups]
    pool = draw(
        model,
        q,
        parts,
        options.draws,
        config["seed"],
        len(parts),
        options.temperature,
        options.extra_prior,
    )
    estimate(q, pool, config["task"], scorer)
    by_part = {tuple(p): [] for p in parts}
    distances = {k: group_dist(q, k) for k in by_part}
    for c in pool:
        key = tuple(c["part"])
        c["distance"] = float(distances[key][range(len(q["profile"])), c["anchors"]].mean())
        by_part[key].append(c)
    additions = []
    for g in groups:
        old = {tuple(sorted(t["anchors"])) for t in g["tuples"]}
        novel = [c for c in by_part[tuple(g["part"])] if tuple(sorted(c["anchors"])) not in old]
        chosen = select(novel, options.keep, options.penalty, deduplicate=True)
        additions.append([c["anchors"] for c in chosen])
    return additions


def verify(root, meta, profile, groups, additions, task):
    """Worker receives integer anchor IDs only, never predicted margins."""
    surf = surface(root / "objects" / f"obj_{meta['object_id']:06d}.npz")
    if surf["fingerprint"] != meta["surface"] or set(profile) != {"P"}:
        raise ValueError("Need the same surface and a point-contact profile")
    q = dict(surf=surf, profile=profile, sites={})
    memo = {}
    for g, ids in zip(groups, additions, strict=True):
        for anchors in ids:
            key = tuple(anchors)
            if key not in memo:
                memo[key] = score(q, anchors, task)
            margin = memo[key]
            g["tuples"].append(
                dict(anchors=anchors, feasible=margin is not None, rho=margin, source="policy")
            )
    return dict(meta=meta, profile=profile, candidates=groups)


@torch.no_grad()
def run(args):
    if args.out.resolve() == args.labels.resolve():
        raise ValueError("Choose a new directory for enriched labels")
    with (args.labels / "train.jsonl").open() as stream:
        cfg = json.loads(next(stream))
    with (args.labels / "val.jsonl").open() as stream:
        if json.loads(next(stream)) != cfg:
            raise ValueError("Inconsistent source headers")
    state = torch.load(args.init, map_location="cpu", weights_only=True)
    if (
        cfg.get("version") != LABEL_VERSION
        or cfg.get("normal_weight") != NORMAL_WEIGHT
        or state["details"] != cfg
        or "train_enrichment" in cfg
    ):
        raise ValueError("Need matching original labels and proposal checkpoint")
    split = dict(test_people=[], test_objects=[])
    split.update(cfg["split"])
    settings = SimpleNamespace(
        **split,
        command="predict",
        init=args.init,
        device=args.device,
        labels=args.labels,
        data=args.data,
    )
    model = create_model(settings).eval()
    scorer = load_scorer(args.quality, cfg["task"], cfg["split"], args.device)
    enriched = dict(
        cfg,
        train_enrichment=dict(
            model_sha256=sha256(args.init.read_bytes()).hexdigest(),
            quality_sha256=sha256(args.quality.read_bytes()).hexdigest(),
            draws=args.draws,
            per_partition=args.keep,
            temperature=args.temperature,
            extra_prior=args.extra_prior,
            penalty=args.penalty,
        ),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    train = args.out / "train.jsonl"
    val = args.out / "val.jsonl"
    pending = deque()
    counts = Counter()
    start = time.monotonic()
    with (
        train.with_suffix(".tmp").open("w") as stream,
        ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool,
    ):
        stream.write(json.dumps(enriched) + "\n")

        def collect():
            row = pending.popleft().result()
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            counts["rows"] += 1
            for g in row["candidates"]:
                for t in g["tuples"]:
                    if t.get("source") == "policy":
                        counts["new"] += 1
                        counts["new_feasible"] += int(t["feasible"])
            if counts["rows"] == 1 or counts["rows"] % 200 == 0:
                print(dict(counts), round(time.monotonic() - start, 1), "s", flush=True)

        for q, groups in labeled(settings, "train", None):
            ids = propose(q, groups, model, scorer, cfg, args)
            pending.append(
                pool.submit(verify, args.data, q["meta"], q["profile"], groups, ids, cfg["task"])
            )
            if len(pending) >= 3 * args.workers:
                collect()
        while pending:
            collect()
    if not counts["new"]:
        raise ValueError("No new candidates")
    with (args.labels / "val.jsonl").open("rb") as src, val.with_suffix(".tmp").open("wb") as dst:
        src.readline()
        dst.write((json.dumps(enriched) + "\n").encode())
        shutil.copyfileobj(src, dst)
    train.with_suffix(".tmp").replace(train)
    val.with_suffix(".tmp").replace(val)
    print(dict(counts), round(time.monotonic() - start, 1), "s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "processed/hot3d")
    for key in ("labels", "init", "quality", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--draws", type=int, default=192)
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--temperature", type=float, default=1.15)
    p.add_argument("--extra-prior", type=float, default=6.0)
    p.add_argument("--penalty", type=float, default=4.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    opts = p.parse_args()
    if (
        min(opts.draws, opts.keep, opts.workers, opts.temperature) <= 0
        or min(opts.extra_prior, opts.penalty) < 0
    ):
        p.error("Invalid mining parameters")
    run(opts)
