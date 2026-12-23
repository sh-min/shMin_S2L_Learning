"""Add independently selected single-hand HOT3D clips to the existing training set.

Only the single-hand training rows are enriched. Both validation sources are
preserved verbatim after their header. The private data is never opened.
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import torch
from .data import NORMAL_WEIGHT
from .experiment import create_model, labeled
from .teacher import LABEL_VERSION, validate
from .quality import load_scorer
from .mine import propose, verify

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "runs/hot3d_study"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def header(folder):
    with (folder / "train.jsonl").open() as stream:
        a = json.loads(next(stream))
    with (folder / "val.jsonl").open() as stream:
        b = json.loads(next(stream))
    if a != b or a.get("version") != LABEL_VERSION or a.get("normal_weight") != NORMAL_WEIGHT:
        raise ValueError("Inconsistent or obsolete label settings")
    validate(a["task"])
    return a


def check_record(row, split, config, seen):
    if split not in ("train", "val"):
        raise ValueError("Unexpected split")
    m = row["meta"]
    p = row["profile"]
    k = m["clip"], m["row"], p
    if k in seen or p not in ("PPP", "PPPP"):
        raise ValueError("Duplicate label or wrong profile")
    spec = config["split"]
    hold = split == "val"
    for field, key in (("people", "participant"), ("objects", "object_id")):
        if m[key] in spec["test_" + field] or (m[key] in spec["val_" + field]) != hold:
            raise ValueError("Split leakage")
    if not row["candidates"]:
        raise ValueError("Empty partition list")
    for group in row["candidates"]:
        if (
            len(group["part"]) != 12
            or set(group["part"]) - {-1} != set(range(len(p)))
            or not group["tuples"]
        ):
            raise ValueError("Invalid partition")
        for c in group["tuples"]:
            if (
                len(c["anchors"]) != len(p)
                or len(set(c["anchors"])) != len(p)
                or any(not isinstance(i, int) or not 0 <= i < 2048 for i in c["anchors"])
                or c["feasible"] != (c["rho"] is not None)
            ):
                raise ValueError("Invalid tuple")
            if c["feasible"] and not 0 <= c["rho"] < 1000:
                raise ValueError("Invalid static score")
    seen.add(k)


@torch.inference_mode()
def build(args):
    torch.manual_seed(3)
    base = header(args.base)
    single = header(args.single)
    if (
        base["mode"] != "both"
        or single["mode"] != "single-per-object"
        or "train_enrichment" in single
    ):
        raise ValueError("Expected the bimanual source plus a fresh single-hand set")
    for k in ("split", "task", "partitions", "trials", "seed", "stride"):
        if base[k] != single[k]:
            raise ValueError("Different evaluation settings: " + k)
    if args.out.resolve() in (args.base.resolve(), args.single.resolve()):
        raise ValueError("Source directory")
    args.out.mkdir(exist_ok=True, parents=True)
    state = torch.load(args.init, map_location="cpu", weights_only=True)
    if (
        state["details"] != base
        or state["split"] != base["split"]
        or state["options"]["command"] != "fit"
    ):
        raise ValueError("Model is not the expected bimanual checkpoint")
    del state
    opts = SimpleNamespace(
        **base["split"],
        init=args.init,
        command="predict",
        labels=args.single,
        device=args.device,
        data=args.data,
    )
    net = create_model(opts).eval()
    scorer = load_scorer(args.quality, base["task"], base["split"], args.device)
    sources = {
        k: {s: sha(d / (s + ".jsonl")) for s in ("train", "val")}
        for k, d in [("both", args.base), ("single", args.single)]
    }
    config = dict(
        base,
        mode="both-and-single",
        single=single,
        source_digests=sources,
        single_enrichment=dict(
            model_sha256=sha(args.init),
            quality_sha256=sha(args.quality),
            draws=args.draws,
            per_partition=args.keep,
            extra_prior=args.extra_prior,
            temperature=args.temperature,
            penalty=args.penalty,
            device=args.device,
        ),
    )
    cache = args.out / "single-cache.jsonl"
    saved = {}
    if cache.exists():
        with cache.open() as fp:
            if json.loads(next(fp)) != config:
                raise ValueError("Cache settings changed")
            for line in fp:
                v = json.loads(line)
                k = v["meta"]["clip"], v["meta"]["row"], v["profile"]
                if k in saved:
                    raise ValueError("Duplicate cache item")
                saved[k] = v
    counts = Counter()
    seen = set()
    start = time.monotonic()
    for split in ("train", "val"):
        dest = args.out / (split + ".jsonl")
        with dest.with_suffix(".tmp").open("w") as dst:
            dst.write(json.dumps(config) + "\n")
            for name, d in [("both", args.base), ("single", args.single)]:
                if name == "single" and split == "train":
                    continue
                with (d / (split + ".jsonl")).open() as src:
                    next(src)
                    for line in src:
                        r = json.loads(line)
                        check_record(r, split, config, seen)
                        counts[split + "_" + name + "_" + r["profile"]] += 1
                        dst.write(line)
            if split == "train":
                fresh = not cache.exists()
                with cache.open("a") as log:
                    if fresh:
                        log.write(json.dumps(config) + "\n")
                    for i, (q, groups) in enumerate(labeled(opts, "train", None), 1):
                        m = q["meta"]
                        key = m["clip"], m["row"], q["profile"]
                        item = saved.pop(key, None)
                        if item is None:
                            ids = propose(q, groups, net, scorer, single, args)
                            item = verify(args.data, m, q["profile"], groups, ids, base["task"])
                            log.write(
                                json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n"
                            )
                            log.flush()
                        elif item["meta"] != m:
                            raise ValueError("Observation changed")
                        check_record(item, split, config, seen)
                        counts["train_single_" + q["profile"]] += 1
                        for g in item["candidates"]:
                            for t in g["tuples"]:
                                if t.get("source") == "policy":
                                    counts["new"] += 1
                                    counts["new_feasible"] += int(t["feasible"])
                        dst.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
                        if i == 1 or i % 50 == 0:
                            print(
                                i,
                                counts["new"],
                                counts["new_feasible"],
                                round(time.monotonic() - start, 2),
                                flush=True,
                            )
        if saved:
            raise ValueError("Extra cached training rows")
    if not counts["new_feasible"]:
        raise ValueError("No useful new examples")
    for s in ("train", "val"):
        (args.out / (s + ".tmp")).replace(args.out / (s + ".jsonl"))
    provenance = dict(
        counts=counts,
        seconds=time.monotonic() - start,
        config=config,
        sha256={s: sha(args.out / (s + ".jsonl")) for s in ("train", "val")},
    )
    (args.out / "summary.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(dict(counts), round(provenance["seconds"], 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k, folder in [
        ("data", ROOT / "processed/hot3d"),
        ("base", STUDY / "mined"),
        ("single", STUDY / "single_labels"),
        ("init", STUDY / "prn_stats/fit.best.pt"),
        ("quality", STUDY / "quality/quality.best.pt"),
        ("out", STUDY / "single_mix"),
    ]:
        p.add_argument("--" + k, type=Path, default=folder)
    p.add_argument("--device", default="cpu")
    p.add_argument("--draws", type=int, default=96)
    p.add_argument("--keep", type=int, default=4)
    p.add_argument("--extra-prior", type=float, default=3.0)
    p.add_argument("--temperature", type=float, default=1.2)
    p.add_argument("--penalty", type=float, default=2.0)
    o = p.parse_args()
    if min(o.draws, o.keep, o.temperature) <= 0 or min(o.extra_prior, o.penalty) < 0:
        p.error("Invalid mining settings")
    build(o)
