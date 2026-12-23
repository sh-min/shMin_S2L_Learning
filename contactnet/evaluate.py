"""Paired evaluation on held-out observations. Candidate generation never receives labels."""

import argparse
import json
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import time
import numpy as np
import torch
from .data import observation, example_keys, split_paths
from .decoding import draw, geometry, estimate, select
from .experiment import create_model
from .quality import load_scorer
from .teacher import score, proposals, condition, validate

ROOT = Path(__file__).resolve().parents[1]


def cohort_config(cfg, cohort=None):
    """Project a mixed HOT3D header onto one of the recorded validation protocols."""
    if cohort is None:
        if cfg["mode"] == "both-and-single":
            raise ValueError("Specify a HOT3D cohort for mixed training")
        return cfg
    if cfg.get("dataset") == "arctic_p1" or cohort not in ("both", "single-per-object"):
        raise ValueError("Invalid HOT3D evaluation cohort")
    if cfg["mode"] == "both-and-single":
        if cohort == "single-per-object":
            single = cfg["single"]
            if single["mode"] != cohort or any(
                single[k] != cfg[k] for k in ("split", "task", "partitions", "seed", "stride")
            ):
                raise ValueError("Conflicting single-hand protocol")
            return single
        cfg = {
            k: v
            for k, v in cfg.items()
            if k not in ("single", "source_digests", "single_enrichment")
        }
    elif cfg["mode"] != cohort:
        # Match the two frozen HOT3D protocols even for the earlier checkpoint.
        limits = {"single-per-object": (3, 1), "both": (4, 4)}
        minimum, per_clip = limits[cohort]
        cfg = dict(cfg, min_units=minimum, per_clip=per_clip)
    return dict(cfg, mode=cohort)


def observations(root, cfg, split):
    spec = cfg["split"]
    people = spec[split + "_people"]
    objects = spec[split + "_objects"]
    paths = split_paths(root, spec["val_people"], spec.get("test_people", []))[split]
    keys = example_keys(
        root,
        paths,
        True,
        objects,
        cfg["mode"],
        cfg["stride"],
        cfg["seed"],
        cfg["min_units"],
        cfg["per_clip"],
    )
    for key in keys:
        obs = observation(root, key)
        if (objects and obs["meta"]["object_id"] not in objects) or obs["meta"][
            "participant"
        ] not in people:
            raise ValueError("Incorrect population")
        yield obs


def physical_summary(q, task, candidates, memo):
    # Each method selects its shortlist before any calls to score. Cache shared
    # tuples across metrics only, for efficient paired comparisons.
    values = []
    for c in candidates:
        key = tuple(c["anchors"])
        if key not in memo:
            memo[key] = score(q, key, task, c.get("part"))
        values.append(memo[key])
    valid = [i for i, v in enumerate(values) if v is not None]
    best = max(valid, key=lambda i: values[i], default=None)
    j = best if best is not None else 0
    top = candidates[0]
    return dict(
        top1=values[0] or 0.0,
        support1=int(values[0] is not None),
        beam=values[j] or 0.0,
        support=int(bool(valid)),
        d1=top["distance_mm"],
        positive=int(bool(valid) and values[j] > 0.0),
        unit_box=int(bool(valid) and values[j] >= 1.0),
        dbest=candidates[j]["distance_mm"],
        maxmm=candidates[j]["max_distance_mm"],
        cost=len(values),
        best=best,
        selected=[dict(**c, rho=v) for c, v in zip(candidates, values)],
    )


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for name, m in row["out"].items():
            groups[(name, row["profile"])].append(m)
    stats = {}
    for (method, p), items in groups.items():
        mean = {
            k: round(float(np.mean([item[k] for item in items])), 6)
            for k in ("top1", "support1", "beam", "support", "d1", "dbest", "maxmm", "cost")
        }
        mean["positive"] = round(float(np.mean([item["beam"] > 0 for item in items])), 6)
        mean["unit_box"] = round(float(np.mean([item["beam"] >= 1 for item in items])), 6)
        stats.setdefault(method, {})[p] = dict(queries=len(items), **mean)
    return stats


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "processed/hot3d")
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--quality", type=Path)
    parser.add_argument(
        "--arctic",
        type=Path,
        help="Cross-domain evaluation. Read only the ARCTIC protocol header, never targets.",
    )
    parser.add_argument(
        "--source-hot3d",
        action="store_true",
        help="Check retention on the recorded HOT3D source validation protocol",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--cohort", choices=["both", "single-per-object"])
    parser.add_argument("--draws", type=int, nargs="*", default=[])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--extra-prior", type=float, default=0.0)
    parser.add_argument("--penalty", type=float, default=0.0)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--top", type=int, default=2)
    parser.add_argument("--sample-top", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.quality and (args.draws or args.controls):
        parser.error("Candidate sampling comparisons require a compatible scorer")
    if (
        any(d <= 0 for d in args.draws)
        or min(args.beam, args.top, args.sample_top, args.temperature) <= 0
        or min(args.extra_prior, args.penalty) < 0
    ):
        parser.error("Invalid evaluation settings")
    ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
    cfg = ckpt["details"]
    spec = dict(test_people=[], test_objects=[])
    spec.update(ckpt["split"])
    if args.arctic:
        with (args.arctic / "train.jsonl").open() as stream:
            external = json.loads(stream.readline())
        if external.get("dataset") != "arctic_p1" or args.split != "val":
            raise ValueError("External evaluation supports ARCTIC P1 validation only")
        if ckpt.get("articulated", False) and cfg != external:
            raise ValueError("ARCTIC evaluation protocol differs from training")
        cfg = external
    if args.source_hot3d:
        source = ckpt["options"].get("source_hot3d")
        if not source or args.arctic or args.split != "val":
            raise ValueError(
                "Source retention requires an adapted model and the original validation split"
            )
        cfg = source["config"]
    if args.cohort and (args.arctic or args.source_hot3d):
        parser.error("Cohort override requires direct HOT3D evaluation")
    cfg = cohort_config(cfg, args.cohort)
    task = cfg["task"]
    if args.split == "test" and not cfg["split"].get("test_people"):
        parser.error("This checkpoint has no reserved test population")
    validate(task)
    net = create_model(
        SimpleNamespace(**spec, command="predict", init=args.init, device=args.device)
    ).eval()
    scorer = load_scorer(args.quality, task, cfg["split"], args.device) if args.quality else None
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    start = time.monotonic()
    export = args.out / "metrics.jsonl"
    with export.with_suffix(".tmp").open("w") as stream:
        for i, obs in enumerate(observations(args.data, cfg, args.split)):
            if args.limit and i >= args.limit:
                break
            for p in task["profiles"]:
                if obs["inputs"]["active"].sum() < len(p):
                    continue
                q = condition(obs, task, p)
                parts = proposals(q, cfg["partitions"], cfg["seed"])
                raw = net.predict(q, parts, args.beam, args.top)
                budget = len(raw)
                extra = draw(
                    net,
                    q,
                    parts,
                    max(args.draws, default=0),
                    cfg["seed"],
                    args.sample_top,
                    args.temperature,
                    args.extra_prior,
                )
                pool = raw + extra
                geometry(q, pool)
                methods = {"base": raw}
                if scorer:
                    estimate(q, pool, task, scorer)
                    methods["rank"] = select(raw, budget, args.penalty)
                for draws in args.draws:
                    methods[f"sample{draws}"] = select(
                        pool[: budget + draws], budget, args.penalty, deduplicate=True
                    )
                if args.controls:
                    methods["guarded"] = select(
                        pool, budget, args.penalty, deduplicate=True, guarded=True
                    )
                    methods["probability"] = select(
                        pool, budget, deduplicate=True, method="probability"
                    )
                    methods["diverse"] = select(
                        raw[:1] + extra + raw[1:], budget, deduplicate=True, method="given"
                    )
                memo = {}
                out = {
                    name: physical_summary(q, task, candidates, memo)
                    for name, candidates in methods.items()
                }
                row = dict(meta=q["meta"], profile=p, out=out)
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                rows.append(row)
            if i == 0 or (i + 1) % 50 == 0:
                print(i + 1, "observations", round(time.monotonic() - start, 2), "s", flush=True)
    if not rows:
        raise ValueError("No observations")
    export.with_suffix(".tmp").replace(export)
    summary = summarize(rows)
    info = dict(args=vars(args), config=cfg, stats=summary, seconds=time.monotonic() - start)
    if cfg.get("dataset") == "arctic_p1":
        info["scenes"] = {
            k: summarize([r for r in rows if r["meta"]["scene"] == k])
            for k in ("single_link", "hinge")
        }
    (args.out / "summary.json").write_text(json.dumps(info, default=str, indent=2))
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
