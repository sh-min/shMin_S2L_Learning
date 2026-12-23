"""Decode without teacher records. Re-score the proposed tuples using the LP."""

import json
from collections import Counter
from itertools import islice

from .data import examples, observation, split_paths, clip
from .experiment import create_model, load_task, split_spec
from .teacher import condition, proposals, score
from .quality import load_scorer
from .decoding import decode


def predict(args):
    task = load_task(args.task)
    net = create_model(args).eval()
    scorer = (
        load_scorer(args.quality, task, split_spec(args), args.device) if args.quality else None
    )
    if args.clip is not None:
        item = (args.clip, args.row)
        data = clip(args.data / args.clip)
        if "joint_angle_rad" in data:
            r = args.row // 2 * 2
            if data["active_mask"][r : r + 2].any(1).all():
                item = (args.clip, r, "hinge")
        items = [observation(args.data, item)]
    else:
        paths = split_paths(args.data, args.val_people, args.test_people)
        val = examples(
            args.data,
            paths["val"],
            True,
            args.val_objects,
            args.mode,
            args.stride,
            args.seed,
            args.min_units,
            per_clip=1,
        )
        items = islice(val, args.samples)
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "predictions.jsonl"
    counts = Counter()
    with path.with_suffix(".tmp").open("w") as stream:
        for obs in items:
            for profile in task["profiles"]:
                if obs["inputs"]["active"].sum() < len(profile):
                    continue
                q = condition(obs, task, profile)
                if q is None:
                    continue
                parts = proposals(q, args.partitions, args.seed)
                candidates = decode(
                    net,
                    q,
                    parts,
                    task,
                    scorer,
                    beam=args.beam,
                    top=args.top,
                    seed=args.seed,
                    draws=args.draws,
                    temperature=args.temperature,
                    extra_prior=args.extra_prior,
                    penalty=args.penalty,
                    sample_top=args.sample_top,
                    guarded=args.guarded,
                    reserve_near=args.reserve_near,
                    distance_limit_mm=args.distance_limit_mm,
                )
                for proposal in candidates:
                    ids = proposal["anchors"]
                    margin = score(q, ids, task, proposal["part"])
                    if "joint" in q:
                        proposal["links"] = q["point_link"][ids].tolist()
                    proposal.update(
                        rho=margin,
                        feasible=margin is not None,
                        xyz_m=q["surf"]["xyz"][ids].tolist(),
                        outward_normal=q["surf"]["normal"][ids].tolist(),
                        sites=[
                            q["sites"][j] if typ == "G" else None for typ, j in zip(profile, ids)
                        ],
                    )
                valid = [j for j, c in enumerate(candidates) if c["feasible"]]
                winner = max(valid, key=lambda j: candidates[j]["rho"], default=None)
                near = [
                    j for j in valid if candidates[j]["max_distance_mm"] <= args.distance_limit_mm
                ]
                near_winner = max(near, key=lambda j: candidates[j]["rho"], default=None)
                counts[profile] += 1
                counts[profile + "_feasible"] += int(bool(valid))
                result = dict(
                    meta=q["meta"],
                    profile=profile,
                    task=task,
                    search=dict(
                        seed=args.seed,
                        partitions=args.partitions,
                        top=args.top,
                        beam=args.beam,
                        quality=str(args.quality) if args.quality else None,
                        draws=args.draws,
                        temperature=args.temperature,
                        extra_prior=args.extra_prior,
                        penalty=args.penalty,
                        sample_top=args.sample_top,
                        guarded=args.guarded,
                        reserve_near=args.reserve_near,
                        distance_limit_mm=args.distance_limit_mm,
                    ),
                    T_world_from_object=q["pose"].tolist(),
                    joint={k: v.tolist() for k, v in q["joint"].items()} if "joint" in q else None,
                    candidates=candidates,
                    best_feasible_index=winner,
                    best_near_feasible_index=near_winner,
                )
                stream.write(json.dumps(result, allow_nan=False) + "\n")
    if not counts:
        raise ValueError("No eligible object rows and profiles")
    path.with_suffix(".tmp").replace(path)
    print(path, dict(counts))
