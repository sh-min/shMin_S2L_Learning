"""Label-free generation and common LP validation for the mixed interface."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import time
import numpy as np
import torch

from .data import observation
from .pinch import (
    PROFILE,
    ROOT,
    VERSION,
    task_for,
    registry,
    attach,
    query,
    canonical_profile,
    export_grasp,
    digest,
)
from .pinch_teacher import RUN, check_split
from .pinch_model import initialize, load_mixed
from .teacher import proposals, group_dist, eligible, score
from .decoding import geometry


def nearest(q, parts, budget=8):
    """One local solution per assignment. No supervision or quality predictions."""
    out = []
    for p in parts:
        d = group_dist(q, p)
        ids = []
        for i, cost in enumerate(d):
            valid = eligible(q, i, ids, p)
            if not valid.any():
                raise ValueError("No eligible completion")
            ids.append(int(np.argmin(np.where(valid, cost, np.inf))))
        out.append(dict(part=p, anchors=ids))
    geometry(q, out)
    return sorted(out, key=lambda c: c["distance"])[:budget]


def summarize_candidates(q, candidates, task, memo=None, keep=True):
    if not candidates:
        return dict(
            top1=0.0,
            support1=0,
            beam=0.0,
            support=0,
            positive=0,
            unit_box=0,
            dbest=None,
            gdist=None,
            maxmm=None,
            within10=0,
            rho10=0.0,
            cost=0,
            best=None,
            selected=[],
        )
    if memo is None:
        memo = {}
    vals = []
    for c in candidates:
        key = tuple(c["anchors"])
        if key not in memo:
            memo[key] = score(q, key, task, c["part"])
        vals.append(memo[key])
    best = max((i for i, y in enumerate(vals) if y is not None), default=None, key=lambda i: vals[i])
    winner = best if best is not None else 0
    chosen = candidates[winner]
    mask = np.array(chosen["part"])[q["slot"]] == 0
    x = q["surf"]["points"][chosen["anchors"][0], :3]
    d = float(np.linalg.norm(q["x"][mask] - x, axis=1).min() * q["surf"]["radius"] * 1000)
    near = [v for c, v in zip(candidates, vals) if v is not None and c["max_distance_mm"] <= 10.0]
    result = dict(
        top1=vals[0] or 0.0,
        support1=int(vals[0] is not None),
        beam=vals[winner] or 0.0,
        support=int(best is not None),
        positive=int((vals[winner] or 0) > 0.0),
        unit_box=int((vals[winner] or 0) >= 1.0),
        dbest=chosen["distance_mm"],
        gdist=d,
        maxmm=chosen["max_distance_mm"],
        within10=int(bool(near)),
        rho10=max(near, default=0.0),
        cost=len(candidates),
        best=best,
        assignment=canonical_profile(chosen["part"]),
    )
    if keep:
        result["selected"] = [dict(c, rho=v) for c, v in zip(candidates, vals)]
        result["gripper"] = export_grasp(q, chosen["anchors"][0])
        ids = chosen["anchors"][1:]
        result["tips_xyz_m"] = q["surf"]["xyz"][ids].tolist()
        result["tips_normal"] = q["surf"]["normal"][ids].tolist()
    return result


def averages(rows):
    """Zero margin and unsupported for missing grasps. Distances require a returned pose."""
    stats = dict(queries=len(rows), available=sum(r["cost"] > 0 for r in rows))
    for k in (
        "top1",
        "support1",
        "beam",
        "support",
        "positive",
        "unit_box",
        "within10",
        "rho10",
        "dbest",
        "gdist",
        "maxmm",
        "cost",
    ):
        values = [r[k] for r in rows if r[k] is not None]
        stats[k] = float(np.mean(values)) if values else None
    stats["assignments"] = dict(Counter(r.get("assignment", "none") for r in rows))
    return stats


def summarize(rows):
    result = {}
    for domain in ("hot3d", "arctic"):
        subset = [r for r in rows if r["dataset"] == domain]
        if not subset:
            continue
        for scene in (["all", "hinge", "single_link"] if domain == "arctic" else ["all"]):
            group = [r for r in subset if scene == "all" or r["meta"]["scene"] == scene]
            if not group:
                continue
            result[domain + "/" + scene] = {}
            for method in group[0]["out"]:
                result[domain + "/" + scene][method] = {}
                for p in ("GPP", "GPPP", "combined"):
                    m = [r["out"][method] for r in group if p == "combined" or r["profile"] == p]
                    if m:
                        result[domain + "/" + scene][method][p] = averages(m)
    return result


def check_inputs(datasets, subset, splits):
    for data in datasets:
        h, recs = registry(data, subset)
        if splits is not None and h["people_objects"] != splits[data]:
            raise ValueError("Training and evaluation splits differ")
        yield data, h, recs


def frames(datasets, split, splits, limit=None):
    for data, hd, records in check_inputs(datasets, split, splits):
        for i, (key, record) in enumerate(records.items()):
            if limit and i >= limit:
                break
            obs = observation(ROOT / "processed" / data, key)
            check_split(obs["meta"], hd)
            pair = attach(obs, hd, record)
            yield data, obs, pair


def queries(obs, task, pair):
    for profile in task["mixed_profiles"]:
        q = query(obs, task, profile, pair) if pair is not None else None
        yield profile, q
        if q is not None:
            obs = q


@torch.no_grad()
def run(a):
    torch.manual_seed(a.seed)
    if a.model is not None:
        model, ckpt = load_mixed(a.model, a.device)
        splits = ckpt["splits"]
        name = "mixed"
    elif a.initial:
        model, splits = initialize(a.initial, a.device)
        model.eval()
        name = "initial"
    else:
        model = None
        splits = None
        name = "nearest"
    a.out.mkdir(exist_ok=True, parents=True)
    dest = a.out / "metrics.jsonl"
    start = time.monotonic()
    rows = []
    tasks = {data: task_for(data) for data in a.data}
    even = {data: task_for(data, True) for data in a.data}
    if a.model is not None and any(tasks[d] != ckpt["tasks"][d] for d in a.data):
        raise ValueError("Mechanics of the training checkpoint changed")
    with dest.with_suffix(".tmp").open("w") as f:
        for i, (data, obs, pair) in enumerate(frames(a.data, a.split, splits, a.limit), 1):
            task = tasks[data]
            for profile, q in queries(obs, task, pair):
                candidates = []
                if q is not None:
                    parts = proposals(q, a.partitions, a.seed)
                    if model:
                        candidates = model.predict(q, parts, beam=a.beam, top=a.top)
                        geometry(q, candidates)
                    else:
                        candidates = nearest(q, parts, a.top * a.beam)
                    if not candidates or len(candidates) > a.top * a.beam:
                        raise ValueError("Candidate budget")
                metrics = summarize_candidates(q, candidates, task)
                out = {name: metrics}
                if a.equal:
                    matched = summarize_candidates(q, candidates, even[data])
                    if (
                        matched["beam"] > metrics["beam"] + 1.0e-5
                        or matched["support"] > metrics["support"]
                    ):
                        raise ValueError("Tightening force limits enlarged the feasible set")
                    out["matched"] = matched
                    if model is not None and model.conditional:
                        # Compare rescoring the original plan with actually
                        # reselecting the contacts for the low-force condition.
                        alt = None
                        low = []
                        if q is not None:
                            alt = query(q, even[data], profile, pair)
                            low = model.predict(alt, parts, beam=a.beam, top=a.top)
                            geometry(alt, low)
                        out["adapted_10"] = summarize_candidates(alt, low, even[data])
                row = dict(
                    dataset=data,
                    meta=obs["meta"],
                    profile=profile,
                    out=out,
                    T_world_from_object=obs["pose"].tolist(),
                )
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                rows.append(row)
            if i == 1 or i % 50 == 0:
                print(i, data, round(time.monotonic() - start, 1), "s", flush=True)
    dest.with_suffix(".tmp").replace(dest)
    stats = summarize(rows)
    info = dict(
        schema=VERSION,
        catalog=PROFILE,
        options=vars(a),
        stats=stats,
        tasks=tasks,
        seconds=round(time.monotonic() - start, 1),
        checkpoint_sha256=digest(a.model or a.initial) if model else None,
    )
    (a.out / "summary.json").write_text(json.dumps(info, indent=2, default=str))
    for k, models in stats.items():
        for method, d in models.items():
            print(k, method, d["combined"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--model", type=Path)
    grp.add_argument("--initial", type=Path)
    p.add_argument("--data", nargs="+", choices=["arctic", "hot3d"], default=["hot3d", "arctic"])
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--partitions", type=int, default=8)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--equal", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.split == "test" and a.data != ["hot3d"]:
        p.error("Only HOT3D has a reserved test split")
    run(a)
