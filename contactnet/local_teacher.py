"""Mine physically promising, local point tuples on training frames only.

The batched linear-algebra screen here cannot certify equilibrium. The authoritative
targets always come from score(), including the extra joint equation when applicable.
"""

import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time
import numpy as np

from .data import key, observation
from .teacher import condition, group_dist, generalized, score, search_rng, validate, LABEL_VERSION

ROOT = Path(__file__).resolve().parents[1]


def affine(q, ids, task):
    """Damped minimum-norm response to nominal and disturbance loads, plus a null projector."""
    count, m = ids.shape
    p = q["surf"]["xyz"][ids].astype(float)
    length = float(q["surf"]["radius"])
    # G maps point forces to normalized moment, force, and optional hinge moment.
    base = np.broadcast_to(np.eye(3), (count, m, 3, 3))
    blocks = [np.cross(p[:, :, None] / length, base), base]
    loads = np.column_stack((task["w_ext"], task["ED"])).astype(float)
    if "joint" in q:
        joint = q["joint"]
        h = np.cross(joint["axis"], (p - joint["pivot"]) / length)
        blocks.append((h * q["point_link"][ids][:, :, None])[..., None])
        loads = generalized(loads, joint)
        loads[6] /= length
    loads[:3] /= length
    transpose = np.concatenate(blocks, axis=-1).reshape(count, 3 * m, -1)
    matrix = transpose.transpose(0, 2, 1)
    eye = np.eye(matrix.shape[1])
    # A small regularizer stabilizes degenerate, nearly collinear proposals.
    inverse = transpose @ np.linalg.inv(matrix @ transpose + 1.0e-7 * eye)
    return inverse @ loads, np.eye(3 * m) - inverse @ matrix


def screen(q, ids, task):
    """Estimate how much friction headroom is left after supporting the required force."""
    b, m = ids.shape
    n = q["surf"]["normal"][ids].astype(float)
    responses, projector = affine(q, ids, task)
    cap = task["normal_cap_n"]
    mu = task["mu"] * np.cos(np.pi / 8)
    nominal = responses[:, :, 0].reshape(b, m, 3) / cap
    unit = responses[:, :, 1:].reshape(b, m, 3, -1)
    pressure = np.einsum("bmia,bmi->bma", unit, n)
    lateral = unit - n[:, :, :, None] * pressure[:, :, None]
    demand = mu * abs(pressure).sum(-1) + np.linalg.norm(lateral, axis=2).sum(-1)

    def internal(x):
        return (projector @ x.reshape(b, -1, 1)).reshape(b, m, 3)

    f = nominal + internal(0.6 * n)
    for _ in range(5):
        normal = (f * n).sum(-1, keepdims=True)
        tangent = f - normal * n
        strength = np.linalg.norm(tangent, axis=-1, keepdims=True)
        pressure_target = np.clip(normal, 0.12, 0.88)
        cone = np.minimum(1.0, 0.85 * mu * pressure_target / np.maximum(1.0e-8, strength))
        # Update only the internal-force component, leaving the approximate
        # external equilibrium unchanged.
        f += internal(pressure_target * n + cone * tangent - f)
    normal = (f * n).sum(-1)
    lateral = np.linalg.norm(f - normal[:, :, None] * n, axis=2)
    reserve = (mu * normal - lateral) / np.maximum(0.02, demand)
    capacity = (1 - normal) / np.maximum(0.02, abs(pressure).sum(-1))
    return cap * np.minimum(reserve, capacity).min(1)


def pool(q, part, draws, seed):
    rng = search_rng(q, seed, part)
    d = group_dist(q, part)
    ids = []
    for costs in d:
        order = np.argsort(costs, kind="stable")[:48]
        # Mix a wider local band with samples biased toward observed regions.
        u = rng.uniform(size=draws)
        strength = rng.choice([9.0, 35.0, 75.0])
        prob = np.exp(-strength * (costs[order] - costs[order].min()))
        cdf = np.cumsum(prob)
        selected = order[np.searchsorted(cdf, u * cdf[-1]).clip(max=len(order) - 1)]
        ids.append(selected)
    anchors = np.stack(ids, axis=1)
    unique = np.all(np.diff(np.sort(anchors, axis=1), axis=1) != 0, axis=1)
    anchors = anchors[unique]
    cost = d[np.arange(len(d))[None], anchors].mean(1)
    return anchors, cost


def supplement(job):
    data, cfg, record = job
    meta = record["meta"]
    spec = cfg["split"]
    if (
        meta["participant"] in spec["val_people"] + spec.get("test_people", [])
        or meta["object_id"] in spec["val_objects"] + spec.get("test_objects", [])
        or meta.get("split", "train") != "train"
    ):
        raise ValueError("Only development training observations may be enriched")
    obs = observation(data, key(meta))
    if obs["meta"] != meta:
        raise ValueError("Source observation changed")
    settings = cfg["train_enrichment"]
    task = cfg["task"]
    q = condition(obs, task, record["profile"])
    groups = record["candidates"]
    pools = [pool(q, r["part"], settings["draws"], settings["seed"]) for r in groups]
    ids = np.concatenate([p for p, _ in pools])
    cost = np.concatenate([c for _, c in pools])
    approx = screen(q, ids, task) - settings["penalty"] * cost if len(ids) else np.empty(0)
    if not np.isfinite(approx).all():
        raise ValueError("Invalid estimated score")
    start = 0
    memo = {}
    for g, (anchors, _) in zip(groups, pools):
        ordered = np.argsort(-approx[start : start + len(anchors)], kind="stable")
        start += len(anchors)
        known = {tuple(sorted(t["anchors"])) for t in g["tuples"]}
        chosen = 0
        for k in ordered:
            a = anchors[k].tolist()
            dedup = tuple(sorted(a))
            if dedup in known:
                continue
            known.add(dedup)
            key_a = tuple(a)
            if key_a not in memo:
                memo[key_a] = score(q, a, task, g["part"])
            value = memo[key_a]
            g["tuples"].append(
                dict(anchors=a, rho=value, feasible=value is not None, source="local_force")
            )
            chosen += 1
            if chosen >= settings["per_partition"]:
                break
    return record


def run(args):
    if args.labels.resolve() == args.out.resolve():
        raise ValueError("Keep original labels in a separate directory")
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    start = time.monotonic()
    with (args.labels / "train.jsonl").open() as src, (args.labels / "val.jsonl").open("rb") as val:
        cfg = json.loads(next(src))
        if (
            cfg != json.loads(next(val))
            or cfg.get("version") != LABEL_VERSION
            or "train_enrichment" in cfg
        ):
            raise ValueError("Need original, matching label files")
        validate(cfg["task"])
        if any(set(p) != {"P"} for p in cfg["task"]["profiles"]):
            raise ValueError("Only P configurations supported")
        cfg["train_enrichment"] = dict(
            kind="local_force_v1",
            draws=args.draws,
            per_partition=args.keep,
            seed=args.seed,
            penalty=args.penalty,
        )
        header = json.dumps(cfg) + "\n"
        with (
            (args.out / "train.tmp").open("w") as dst,
            mp.get_context("spawn").Pool(args.workers) as workers,
        ):
            dst.write(header)
            jobs = ((args.data, cfg, json.loads(line)) for line in src)
            for row in workers.imap(supplement, jobs):
                dst.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                counts["queries"] += 1
                for group in row["candidates"]:
                    for t in group["tuples"]:
                        if t.get("source") == "local_force":
                            counts["added"] += 1
                            counts["added_feasible"] += int(t["feasible"])
                if counts["queries"] == 1 or counts["queries"] % 200 == 0:
                    print(dict(counts), round(time.monotonic() - start, 1), "s", flush=True)
        with (args.out / "val.tmp").open("wb") as dst:
            dst.write(header.encode())
            shutil.copyfileobj(val, dst)
    for split in ("train", "val"):
        (args.out / (split + ".tmp")).replace(args.out / (split + ".jsonl"))
    print(dict(counts), round(time.monotonic() - start, 1), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "processed/arctic")
    parser.add_argument("--labels", type=Path, default=ROOT / "runs/arctic_study/labels")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/arctic_study/enriched")
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--penalty", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    if min(args.keep, args.draws, args.workers) < 1 or args.penalty < 0:
        parser.error("Invalid enrichment settings")
    run(args)
