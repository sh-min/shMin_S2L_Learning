"""Generate and rank complete anchor tuples before any physical verification."""

import numpy as np
import torch
from .quality import describe, hinge_input
from .teacher import group_dist, search_rng


@torch.no_grad()
def draw(net, q, parts, draws, seed, top, temperature=1.0, extra_prior=0.0, batch=32, *, keep=None):
    """Ancestral sampling without forcing an earlier teacher anchor."""
    if keep is not None and not 0 <= keep <= draws:
        raise ValueError("Invalid sampling prefix")
    if draws <= 0 or not parts or keep == 0:
        return []
    if temperature <= 0:
        raise ValueError("Positive temperature required")
    z = net.prepare(q, parts)
    log_part = z["rank"].log_softmax(0)
    order = log_part.topk(min(len(parts), top)).indices
    # Draw across the highest-ranked partitions with equal allocation.
    indices = order[torch.arange(draws, device=order.device) % len(order)]
    rng = torch.Generator(device=order.device)
    rng.manual_seed(int(search_rng(q, seed).integers(2**31)))
    noise = torch.rand(
        (draws, len(q["profile"])), device=order.device, generator=rng
    ).T.contiguous()
    # Keep the original random tensor shape so a shorter run uses the same
    # draws as a saved 128-sample experiment, including on CUDA.
    if keep is not None:
        draws = keep
        indices = indices[:draws]
    results = []
    for start in range(0, draws, batch):
        pid = indices[start : start + batch]
        b = len(pid)
        score = log_part[pid]
        prefix = pid.new_empty((b, 0))
        cache = None
        for i in range(len(q["profile"])):
            lp, cache = net.step(z, pid, i, prefix, cache)
            weights = (lp / temperature - extra_prior * z["dist"][pid, i]).softmax(1)
            cdf = weights.cumsum(1)
            # Leftmost cumulative mass strictly above the uniform draw.
            u = noise[i, start : start + b, None] * cdf[:, -1:]
            j = torch.searchsorted(cdf, u.contiguous(), right=True).clamp(max=lp.shape[1] - 1)
            score = score + lp.gather(1, j).squeeze(1)
            prefix = torch.cat((prefix, j), 1)
        for p, ids, s in zip(pid.tolist(), prefix.tolist(), score.tolist()):
            results.append(dict(part=parts[p], anchors=ids, log_probability=s))
    return results


def geometry(q, candidates):
    """Distance to the represented contact region. Also return Euclidean distances in mm."""
    lookup = {}
    pos = q["surf"]["points"][:, :3]
    for c in candidates:
        part = tuple(c["part"])
        if part not in lookup:
            membership = np.asarray(part)[q["slot"]]
            lookup[part] = (
                group_dist(q, part),
                [q["x"][membership == i] for i in range(len(q["profile"]))],
            )
        d, x = lookup[part]
        j = np.asarray(c["anchors"])
        c["distance"] = float(d[np.arange(len(j)), j].mean())
        offsets = [np.linalg.norm(v - p, axis=1).min() for p, v in zip(pos[j], x)]
        c["distance_mm"] = float(np.mean(offsets) * q["surf"]["radius"] * 1000)
        c["max_distance_mm"] = float(max(offsets) * q["surf"]["radius"] * 1000)


@torch.no_grad()
def estimate(q, candidates, task, scorer):
    if not candidates:
        return
    net, mode = scorer
    device = next(net.parameters()).device
    ids = np.array([c["anchors"] for c in candidates])
    p = torch.as_tensor(q["surf"]["xyz"][ids], device=device)
    n = torch.as_tensor(q["surf"]["normal"][ids], device=device)
    if ("joint" in task) != (mode == "hinge"):
        raise ValueError("Task and scorer must use the same joint convention")
    h = torch.as_tensor(hinge_input(q, ids), device=device) if mode == "hinge" else None
    logit, log_rho = net(*describe(p, n, task, mode, h))
    support = logit.sigmoid().tolist()
    utility = net.utility(logit, log_rho).tolist()
    for c, prob, u in zip(candidates, support, utility):
        c["predicted_support"] = prob
        c["predicted_utility"] = u


def select(
    candidates,
    budget,
    penalty=0.0,
    *,
    deduplicate=False,
    guarded=False,
    method="quality",
    reserve_near=0,
    distance_limit_mm=10.0,
):
    """Choose candidates using only predictions. No LP-derived field is read."""
    if (
        not 0 <= reserve_near <= budget
        or not np.isfinite(distance_limit_mm)
        or distance_limit_mm < 0
    ):
        raise ValueError("Invalid distance or reservation size")
    if not budget:
        return []
    if not candidates:
        return []
    if guarded:
        ref = candidates[0]
        # Optional ablation: match or improve both mean and worst position
        # deviation from the corresponding human regions of the raw top choice.
        candidates = [
            c
            for c in candidates
            if c["distance_mm"] <= ref["distance_mm"]
            and c["max_distance_mm"] <= ref["max_distance_mm"]
            and c["distance"] <= ref["distance"]
        ]
    if method == "quality":
        ordered = sorted(
            candidates, key=lambda c: c["predicted_utility"] - penalty * c["distance"], reverse=True
        )
    elif method == "probability":
        ordered = sorted(candidates, key=lambda c: c["log_probability"], reverse=True)
    elif method == "given":
        ordered = candidates
    else:
        raise ValueError(method)
    if reserve_near:
        # Reserve positions in the fixed verification budget before deduplication.
        # Identical sets in different orders may represent different hand regions.
        nearby = []
        used = set()
        for j, c in enumerate(ordered):
            if c["max_distance_mm"] > distance_limit_mm:
                continue
            key = tuple(sorted(c["anchors"])) if deduplicate else j
            if key in used:
                continue
            nearby.append(j)
            used.add(key)
            if len(nearby) == reserve_near:
                break
        first = set(nearby)
        ordered = [ordered[j] for j in nearby] + [
            c for j, c in enumerate(ordered) if j not in first
        ]
    if not deduplicate:
        return ordered[:budget]
    selected = []
    seen = set()
    for c in ordered:
        # Point contacts have identical force capacities in this experiment.
        key = tuple(sorted(c["anchors"]))
        if key not in seen:
            selected.append(c)
            seen.add(key)
        if len(selected) == budget:
            break
    return selected


@torch.no_grad()
def decode(
    net,
    q,
    parts,
    task,
    scorer=None,
    *,
    beam=4,
    top=2,
    draws=0,
    seed=3,
    temperature=1.0,
    reserve_near=0,
    distance_limit_mm=10.0,
    extra_prior=0.0,
    penalty=0.0,
    sample_top=None,
    guarded=False,
):
    candidates = net.predict(q, parts, beam=beam, top=top)
    if scorer is None and draws:
        raise ValueError("Supply a trained tuple scorer to rank sampled proposals")
    budget = len(candidates)
    if draws:
        candidates += draw(net, q, parts, draws, seed, sample_top or top, temperature, extra_prior)
    geometry(q, candidates)
    if scorer is None and reserve_near:
        raise ValueError("Reserving nearby candidates requires a ranking model")
    if scorer is None:
        return candidates
    estimate(q, candidates, task, scorer)
    return select(
        candidates,
        budget,
        penalty,
        deduplicate=bool(draws),
        guarded=guarded,
        reserve_near=min(reserve_near, budget),
        distance_limit_mm=distance_limit_mm,
    )
