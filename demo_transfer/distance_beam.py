"""Paired decoders with four physics checks per policy and a 10 mm contact target.

All predictors receive one identical Net1 partition. The unrestricted and
restricted beams each have width four. The split policy reserves two of four
LP slots for a tuple within the target radius, if such tuples exist. Four
distinct ordered tuples are frozen before any LP is solved. Measurements for
alternative policies never change those tuples.
"""

import argparse
from itertools import combinations
import json
from statistics import fmean, median
import time
import numpy as np
import torch
from contactnet.decoding import geometry
from contactnet.teacher import score
from .architecture import HOT, load as load_tro
from .conditional_model import Models, Population, NAMES
from .conditional_teacher import OUT, VERSION
from .common import digest, save_json
from .tables import write_csv

LIMIT = 10.0
BUDGET = 4
FOLDER = OUT / "distance"
RETAIN = (0.0, 0.8, 1.0)


def regions(q, part, mask):
    members = np.array(part)[q["slot"]]
    points = q["surf"]["points"][:, :3]
    valid = []
    for j, row in enumerate(mask):
        region = q["x"][members == j]
        ids = np.nonzero(row)[0]
        if not len(region):
            raise ValueError("Unobserved group")
        d = np.full(len(ids), np.inf)
        for v in region:
            d = np.minimum(d, np.linalg.norm(points[ids] - v, axis=1))
        valid.append(set(map(int, ids[d * q["surf"]["radius"] * 1000 <= LIMIT])))
    return valid


def available(sites, prefix):
    """Apply Hall's condition to keep exactly the next sites that admit a completion."""
    used = set(prefix)
    i = len(prefix)
    possible = sites[i] - used
    future = sites[i + 1 :]
    for count in range(1, len(future) + 1):
        for group in combinations(future, count):
            choices = set.union(*group) - used
            if len(choices) < count:
                return set()
            if len(choices) == count:
                possible -= choices
    return possible


def restricted(models, name, x, state, sites):
    if not available(sites, []):
        return []
    prefix = torch.empty((1, 0), dtype=torch.long, device=models.device)
    prob = torch.zeros(1, device=models.device)
    cache = None
    for i in range(len(sites)):
        lp, cache = models.step(name, x, state, i, prefix, cache)
        keep = np.zeros(tuple(lp.shape), bool)
        for j, path in enumerate(prefix.tolist()):
            keep[j, list(available(sites, path))] = True
        values = (prob[:, None] + lp).masked_fill(
            ~torch.as_tensor(keep, device=lp.device), -torch.inf
        )
        prob, order = values.flatten().topk(min(int(keep.sum()), BUDGET))
        if not len(prob) or not torch.all(torch.isfinite(prob)):
            raise ValueError("Unexpected infeasible extension")
        parent = order // lp.shape[1]
        prefix = torch.cat((prefix[parent], (order % lp.shape[1])[:, None]), 1)
        if cache is not None:
            cache = cache[parent]
    return [
        dict(anchors=a, part=x["part"], log_probability=b)
        for a, b in zip(prefix.tolist(), prob.tolist())
    ]


def choices(free, near, k):
    if k < 0 or k > BUDGET or len(free) != BUDGET:
        raise ValueError("Wrong number of slots")
    chosen = {}
    for c in near[:k] + free:
        chosen.setdefault(tuple(c["anchors"]), c)
        if len(chosen) == BUDGET:
            break
    if len(chosen) != BUDGET:
        raise ValueError("Repeated tuple")
    return list(chosen.values())


def pick(items, retain):
    # Prefer the best nearby feasible tuple whenever it meets the minimum
    # fraction of the best feasible score in the same four candidates.
    feasible = [c for c in items if c["rho"] is not None]
    if not feasible:
        return items[0]
    best = max(feasible, key=lambda c: c["rho"])
    if retain == 1:
        return best
    nearby = [
        c for c in feasible if c["max_distance_mm"] <= LIMIT and c["rho"] >= retain * best["rho"]
    ]
    return max(nearby, key=lambda c: c["rho"], default=best)


def networks(run, device):
    if run == "frozen":
        models = Models(device, 3, mode="frozen", names=("original", "prn_stats"))
        models.models["one_rho"] = load_tro("one_rho", device)[0].eval()
        models.names = tuple(models.models)
        return models, dict(
            original=models.original.meta["checkpoints"]["stage2_cond_v1"]["sha256"],
            **{m: digest(HOT / m / "fit.best.pt") for m in models.names[1:]},
        )
    repo = OUT / run
    state = torch.load(repo / "selected.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((repo / "result.json").read_text())
    if not manifest["complete"] or manifest["selected"] != digest(repo / "selected.pt"):
        raise ValueError("Run incomplete")
    if state["version"] != VERSION or state["val"] != digest(OUT / "val/manifest.json"):
        raise ValueError("Unexpected weights")
    models = Models(device, state["seed"], names=tuple(state["models"]))
    for name, net in models.models.items():
        net.load_state_dict(state["models"][name], strict=True)
        net.eval()
    return models, dict(checkpoint=manifest["selected"], epochs=state["epochs"])


def report(rows, folder, dataset):
    out = []
    for m in sorted({r["model"] for r in rows}):
        for k, r in [(0, 1.0), (2, 1.0), (2, 0.8), (2, 0.0), (4, 0.0)]:
            subset = [z for z in rows if (z["model"], z["quota"], z["retain"]) == (m, k, r)]
            for key in ["all", "PPP", "PPPP", "leg", "top"]:
                group = [z for z in subset if key in ("all", z["profile"], z["kind"])]
                if not group:
                    continue
                entry = dict(
                    dataset=dataset,
                    model=m,
                    quota=k,
                    retain=r,
                    subset=key,
                    n=len(group),
                    possible=sum(t["possible"] for t in group),
                    support=sum(t["rho"] is not None for t in group),
                    joint=sum(t["joint"] for t in group),
                    rho=fmean(t["rho"] or 0.0 for t in group),
                    near_rho=fmean((t["rho"] or 0.0) * t["joint"] for t in group),
                    mm=median(t["max_mm"] for t in group),
                )
                out.append(entry)
                if key == "all":
                    print(
                        dataset,
                        m,
                        k,
                        r,
                        *(
                            round(entry[z], 3)
                            for z in ["n", "possible", "support", "joint", "rho", "near_rho", "mm"]
                        ),
                        flush=True,
                    )
    write_csv(folder / (dataset + "-summary.csv"), out)
    write_csv(folder / (dataset + "-trials.csv"), rows)


@torch.inference_mode()
def evaluate(run, models, source, ds, limit=None):
    start = time.monotonic()
    data = Population(ds)
    folder = FOLDER / ("debug" if limit else "runs") / run
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (ds + ".jsonl")
    n = min(limit or len(data.index), len(data.index))
    stats = []
    with path.with_suffix(".tmp").open("w") as fp:
        for i in range(n):
            case, inp, target = data.item(i)
            if target is not None:
                raise ValueError("Unanticipated labels")
            x = models.to_device(inp)
            q = x["q"]
            mask = inp["mask"].numpy()
            sites = regions(q, x["part"], mask)
            paths = {}
            for name in models.names:
                z = models.encode(name, x)
                free = models.beam(name, x, z, BUDGET)
                near = restricted(models, name, x, z, sites)
                geometry(q, free + near)
                if any(c["max_distance_mm"] > LIMIT for c in near):
                    raise ValueError("Inconsistent distance")
                paths[name] = {str(k): choices(free, near, k) for k in (0, 2, 4)}
            memo = {}
            possible = bool(available(sites, []))
            for name, modes in paths.items():
                for quota, candidates in modes.items():
                    if len(candidates) != BUDGET:
                        raise ValueError("Incorrect budget")
                    for c in candidates:
                        ids = tuple(c["anchors"])
                        if len(set(ids)) != len(ids) or not all(
                            mask[j, a] for j, a in enumerate(ids)
                        ):
                            raise ValueError("Unauthorized site")
                        if ids not in memo:
                            memo[ids] = score(q, ids, data.task, x["part"])
                        c["rho"] = memo[ids]
                    for retain in (
                        RETAIN if quota == "2" else ((1.0,) if quota == "0" else (0.0,))
                    ):
                        c = pick(candidates, retain)
                        stats.append(
                            dict(
                                **case,
                                model=name,
                                quota=int(quota),
                                retain=retain,
                                possible=int(possible),
                                rho=c["rho"],
                                joint=int(c["rho"] is not None and c["max_distance_mm"] <= LIMIT),
                                max_mm=c["max_distance_mm"],
                                index=candidates.index(c),
                            )
                        )
            fp.write(
                json.dumps(
                    dict(case, paths=paths, near_possible=possible),
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            if not i or (i + 1) % 100 == 0:
                print(run, ds, i + 1, round(time.monotonic() - start, 2), flush=True)
    path.with_suffix(".tmp").replace(path)
    save_json(
        path.with_suffix(".json"),
        dict(
            run=run,
            dataset=ds,
            n=n,
            limit=limit,
            threshold_mm=LIMIT,
            budget=BUDGET,
            source=source,
            queries=digest(OUT / ds / "manifest.json"),
            models=models.names,
            sha256=digest(path),
            device=models.device,
        ),
    )
    report(stats, folder, ds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--datasets",
        choices=["val", "fixed", "clear"],
        nargs="+",
        default=["val", "fixed", "clear"],
    )
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if (a.limit and a.limit < 1) or not a.run.replace("_", "").isalnum():
        p.error("Invalid arguments")
    models, source = networks(a.run, a.device)
    for ds in a.datasets:
        evaluate(a.run, models, source, ds, a.limit)


if __name__ == "__main__":
    main()
