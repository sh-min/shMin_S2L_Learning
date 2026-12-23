"""Offline coordinate search on the fixed-partition HOT3D *training* set.

The inputs, seed tuple count, network-visible data, case list and sampling mask
are identical to the original conditional study. No validation, transfer, test
or learned quality score is used here. Each new candidate is checked by the
same box LP, and old targets are retained in the candidate pool.
"""

import argparse, json, time
from statistics import fmean, median
import numpy as np
from contactnet.teacher import score, search_rng, group_dist
from contactnet.fit_restart import write_atomic
from .common import digest, save_json
from .conditional_model import Population
from .conditional_data import check_train, OUT
from .condex_hot3d import config
from .condex_tables import read
from .tables import write_csv

DIR = OUT / "refined"
SPEC = dict(
    version=1,
    seed=2704,
    passes=2,
    per_contact=7,
    retain="same-size",
    metric="rho",
    support="shared",
)


def fingerprint():
    return dict(recipe=SPEC, manifest=digest(OUT / "train" / "manifest.json"))


def candidates(rng, allowed, xyz, ids, j, near, iteration):
    """Use both local neighbours and global replacements in each step."""
    avail = allowed[j][~np.isin(allowed[j], ids)]
    if len(avail) <= SPEC["per_contact"]:
        return avail.tolist()
    close = np.linalg.norm(xyz[avail] - xyz[ids[j]], axis=1)
    order = np.argsort(close, kind="stable")
    # Include a mix of the two closest sites, proximity to the demonstrated
    # region, nearby alternatives and unbiased global samples.
    n = 2 if iteration else 1
    chosen = [*avail[order[:n]], avail[near[j, avail].argmin()]]
    remain = avail[~np.isin(avail, chosen)]
    weights = rng.gumbel(size=len(remain)) - np.linalg.norm(xyz[remain] - xyz[ids[j]], axis=1) / (
        0.009 if iteration else 0.025
    )
    chosen.extend(remain[np.argsort(-weights, kind="stable")[:2]])
    unique = list(dict.fromkeys(map(int, chosen)))
    eligible = avail[~np.isin(avail, unique)]
    short = SPEC["per_contact"] - len(unique)
    return unique + rng.choice(eligible, short, replace=False).tolist()


def solve(x, task, old):
    part = x["part"]
    q = x["q"]
    rng = search_rng(q, SPEC["seed"], part)
    mask = x["mask"].numpy()
    allowed = [np.flatnonzero(m) for m in mask]
    near = group_dist(q, part)
    xyz = q["surf"]["xyz"]
    memo = {}
    track = []

    def lp(ids):
        key = tuple(ids)
        if key not in memo:
            if not all(mask[i, a] for i, a in enumerate(key)) or len(set(key)) != len(key):
                raise ValueError("Invalid refinement")
            memo[key] = score(q, ids, task, part)
        return memo[key]

    for t in old:
        if lp(t["anchors"]) != t["rho"]:
            raise ValueError("Original LP discrepancy")
    for start in old:
        ids = start["anchors"].copy()
        for stage in range(SPEC["passes"]):
            for j in rng.permutation(len(ids)):
                trial = candidates(rng, allowed, xyz, ids, j, near, stage)
                anchor = ids[j]
                v = lp(ids)
                for a in trial:
                    ids[j] = a
                    y = lp(ids)
                    if y is not None and y > v + 1e-9:
                        v, anchor = y, a
                ids[j] = anchor
        track.append(tuple(ids))
    # Preserve separate modes of the teacher. Duplicate converged endpoints
    # are filled with the highest-scoring unused alternatives. Replace any
    # shortfall relative to the original ordered scores with original targets.
    ranked = sorted((a for a in memo if memo[a] is not None), key=lambda a: -memo[a])
    winners = list(dict.fromkeys(track))
    if ranked[0] not in winners:
        winners.append(ranked[0])
    winners.sort(key=lambda a: -memo[a])
    for k, seed in enumerate(old):
        if k >= len(winners) or memo[winners[k]] + 1e-9 < seed["rho"]:
            winners.append(next(a for a in ranked if a not in winners))
            winners.sort(key=lambda a: -memo[a])
    new = [dict(anchors=list(a), rho=memo[a]) for a in winners[: len(old)]]
    if len(new) != len(old) or any(a["rho"] < b["rho"] - 1e-8 for a, b in zip(new, old)):
        raise ValueError("Unexpected target regression")
    return dict(target=new, checks=len(memo), valid=len(ranked), converged=len(set(track)))


def validate(row, i, case, x, old, task, recheck):
    if (
        row["i"] != i
        or row["case"] != case
        or row["baseline"] != old
        or len(row["target"]) != len(old)
        or row["part"] != x["part"]
    ):
        raise ValueError("Different training example")
    seen = set()
    last = float("inf")
    for a, b in zip(row["target"], old, strict=True):
        ids = a["anchors"]
        if (
            not 0 <= a["rho"] <= last
            or tuple(ids) in seen
            or b["rho"] > a["rho"] + 1e-8
            or len(ids) != len(case["profile"])
            or len(set(ids)) != len(ids)
            or not all(0 <= k < 2048 and x["mask"][j, k] for j, k in enumerate(ids))
        ):
            raise ValueError("Invalid refined target")
        if recheck and score(x["q"], ids, task, x["part"]) != a["rho"]:
            raise ValueError("Wrong target score")
        last = a["rho"]
        seen.add(tuple(ids))


def shard(data, folder, rank, size, limit):
    path = folder / ("part-%02d-of-%02d.jsonl" % (rank, size))
    spec = dict(fingerprint(), rank=rank, size=size, limit=limit)
    meta = path.with_suffix(".json")
    folder.mkdir(parents=True, exist_ok=True)
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Restart metadata changed")
    save_json(meta, spec)
    existing = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    split = config()["split"]
    start = time.monotonic()
    order = list(range(rank, min(len(data.index), limit or len(data.index)), size))
    if len(existing) > len(order):
        raise ValueError("Unexpected shard length")
    with path.open("a") as out:
        for j, i in enumerate(order):
            case, x, old = data.item(i)
            check_train(x["q"]["meta"], split)
            if j < len(existing):
                validate(existing[j], i, case, x, old, data.task, False)
                continue
            row = dict(i=i, case=case, part=x["part"], baseline=old, **solve(x, data.task, old))
            validate(row, i, case, x, old, data.task, False)
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            out.flush()
            if j % 25 == 0 or j + 1 == len(order):
                print(
                    rank,
                    j + 1,
                    len(order),
                    row["checks"],
                    round(old[0]["rho"], 3),
                    round(row["target"][0]["rho"], 3),
                    "elapsed",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )


def assemble(data, folder, size, limit):
    n = min(len(data.index), limit or len(data.index))
    complete = {}
    hashes = {}
    for rank in range(size):
        path = folder / ("part-%02d-of-%02d.jsonl" % (rank, size))
        if json.loads(path.with_suffix(".json").read_text()) != dict(
            fingerprint(), rank=rank, size=size, limit=limit
        ):
            raise ValueError("Unmatched shard")
        hashes[path.name] = digest(path)
        for i, r in zip(
            range(rank, n, size), map(json.loads, path.read_text().splitlines()), strict=True
        ):
            if r["i"] != i:
                raise ValueError("Missing record")
            complete[i] = r
    stats = []
    cases = []
    split = config()["split"]
    for i in range(n):
        case, x, old = data.item(i)
        check_train(x["q"]["meta"], split)
        row = complete[i]
        validate(row, i, case, x, old, data.task, True)
        cases.append(row)
        if i % 250 == 0:
            print("verified", i + 1, n, flush=True)
    for p in ["all", "PPP", "PPPP"]:
        group = [r for r in cases if p == "all" or r["case"]["profile"] == p]
        if not group:
            continue
        old = [r["baseline"][0]["rho"] for r in group]
        new = [r["target"][0]["rho"] for r in group]
        stats.append(
            dict(
                profile=p,
                n=len(group),
                labels=sum(len(r["target"]) for r in group),
                checked=sum(r["checks"] for r in group),
                unique_endpoints=fmean(r["converged"] for r in group),
                best_before=fmean(old),
                best_after=fmean(new),
                improved=sum(b > a + 1e-8 for a, b in zip(old, new)),
                median_gain=median(b - a for a, b in zip(old, new)),
            )
        )
        print(stats[-1], flush=True)
    path = folder / "targets.jsonl"

    def store(f):
        for item in cases:
            f.write((json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n").encode())

    write_atomic(path, store)
    write_csv(folder / "summary.csv", stats)
    save_json(
        folder / "targets.json",
        dict(fingerprint(), sha256=digest(path), n=len(cases), shards=hashes, stats=stats),
    )


def load_targets(data):
    if data.ds != "train":
        raise ValueError("Refined labels may only replace training targets")
    path = DIR / "targets.jsonl"
    info = json.loads(path.with_suffix(".json").read_text())
    if info["n"] != len(data.index) or any(info[k] != v for k, v in fingerprint().items()):
        raise ValueError("Different refined population")
    rows = list(read(path, info))
    if len(rows) != len(data.index):
        raise ValueError("Missing training data")
    for i, (j, p) in enumerate(data.index):
        r = rows[i]
        if r["i"] != i or r["case"]["profile"] != p or r["case"]["id"] != data.rows[j]["id"]:
            raise ValueError("Bad index")
    return rows, info["sha256"]


class RefinedPopulation(Population):
    """Apply audited targets exclusively at the supervision boundary."""

    def __init__(self):
        super().__init__("train")
        self.targets, self.target_hash = load_targets(self)

    def item(self, index):
        case, x, old = super().item(index)
        row = self.targets[index]
        validate(row, index, case, x, old, self.task, False)
        return case, x, row["target"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--join", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.limit < 0 or not 0 <= a.rank < a.workers:
        p.error("Invalid shard")
    data = Population("train")
    if len(data.index) != 1879:
        raise ValueError("Different cohort")
    folder = DIR / ("debug" + str(a.limit)) if a.limit else DIR
    if a.join:
        assemble(data, folder, a.workers, a.limit)
    else:
        shard(data, folder, a.rank, a.workers, a.limit)


if __name__ == "__main__":
    main()
