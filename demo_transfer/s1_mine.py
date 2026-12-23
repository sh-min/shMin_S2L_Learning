"""Mine stronger S1 training labels, preserving all prior candidates and train-only boundaries.

Use the frozen HOT3D policy beams and its stochastic proposals solely for S1A2 and S1B2.
The LP rechecks each retained contact tuple. No validation/evaluation predictions are read.
"""

import argparse
import json
import time
from collections import Counter
from statistics import fmean

import torch

from contactnet.decoding import draw, estimate, geometry
from contactnet.quality import load_scorer
from contactnet.teacher import score

from .common import digest, save_json
from .s1_data import (
    OUT,
    SPLITS,
    SURFACES,
    TASK,
    check_target,
    checked_training,
    compact,
    training_config,
)
from .s1_fit import BASE, Case, require_headroom, source_model

DEST = OUT / "revised"
OLD = OUT / "targets.jsonl"
SCORER = BASE / "mixquality_axis/quality.best.pt"
CASES = tuple(Case(r, s, "rho") for s in (3, 17, 37) for r in (10, 30))
SAMPLING = {"seed": 63891, "draws": 128, "temperature": 1.08, "candidates_per_group": 6}
GUARD = 4096


def check_split(r, rec):
    if (
        r["split"] != "train"
        or r["session"] not in SPLITS["train"]
        or not r["unique"]
        or not r["id"].startswith(r["session"] + "_")
        or (r["id"], r["profile"]) != (rec["id"], rec["profile"])
        or rec["surface"] not in SURFACES
    ):
        raise ValueError("Only matching, unique training records may be mined")


def version(device):
    old = json.loads((OUT / "targets.json").read_text())
    if (
        old["sha256"] != digest(OLD)
        or old["replayed"] != 22899
        or old["source"] != training_config()
    ):
        raise ValueError("Unverified base targets")
    return {
        "device": device,
        "old": digest(OLD),
        "sources": {c.source: digest(c.path) for c in CASES},
        "sampling": SAMPLING,
        "quality": digest(SCORER),
        "version": 1,
        "sessions": list(SPLITS["train"]),
    }


def signature(z):
    return z["surface"], z["id"], z["profile"]


def retain(options):
    """Keep at most six diverse proposals per grouping. No exact LP values are read."""
    out = []
    used = set()
    rank = sorted(options, key=lambda c: c["predicted_utility"], reverse=True)
    for radius, quota in ((10, 1), (30, 2), (float("inf"), SAMPLING["candidates_per_group"])):
        for c in rank:
            k = tuple(c["anchors"])
            if k in used or c["max_distance_mm"] > radius:
                continue
            used.add(k)
            out.append(list(k))
            quota -= 1
            if not quota or len(out) == SAMPLING["candidates_per_group"]:
                break
        if len(out) == SAMPLING["candidates_per_group"]:
            break
    return out


def checked_archive(path, spec):
    status = json.loads(path.with_suffix(".json").read_text())
    if status["spec"] != spec or status["sha256"] != digest(path) or status["n"] != 392:
        raise ValueError("Mismatched source proposals")
    with path.open() as stream:
        return list(map(json.loads, stream))


@torch.inference_mode()
def generate_policy(case, device, scorer, spec):
    path = DEST / (case.source + ".jsonl")
    meta = {"spec": spec, "source": case.source}
    if path.exists() and path.with_suffix(".json").is_file():
        return checked_archive(path, meta)
    net, info = source_model(case, device)
    if info["checkpoint_sha256"] != spec["sources"][case.source]:
        raise ValueError("Weight mismatch")
    start = time.monotonic()
    n = 0
    with path.with_suffix(".tmp").open("w") as fp:
        for row, r in checked_training(OLD):
            require_headroom(GUARD)
            check_split(row, r)
            q, groups = check_target(row, r)
            parts = [g["part"] for g in groups]
            if not parts:
                raise ValueError("Missing grouping")
            beams = net.predict(q, parts, beam=4, top=2)
            assert len(beams) == min(2, len(parts)) * 4
            best = [[] for _ in parts]
            other = [[] for _ in parts]
            for c in beams:
                best[parts.index(c["part"])].append(c["anchors"])
            if case.seed == 3:
                cfg = SAMPLING
                pool = draw(
                    net,
                    q,
                    parts,
                    cfg["draws"],
                    cfg["seed"] + case.radius,
                    len(parts),
                    cfg["temperature"],
                    batch=16,
                )
                geometry(q, pool)
                estimate(q, pool, TASK, scorer)
                for i, p in enumerate(parts):
                    old = {tuple(a["anchors"]) for a in groups[i]["tuples"]}.union(
                        map(tuple, best[i])
                    )
                    other[i] = retain(
                        [c for c in pool if c["part"] == p and tuple(c["anchors"]) not in old]
                    )
            pack = {
                "id": r["id"],
                "profile": r["profile"],
                "surface": r["surface"],
                "parts": parts,
                "beam": best,
                "other": other,
            }
            fp.write(compact(pack) + "\n")
            n += 1
            if n == 1 or n % 100 == 0:
                print(case.source, n, "seconds", round(time.monotonic() - start, 1), flush=True)
    if n != 392:
        raise ValueError("Incomplete training views")
    path.with_suffix(".tmp").replace(path)
    save_json(path.with_suffix(".json"), {"spec": meta, "sha256": digest(path), "n": n})
    return checked_archive(path, meta)


def add(q, r, items):
    known = {}
    before = 0.0
    for g in r["candidates"]:
        for c in g["tuples"]:
            known[tuple(c["anchors"])] = c["rho"]
            before = max(before, c["rho"] or 0.0)
    seen = [{tuple(c["anchors"]) for c in g["tuples"]} for g in r["candidates"]]
    source_best = {}
    added = Counter()
    for case, pack in zip(CASES, items, strict=True):
        if signature(r) != signature(pack) or pack["parts"] != [g["part"] for g in r["candidates"]]:
            raise ValueError("Mismatched observation")
        source_best[case.source] = 0.0
        for role in ("beam", "other"):
            for i, (g, ids) in enumerate(zip(r["candidates"], pack[role], strict=True)):
                for anchors in ids:
                    k = tuple(anchors)
                    if k not in known:
                        known[k] = score(q, anchors, TASK, g["part"])
                    v = known[k]
                    if role == "beam":
                        source_best[case.source] = max(source_best[case.source], v or 0.0)
                    if k in seen[i]:
                        continue
                    seen[i].add(k)
                    g["tuples"].append(
                        {
                            "anchors": anchors,
                            "rho": v,
                            "feasible": v is not None,
                            "source": case.source,
                            "role": role,
                        }
                    )
                    added[role] += 1
    r["policy"] = {"before": before, "starting": source_best, "added": dict(added)}
    return r


def combine(pools, dest):
    start = time.monotonic()
    n = 0
    with dest.with_suffix(".tmp").open("w") as fp:
        fp.write(compact(training_config()) + "\n")
        for j, ((row, r), *pack) in enumerate(zip(checked_training(OLD), *pools, strict=True), 1):
            check_split(row, r)
            q, _ = check_target(row, r)
            require_headroom(GUARD)
            fp.write(compact(add(q, r, pack)) + "\n")
            n = j
            if j == 1 or j % 50 == 0:
                print("LP", j, round(time.monotonic() - start, 1), flush=True)
    if n != 392:
        raise ValueError("Wrong number of rows")
    dest.with_suffix(".tmp").replace(dest)


def audit(dest, spec):
    summary = {s: Counter() for s in SURFACES}
    pairs = []
    start = time.monotonic()
    for j, ((row, r), (r0, original)) in enumerate(
        zip(checked_training(dest), checked_training(OLD), strict=True), 1
    ):
        check_split(row, r)
        require_headroom(GUARD)
        if r0 != row or signature(original) != signature(r):
            raise ValueError("Training order changed")
        _, groups = check_target(row, r, True)
        cnt = summary[r["surface"]]
        cnt["n"] += 1
        best = 0.0
        for g, old in zip(groups, original["candidates"], strict=True):
            if g["part"] != old["part"] or g["tuples"][: len(old["tuples"])] != old["tuples"]:
                raise ValueError("Lost original candidate")
            for t in g["tuples"]:
                best = max(best, t["rho"] or 0.0)
                cnt["labels"] += 1
                cnt[t.get("role", "base")] += 1
        label = r["policy"]
        if best < max(label["before"], max(label["starting"].values())):
            raise ValueError("New set missed a stronger beam")
        cnt["improved"] += int(best > label["before"] + 1e-6)
        pairs.append(
            (
                r["surface"],
                r["profile"],
                row["kind"],
                label["before"],
                fmean(label["starting"].values()),
                best,
            )
        )
        if j == 1 or j % 50 == 0:
            print("replay", j, round(time.monotonic() - start, 2), flush=True)
    if len(pairs) != 392 or sum(c["base"] for c in summary.values()) != 22899:
        raise ValueError("Dataset mismatch")
    stats = {}
    for s in SURFACES:
        for part in ("all", "PPP", "PPPP", "leg", "top"):
            subset = [v for v in pairs if v[0] == s and (part == "all" or part in v[1:3])]
            stats[s + "_" + part] = {
                "n": len(subset),
                **{
                    k: fmean(r[j] for r in subset)
                    for j, k in enumerate(["previous", "warm", "enriched"], 3)
                },
            }
    save_json(
        dest.with_suffix(".json"),
        {
            "source": training_config(),
            "surfaces": summary,
            "replayed": sum(c["labels"] for c in summary.values()),
            "sha256": digest(dest),
            "generated": spec,
            "scores": stats,
        },
    )
    print("Enriched and checked", summary, stats, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    require_headroom(GUARD)
    if dev.type == "cuda":
        total = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 4096 * 2**20 / total), torch.cuda.current_device()
        )
    DEST.mkdir(exist_ok=True, parents=True)
    spec = version(args.device)
    config = DEST / "generation.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        raise ValueError("Training-only inputs have changed")
    save_json(config, spec)
    dest = DEST / "targets.jsonl"
    if not dest.exists():
        with (BASE / "single_mix/train.jsonl").open() as f:
            cfg = json.loads(next(f))
        if cfg["task"] != TASK:
            raise ValueError("HOT3D and S1 must share the load")
        scorer = load_scorer(SCORER, TASK, cfg["split"], dev)
        pools = []
        for c in CASES:
            pools.append(generate_policy(c, dev, scorer, spec))
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del scorer
        combine(pools, dest)
        del pools
    audit(dest, spec)


if __name__ == "__main__":
    main()
