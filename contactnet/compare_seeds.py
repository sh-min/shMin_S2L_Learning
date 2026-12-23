"""Check matched runs of the HOT3D point generator and summarize training-seed variability."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import torch


def one(folder):
    rows = list(map(json.loads, (folder / "fit.jsonl").read_text().splitlines()))
    opts = rows[0]["options"]
    if (
        any(t["options"] != opts for t in rows)
        or [t["epoch"] for t in rows] != list(range(1, opts["epochs"] + 1))
        or opts["steps"]
        or opts["val_steps"]
    ):
        raise ValueError(f"Incomplete or inconsistent run: {folder}")
    path = folder / "fit.best.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    best = max(rows, key=lambda t: t["metrics"]["score"])
    if any(state[k] != best[k] for k in ("epoch", "metrics", "options")):
        raise ValueError(f"Selected checkpoint differs from the log: {folder}")
    decoded = best["metrics"]["val"]["decoded"]
    if set(decoded) != {"PPP", "PPPP"} or len({t["queries"] for t in decoded.values()}) != 1:
        raise ValueError("Need both point counts on all observations")
    metrics = {
        name: mean(t[name] for t in decoded.values())
        for name in ("beam_rho_all", "top1_rho_all", "beam_feasible_rate", "top1_feasible_rate")
    }
    metrics.update({p: t["beam_rho_all"] for p, t in decoded.items()})
    metrics.update(last3=mean(t["metrics"]["score"] for t in rows[-3:]))
    if abs(metrics["beam_rho_all"] - best["metrics"]["score"]) > 1.0e-7:
        raise ValueError("Selection metric changed")
    common = {
        k: opts[k]
        for k in (
            "init",
            "lr",
            "epochs",
            "accumulate",
            "val_people",
            "test_people",
            "val_objects",
            "test_objects",
            "beam",
            "top",
            "data",
        )
    }
    common.update(queries=decoded["PPP"]["queries"], train=best["metrics"]["train"]["samples"])
    arch = {
        k: opts.get(k, False)
        for k in (
            "closure",
            "relational",
            "lookahead",
            "partition_mechanics",
            "labels",
            "tuple_mix",
        )
    }
    arch.update(
        tuple_power=opts.get("tuple_power", 1.0), tuple_penalty=opts.get("tuple_penalty", 0.0)
    )
    return (
        opts["seed"],
        common,
        arch,
        dict(
            name=folder.name,
            epoch=best["epoch"],
            sha256=sha256(path.read_bytes()).hexdigest(),
            metrics=metrics,
        ),
    )


def compare(root, pairs):
    reference = None
    signatures = {}
    results = {}
    for names in pairs:
        pair = {}
        seed = None
        for branch, name in zip(("baseline", "improved"), names, strict=True):
            s, common, signature, row = one(root / name)
            if reference is None:
                reference = common
            if seed is not None and seed != s:
                raise ValueError("Mismatched training seeds")
            if common != reference or signatures.setdefault(branch, signature) != signature:
                raise ValueError("Non-comparable training conditions")
            seed = s
            pair[branch] = row
        if seed in results:
            raise ValueError("Repeated seed")
        pair["change"] = dict(
            metrics={
                k: v - pair["baseline"]["metrics"][k]
                for k, v in pair["improved"]["metrics"].items()
            }
        )
        results[seed] = pair
    stats = {}
    for method in ("baseline", "improved", "change"):
        stats[method] = {}
        for k in next(iter(results.values()))[method]["metrics"]:
            x = [r[method]["metrics"][k] for r in results.values()]
            stats[method][k] = dict(
                mean=mean(x), sd=stdev(x) if len(x) > 1 else None, min=min(x), max=max(x)
            )
    return dict(common=reference, branches=signatures, seeds=results, summary=stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/hot3d_study"))
    p.add_argument("--pair", nargs=2, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = compare(args.root, args.pair)
    for seed, row in report["seeds"].items():
        print(seed, *[round(v["metrics"]["beam_rho_all"], 5) for v in row.values()])
    print("Change", report["summary"]["change"]["beam_rho_all"])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
