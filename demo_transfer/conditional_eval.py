"""Evaluate the paired decoder experiment using purely observational test-time inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import time
import torch
from .common import digest, save_json
from .conditional_teacher import OUT, references, VERSION
from .conditional_model import Population, Models, FAMILIES, summary
from .condex_pairs import paired_change
from .tables import write_csv


def run(ds, folder, models, source, limit=None):
    start = time.monotonic()
    data = Population(ds)
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / (ds + ".jsonl")
    refs = references(ds) if models.mode == "frozen" else {}
    metadata = dict(
        source=source,
        version=VERSION,
        ds=ds,
        models=models.names,
        params=models.params,
        mode=models.mode,
        seed=models.seed,
        data=digest(data.folder / "manifest.json"),
        limit=limit,
        device=models.device,
    )
    n = 0
    with target.with_suffix(".tmp").open("w") as fp:

        def put(r):
            nonlocal n
            if models.mode == "frozen":
                original = refs.pop((r["id"], r["profile"]))
                c = r["paths"]["original"]["greedy"][0]
                if original["anchors"] != c["anchors"] or original["part"] != c["part"]:
                    raise ValueError("Original greedy replay mismatch")
            fp.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
            n += 1
            if n == 1 or n % 50 == 0:
                fp.flush()
                print(ds, n, round(time.monotonic() - start, 1), flush=True)

        rows = models.evaluate(data, full=True, limit=limit, writer=put)
    if not limit and (n != len(data.index) or refs):
        raise ValueError("Missing observation")
    target.with_suffix(".tmp").replace(target)
    metadata.update(n=n, sha256=digest(target), seconds=time.monotonic() - start)
    save_json(target.with_suffix(".json"), metadata)
    stats = summary(rows)
    write_csv(folder / (ds + "-trials.csv"), rows)
    write_csv(folder / (ds + "-summary.csv"), stats)
    deltas = []
    for m in ("greedy", "beam"):
        table = defaultdict(dict)
        for r in rows:
            if r["policy"] == m:
                table[r["method"]][r["id"], r["profile"]] = [
                    r["block"],
                    r["rho"] is not None,
                    r["rho"] or 0.0,
                    r["max_mm"],
                ]
        if not limit:
            for old in models.names[:-1]:
                for new in models.names[models.names.index(old) + 1 :]:
                    for effect in paired_change(
                        table, "hot3d_val" if ds == "val" else "fixed", old, new
                    ):
                        if ds == "clear":
                            effect["experiment"] = "clear"
                        deltas.append(dict(policy=m, **effect))
    if deltas:
        write_csv(folder / (ds + "-deltas.csv"), deltas)
    for r in stats:
        if r["profile"] == r["kind"] == "all":
            print(
                ds,
                r["policy"],
                r["method"],
                r["n"],
                round(r["avg_rho"], 4),
                r["feasible"],
                r["near"],
                round(r["median_max_mm"], 2),
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="frozen")
    p.add_argument(
        "--datasets", choices=["fixed", "val", "clear"], nargs="+", default=["val", "fixed"]
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int)
    opts = p.parse_args()
    if opts.limit and opts.limit <= 0:
        p.error("Expected positive limit")
    if not opts.run.replace("_", "").isalnum():
        p.error("Invalid run")
    repo = OUT / opts.run
    if opts.run == "frozen":
        models = Models(opts.device, 3, mode="frozen", names=("original", "ahead", "prn_stats"))
        from .architecture import HOT

        source = {n: digest(HOT / n / "fit.best.pt") for n in ("ahead", "prn_stats")}
        source["original"] = models.original.meta["checkpoints"]["stage2_cond_v1"]["sha256"]
    else:
        src = repo / "selected.pt"
        state = torch.load(src, map_location="cpu", weights_only=True)
        if (
            state["version"] != VERSION
            or tuple(state["models"]) not in FAMILIES.values()
            or state["val"] != digest(OUT / "val/manifest.json")
        ):
            raise ValueError("Wrong source or validation inputs")
        models = Models(opts.device, state["seed"], names=tuple(state["models"]))
        for n, v in state["models"].items():
            models.models[n].load_state_dict(v, strict=True)
        source = dict(checkpoint=digest(src), epochs=state["epochs"])
    for d in opts.datasets:
        run(d, repo / ("debug" if opts.limit else "eval"), models, source, opts.limit)


if __name__ == "__main__":
    main()
