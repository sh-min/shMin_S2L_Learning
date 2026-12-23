"""Reconcile sampling provenance, masks, budgets and within-sequence paired effects."""

import argparse, csv, json
from collections import defaultdict
from .common import digest, save_json
from .conditional_report import group_stats, pairs, inspect, LENGTH
from .conditional_teacher import OUT
from .condex_tables import read
from .infer import PATHS
from .sample_decoders import DIR, OPTIONS, POLICIES
from .tables import write_csv


def aggregate(datasets, refined=False):
    target = DIR / "refined" if refined else DIR
    target.mkdir(exist_ok=True)
    summary = []
    effects = []
    provenance = {}
    runs = ["frozen"] + [
        f"seed{n}_{suffix}" for n in (3, 17, 37) for suffix in ("e24", "mechanics")
    ]
    if refined:
        runs.extend(f"seed{n}_refined" for n in (3, 17, 37))
    for ds in datasets:
        groups = {}
        tables = defaultdict(lambda: defaultdict(dict))
        provenance[ds] = {}
        for run in runs:
            folder = DIR / "runs" / run
            blind = folder / (ds + "-blind.jsonl")
            trials = folder / (ds + "-trials.csv")
            info = json.loads(blind.with_suffix(".json").read_text())
            audit = json.loads((folder / (ds + "-audit.json")).read_text())
            cfg = info["settings"]
            models = (
                ["original", "prn_stats", "one_rho"]
                if run == "frozen"
                else (["axis"] if run.endswith("mechanics") else ["original", "ahead"])
            )
            if run.endswith("_refined"):
                models = ["original", "ahead", "axis"]
            if (
                cfg["models"] != models
                or cfg["dataset"] != ds
                or cfg["n"] != LENGTH[ds]
                or cfg["quality"] != digest(PATHS["round"][1])
                or cfg["data"] != digest(OUT / ds / "manifest.json")
                or cfg["options"] != OPTIONS
                or cfg["batch"] != 32
                or cfg["device"] != "cuda"
                or info["sha256"] != audit["source"]
                or digest(trials) != audit["outcomes"]
                or digest(folder / (ds + "-summary.csv")) != audit["summary"]
            ):
                raise ValueError("Different input or output")
            if run != "frozen" and cfg["source"]["checkpoint"] != inspect(run)["selected"]:
                raise ValueError("Different weights")
            provenance[ds][run] = audit
            selection = {}
            for r in read(blind, info):
                key = (r["id"], r["profile"])
                group = (r["part"], r["block"], r["kind"])
                if (
                    groups.setdefault(key, group) != group
                    or r["spec"] != cfg
                    or set(r["methods"]) != set(models)
                ):
                    raise ValueError("Unmatched observations")
                for model, v in r["methods"].items():
                    if len(v["draws"]) != 128 or set(v["chosen"]) != set(POLICIES):
                        raise ValueError("Missing proposals")
                    for mode, indices in v["chosen"].items():
                        if (
                            len({tuple(sorted(v["draws"][j])) for j in indices}) != len(indices)
                            or len(indices) > 8
                        ):
                            raise ValueError("Invalid LP budget")
                        selection[key, model, mode] = indices
            with trials.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    key = r["id"], r["profile"]
                    model, mode = r["model"], r["policy"]
                    indices = selection.pop((key, model, mode))
                    if int(r["draw"]) not in indices or len(indices) != int(r["budget"]):
                        raise ValueError("Source mismatch")
                    label = ("frozen_" if run == "frozen" else "") + model
                    if run.endswith("_refined"):
                        label += "_refined"
                    rows = tables[label, mode][run]
                    if key in rows:
                        raise ValueError("Duplicate record")
                    rows[key] = dict(
                        rho=float(r["rho"]),
                        feasible=int(r["feasible"]),
                        near=int(r["joint"]),
                        max_mm=float(r["max_mm"]),
                        checks=int(r["budget"]),
                        unique=int(r["unique"]),
                    )
            if selection:
                raise ValueError("Missing verification")
        small = min(t["checks"] for a in tables.values() for b in a.values() for t in b.values())
        if len(groups) != LENGTH[ds] or small != 8:
            raise ValueError(("Not all conditions used 8 checks", small))
        for a in group_stats(ds, tables, groups):
            a["checks"] /= a["n"]
            a["unique"] /= a["n"]
            if a["run"] in ("mean", "frozen") and a["profile"] == a["kind"] == "all":
                print(
                    ds,
                    a["method"],
                    a["policy"],
                    *(round(a[k], 4) for k in ["rho", "feasible", "near", "unique"]),
                    flush=True,
                )
            summary.append(a)
        for name, others in [
            ("ahead", ("original", "frozen_original")),
            ("axis", ("original", "ahead", "frozen_original", "frozen_one_rho")),
        ]:
            effects.extend(pairs(ds, tables, groups, name, others, POLICIES))
        if refined:
            for model in ("original", "ahead", "axis"):
                references = [model, "frozen_original"]
                if model != "original":
                    references.append("original_refined")
                if model == "axis":
                    references.append("ahead_refined")
                effects.extend(pairs(ds, tables, groups, model + "_refined", references, POLICIES))
    write_csv(target / "summary.csv", summary)
    write_csv(target / "deltas.csv", effects)
    save_json(
        target / "audit.json",
        dict(
            sources=provenance,
            options=OPTIONS,
            summary=digest(target / "summary.csv"),
            deltas=digest(target / "deltas.csv"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", choices=list(LENGTH), default=["val", "fixed"])
    p.add_argument("--refined", action="store_true")
    options = p.parse_args()
    aggregate(options.datasets, options.refined)
