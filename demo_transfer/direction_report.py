"""Six independent directions per condition and a step-size check, with paired sites."""

import argparse
from statistics import fmean
from collections import defaultdict
from .preload_report import ROOT, load
from .preload import POLICIES
from .condex_tables import AXES
from .common import digest, save_json
from .tables import write_csv

CHOSEN = ["paired_frozen", "paired_seed3", "paired_seed17", "paired_seed37", "free", "adapted"]


def names(run, method):
    tag = method.removesuffix("_lp")
    if run.startswith("elastic_"):
        return ("elastic_deployed" if run == "elastic_frozen" else "elastic_trained"), tag
    if run.startswith("local_"):
        return ("local_deployed" if run == "local_frozen" else "local_trained"), tag
    if run.startswith("distance_frozen_"):
        return "restricted_deployed", tag
    if run.startswith("distance_seed"):
        return "restricted_trained", tag
    if run == "paired_frozen":
        return "fixed_group_deployed", tag
    if run.startswith("paired_seed"):
        return "fixed_group_trained", tag
    return "full", {"tro": "prn_stats"}.get(tag, tag)


def compare_step(run):
    full, _ = load(run, "px_5N_500us")
    half, _ = load(run, "px_5N_250us")
    stats = []
    changed = []
    if set(full) != set(half):
        raise ValueError("Step checker lost sites")
    for method in sorted({k[2] for k in full}):
        for p in POLICIES:
            keys = [k for k in full if k[2] == method]
            same = []
            for k in keys:
                x = full[k][p]
                y = half[k][p]
                if any(x[c] != y[c] for c in ["rho", "near", "planned_normal_n", "margin_n"]):
                    raise ValueError("Changed preload")
                same.append(x["strict"] == y["strict"])
                if not same[-1]:
                    changed.append(
                        dict(
                            id=x["id"],
                            profile=x["profile"],
                            network=method,
                            policy=p,
                            main=x["strict"],
                            fine=y["strict"],
                        )
                    )
            stats.append(
                dict(
                    run=run,
                    network=method,
                    policy=p,
                    n=len(keys),
                    same=sum(same),
                    main=sum(full[k][p]["strict"] for k in keys),
                    fine=sum(half[k][p]["strict"] for k in keys),
                )
            )
    return stats, changed


def summarize(runs, folder):
    all_rows = []
    by_condition = []
    by_group = defaultdict(list)
    sources = {}
    if len(set(runs)) != len(runs):
        raise ValueError("Repeated run")
    cohort = {}
    for name in runs:
        results = {}
        sources[name] = {}
        for ax in AXES:
            block, sig = load(name, ax + "_5N_500us")
            results[ax] = block
            sources[name][ax] = sig
        cases = set(results["px"])
        if any(set(r) != cases for r in results.values()):
            raise ValueError("Missing direction")
        for key in sorted(cases):
            a, b, c = key
            setup, net = names(name, c)
            if (
                cohort.setdefault((a, b), results["px"][key]["base"]["kind"])
                != results["px"][key]["base"]["kind"]
            ):
                raise ValueError("Different objects across runs")
            for p in POLICIES:
                ref = results["px"][key][p]
                axes = {}
                for ax, table in results.items():
                    v = table[key][p]
                    if any(
                        v[s] != ref[s]
                        for s in [
                            "rho",
                            "kind",
                            "prepush",
                            "near",
                            "planned_normal_n",
                            "margin_n",
                            "clean",
                        ]
                    ):
                        raise ValueError(("Input changed across directions", key, ax))
                    axes[ax] = int(v["strict"])
                by_condition.append(
                    dict(
                        setup=setup,
                        run=name,
                        model=net,
                        policy=p,
                        id=a,
                        kind=ref["kind"],
                        profile=b,
                        near=ref["near"],
                        rho=ref["rho"],
                        **axes,
                        success=sum(axes.values()),
                        all_six=int(all(axes.values())),
                    )
                )
        if len(cohort) != 108 or any(
            {k[:2] for k in cases if k[2] == m} != set(cohort) for m in set(k[2] for k in cases)
        ):
            raise ValueError("Different test inputs")
        for m in sorted(set(k[2] for k in cases)):
            setup, net = names(name, m)
            for k in ("all", "top", "leg"):
                for n in ("all", "PPP", "PPPP"):
                    for p in POLICIES:
                        rows = [
                            r
                            for r in by_condition
                            if r["run"] == name
                            and r["model"] == net
                            and r["policy"] == p
                            and (k == "all" or r["kind"] == k)
                            and (n == "all" or r["profile"] == n)
                        ]
                        idx = (setup, net, k, n, p)
                        z = dict(
                            setup=setup,
                            model=net,
                            kind=k,
                            profile=n,
                            policy=p,
                            run=name,
                            n=len(rows),
                            trials=6 * len(rows),
                        )
                        if not rows:
                            raise ValueError("Missing observations")
                        z.update(
                            {a: sum(r[a] for r in rows) for a in [*AXES, "success", "all_six"]}
                        )
                        z.update(
                            near_success=sum(r["success"] for r in rows if r["near"]),
                            at_least_three=sum(r["success"] >= 3 for r in rows),
                            none=sum(r["success"] == 0 for r in rows),
                        )
                        all_rows.append(z)
                        by_group[idx].append(z)
    for key, group in by_group.items():
        if len(group) <= 1:
            continue
        for r in group:
            if r["trials"] != group[0]["trials"]:
                raise ValueError("Mismatched trial counts")
        counts = {
            s: fmean(x[s] for x in group)
            for s in [*AXES, "success", "all_six", "near_success", "at_least_three", "none"]
        }
        all_rows.append(dict(group[0], run="mean", **counts))
    folder.mkdir(exist_ok=True, parents=True)
    write_csv(folder / "axes.csv", all_rows)
    write_csv(folder / "per-condition.csv", by_condition)
    if "paired_frozen" in runs:
        check, changed = compare_step("paired_frozen")
        write_csv(folder / "half-step.csv", check)
        save_json(folder / "half-step-diffs.json", changed)
        print(
            "Changed judgments at half step",
            len(changed),
            "/",
            sum(x["n"] for x in check),
            flush=True,
        )
    save_json(
        folder / "manifest.json",
        dict(
            runs=sources,
            conditions=len(by_condition),
            n=len(by_condition) * 6,
            axes=digest(folder / "axes.csv"),
            records=digest(folder / "per-condition.csv"),
        ),
    )
    for z in all_rows:
        if (
            z["kind"] == "leg"
            and z["profile"] == "all"
            and (not z["run"].startswith("paired_seed") or len(runs) < 3)
        ):
            print(
                z["setup"],
                z["model"],
                z["policy"],
                *(round(z[k], 2) for k in [*AXES, "success", "near_success", "all_six"]),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=CHOSEN)
    p.add_argument("--name", default="directions")
    opts = p.parse_args()
    if any(not z.replace("_", "").isalnum() for z in opts.runs + [opts.name]):
        p.error("Invalid paths")
    summarize(opts.runs, ROOT / opts.name)
