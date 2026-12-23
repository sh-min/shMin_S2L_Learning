"""Verify single-group distance experiments and preserve simulator inputs."""

from collections import Counter, defaultdict
import argparse, json
from statistics import fmean
import numpy as np
from contactnet.decoding import geometry
from contactnet.teacher import score, condition
from .common import digest, save_json
from .condex_tables import BASE, read
from .tables import write_csv
from .conditional_model import summary
from .conditional_report import LENGTH, load_info, inspect, group_stats
from .conditional_teacher import OUT, verify_queries
from .distance_beam import FOLDER, LIMIT, BUDGET, pick
from .condex_predict import eligible_cases, info
from .condex_original import compatible
from .scenes import key_name
from .infer import solution
from .gravity import x1_task

PICKS = {
    "raw": ("0", 1.0),
    "best": ("2", 1.0),
    "guard": ("2", 0.8),
    "near": ("2", 0.0),
    "four": ("4", 0.0),
}


def validated(run, ds):
    path = FOLDER / "runs" / run / (ds + ".jsonl")
    meta = load_info(path.with_suffix(".json"))
    if (
        meta["run"] != run
        or meta["dataset"] != ds
        or meta["n"] != LENGTH[ds]
        or meta["limit"]
        or meta["threshold_mm"] != LIMIT
        or meta["budget"] != BUDGET
        or meta["queries"] != digest(OUT / ds / "manifest.json")
    ):
        raise ValueError("Different evaluation setup")
    if run != "frozen" and meta["source"]["checkpoint"] != inspect(run)["selected"]:
        raise ValueError("Different weights")
    return meta, {(r["id"], r["profile"]): r for r in read(path, meta)}


def check(runs, folder=FOLDER):
    if runs.count("frozen") != 1 or len(runs) != len(set(runs)):
        raise ValueError("Supply one frozen and distinct trained runs")
    folder.mkdir(exist_ok=True, parents=True)
    audit = {}
    rows = []
    for ds in LENGTH:
        branches = defaultdict(lambda: defaultdict(dict))
        groups = {}
        for run in runs:
            meta, records = validated(run, ds)
            prior = OUT / run / "eval" / (ds + ".jsonl")
            ref = {
                (r["id"], r["profile"]): r
                for r in read(prior, load_info(prior.with_suffix(".json")))
            }
            if len(records) != LENGTH[ds] or set(records) != set(ref):
                raise ValueError("Unequal coverage")
            mismatch = Counter()
            for key, r in records.items():
                for name, paths in r["paths"].items():
                    if set(r["paths"]) != set(meta["models"]):
                        raise ValueError("Incomplete methods")
                    prev = ref[key]["paths"]
                    if name in prev and [(c["anchors"], c["rho"]) for c in paths["0"]] != [
                        (c["anchors"], c["rho"]) for c in prev[name]["beam"]
                    ]:
                        mismatch[name] += 1
                        if run != "frozen":
                            raise ValueError(("Baseline changed", name, key))
                    for mode, (quota, retain) in PICKS.items():
                        candidates = paths[quota]
                        if len({tuple(c["anchors"]) for c in candidates}) != BUDGET:
                            raise ValueError("Repeated candidates")
                        for c in candidates:
                            group = c["part"], r["block"], r["kind"], r["near_possible"]
                            if (
                                groups.setdefault(key, group) != group
                                or c["part"] != next(iter(prev.values()))["beam"][0]["part"]
                            ):
                                raise ValueError("Different group, condition or coverage")
                            if (c["max_distance_mm"] <= LIMIT and not group[-1]) or len(
                                set(c["anchors"])
                            ) != len(key[1]):
                                raise ValueError("Near condition or distinctness mismatch")
                        sel = pick(candidates, retain)
                        feasible = sel["rho"] is not None
                        joint = feasible and sel["max_distance_mm"] <= LIMIT
                        label = ("frozen_" if run == "frozen" else "") + name
                        branches[label, mode][run][key] = dict(
                            rho=float(sel["rho"] or 0.0),
                            feasible=int(feasible),
                            near=int(joint),
                            max_mm=sel["max_distance_mm"],
                            possible=int(group[-1]),
                            joint_rho=float(sel["rho"] or 0.0) * joint,
                        )
            audit[ds + "_" + run] = dict(
                path=meta["sha256"], prior=digest(prior), gpu_vs_reference=dict(mismatch)
            )
        for (name, mode), grouped in branches.items():
            if len(grouped) != (1 if name.startswith("frozen_") else len(runs) - 1):
                raise ValueError("Missing runs")
        result = group_stats(ds, branches, groups)
        # group_stats sums count fields. Use the same denominator for rho inclusive of failed cases.
        for a in result:
            a["joint_rho"] /= a["n"]
            if (
                a["profile"] == a["kind"] == "all"
                and a["method"]
                in ("axis", "ahead", "original", "frozen_original", "frozen_one_rho")
                and a["run"] in ("mean", "frozen")
            ):
                print(
                    ds,
                    a["method"],
                    a["policy"],
                    *(round(a[k], 3) for k in ("possible", "feasible", "near", "rho", "joint_rho")),
                    flush=True,
                )
        rows += result
    write_csv(folder / "summary.csv", rows)
    save_json(
        folder / "audit.json",
        dict(sources=audit, runs=runs, policies=PICKS, summary=digest(folder / "summary.csv")),
    )


def export(run, policy):
    ds = "clear"
    meta, data = validated(run, ds)
    cfg = verify_queries(ds, OUT / ds)
    tag = "distance_" + run + "_" + policy
    dst = BASE / ds / (tag + ".jsonl")
    quota, retain = PICKS[policy]
    n = 0
    with dst.with_suffix(".tmp").open("w") as fp:
        for e, name, ts, obs in eligible_cases(False, True):
            if e["session"] != "261209_S1A2":
                continue
            gravity = x1_task(e, name, obs["pose"])[0]
            for profile in ("PPP", "PPPP"):
                if compatible(ts[0], profile) != "eligible":
                    continue
                pred = data.pop((key_name(e, name), profile))
                q = condition(obs, cfg["task"], profile)
                dest = info(e, name, ts, obs, profile)
                if pred["block"] != dest["session"] or pred["kind"] != dest["kind"]:
                    raise ValueError("Wrong object")
                results = {}
                for network, paths in pred["paths"].items():
                    items = paths[quota]
                    if len(items) != BUDGET:
                        raise ValueError("Invalid number of LP checks")
                    initial = np.array([c["max_distance_mm"] for c in items])
                    geometry(q, items)
                    np.testing.assert_allclose(
                        initial, [c["max_distance_mm"] for c in items], atol=1e-5
                    )
                    for c in items:
                        if score(q, c["anchors"], cfg["task"], c["part"]) != c["rho"]:
                            raise ValueError("Wrong static score")
                    cur = pick(items, retain)
                    sol = solution(e, ts, q, cur, False)
                    results[network + "_lp"] = dict(
                        selected=sol,
                        index=items.index(cur),
                        unique=True,
                        rho=cur["rho"],
                        x1_rho=score(q, cur["anchors"], gravity, cur["part"]),
                        checked=items,
                    )
                fp.write(
                    json.dumps(dict(dest, results=results), allow_nan=False, separators=(",", ":"))
                    + "\n"
                )
                n += 1
    if n != 108:
        raise ValueError("Incomplete physics subset")
    tmp = dst.with_suffix(".tmp")
    if dst.exists() and digest(tmp) != digest(dst):
        raise ValueError("Existing export changed")
    tmp.replace(dst)
    save_json(
        dst.with_suffix(".json"),
        dict(n=n, source=meta["sha256"], policy=policy, models=meta["models"], sha256=digest(dst)),
    )
    print(tag, n, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["frozen", "seed3_e24", "seed17_e24", "seed37_e24"])
    p.add_argument("--export", choices=list(PICKS))
    p.add_argument("--report", default="")
    a = p.parse_args()
    if any(not run.replace("_", "").isalnum() for run in a.runs):
        p.error("Invalid run")
    if a.export:
        for r in a.runs:
            export(r, a.export)
    else:
        if a.report and not a.report.replace("_", "").isalnum():
            p.error("Bad name")
        check(a.runs, FOLDER / a.report)
