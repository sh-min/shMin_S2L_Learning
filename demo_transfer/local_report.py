"""Audit local-stratum draws and feed the same winning 8-LP outputs into MuJoCo."""

import argparse
from collections import defaultdict
import csv
import json
from contactnet.teacher import condition, score
from contactnet.decoding import geometry
from .sample_decoders import LOCAL, OPTIONS, DIR, POLICIES
from .conditional_teacher import OUT
from .conditional_report import LENGTH, inspect, group_stats, pairs
from .condex_tables import BASE, read
from .condex_predict import eligible_cases, info
from .condex_original import compatible
from .common import digest, save_json
from .tables import write_csv
from .infer import PATHS, solution
from .gravity import x1_task
from .distance_beam import pick
from .scenes import key_name
from .condex_hot3d import config
from .mechanics_report import SEEDS

TARGET = DIR / "local"
RUNS = ["frozen"] + [f"seed{i}_refined" for i in SEEDS]
MODELS = ("original", "ahead", "axis")


def load_run(ds, run, local=True):
    folder = (TARGET if local else DIR) / "runs" / run
    path = folder / (ds + "-blind.jsonl")
    meta = json.loads(path.with_suffix(".json").read_text())
    audit = json.loads((folder / (ds + "-audit.json")).read_text())
    cfg = meta["settings"]
    names = (
        (["original"] if local else ["original", "prn_stats", "one_rho"])
        if run == "frozen"
        else list(MODELS)
    )
    if (
        cfg["dataset"] != ds
        or cfg["n"] != LENGTH[ds]
        or cfg["models"] != names
        or cfg["quality"] != digest(PATHS["round"][1])
        or cfg["options"] != (LOCAL if local else OPTIONS)
        or cfg["device"] != "cuda"
        or cfg["batch"] != 32
        or cfg["data"] != digest(OUT / ds / "manifest.json")
        or meta["sha256"] != audit["source"]
        or digest(folder / (ds + "-summary.csv")) != audit["summary"]
        or digest(folder / (ds + "-trials.csv")) != audit["outcomes"]
    ):
        raise ValueError(("Inconsistent input", ds, run))
    if run != "frozen":
        snapshot = inspect(run)
        if cfg["source"] != dict(checkpoint=snapshot["selected"], epochs=snapshot["epochs"]):
            raise ValueError("Changed checkpoint")
    elif (
        cfg["source"]["original"]
        != json.loads((OUT / "frozen/eval/val.json").read_text())["source"]["original"]
    ):
        raise ValueError("Different original weights")
    cases = {}
    for i, r in enumerate(read(path, meta)):
        k = r["id"], r["profile"]
        if k in cases or i != r["index"] or r["spec"] != cfg or list(r["methods"]) != names:
            raise ValueError("Repeated or misaligned draw")
        for v in r["methods"].values():
            if (
                len(v["draws"]) != 128
                or set(v["chosen"]) != set(POLICIES)
                or any(len(set(a)) != len(k[1]) for a in v["draws"])
            ):
                raise ValueError("Bad draw")
            for policy, indices in v["chosen"].items():
                if (
                    len(indices) != 8
                    or len({tuple(sorted(v["draws"][j])) for j in indices}) != 8
                    or not all(0 <= j < 128 for j in indices)
                ):
                    raise ValueError("Wrong budget")
        cases[k] = r
    if len(cases) != LENGTH[ds]:
        raise ValueError("Missing condition")
    table = {}
    with (folder / (ds + "-trials.csv")).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = r["id"], r["profile"]
            name = r["model"]
            policy = r["policy"]
            rec = cases[key]
            v = rec["methods"][name]
            token = key, name, policy
            if (
                token in table
                or int(r["draw"]) not in v["chosen"][policy]
                or int(r["budget"]) != 8
                or r["block"] != rec["block"]
                or r["kind"] != rec["kind"]
                or int(r["joint"]) != int(bool(int(r["feasible"])) and float(r["max_mm"]) <= 10)
            ):
                raise ValueError("Mismatched selected draw")
            table[token] = r
    if len(table) != LENGTH[ds] * len(names) * len(POLICIES):
        raise ValueError("Missing metrics")
    return cases, table, audit


def stats(row):
    return dict(
        rho=float(row["rho"]),
        feasible=int(row["feasible"]),
        near=int(row["joint"]),
        joint_rho=int(row["joint"]) * float(row["rho"]),
        max_mm=float(row["max_mm"]),
    )


def aggregate():
    summary = []
    deltas = []
    audit = {}
    for ds in ("val", "fixed", "clear"):
        sources = audit[ds] = {}
        tables = defaultdict(lambda: defaultdict(dict))
        groups = {}
        possible = {}
        for run in RUNS:
            cases, trials, meta = load_run(ds, run)
            sources[run] = dict(local=meta)
            if ds != "clear":
                baseline, old, ref = load_run(ds, run, False)
                sources[run]["full"] = ref
            for k, r in cases.items():
                group = r["part"], r["block"], r["kind"]
                if groups.setdefault(k, group) != group:
                    raise ValueError("Changed partitions")
                for model, v in r["methods"].items():
                    label = ("frozen_" if run == "frozen" else "") + model
                    if possible.setdefault(k, v["possible"]) != v["possible"]:
                        raise ValueError("Unequal support")
                    if ds != "clear":
                        a = baseline[k]["methods"][model]
                        n = 64 if possible[k] else 128
                        if (
                            a["draws"][:n] != v["draws"][:n]
                            or baseline[k]["part"] != r["part"]
                            or a["chosen"]["first"] != v["chosen"]["first"]
                        ):
                            raise ValueError(("Unchanged draws did not replay", ds, run, k, model))
                    for policy in POLICIES:
                        row = stats(trials[k, model, policy])
                        if row["near"] and not possible[k]:
                            raise ValueError("Outside geometry")
                        tables[label, policy][run][k] = row
                        if ds != "clear":
                            o = stats(old[k, model, policy])
                            if policy == "first" and o != row:
                                raise ValueError("Changed control")
                            tables[label + "_plain", policy][run][k] = o
        sources["reachable"] = sum(possible.values())
        sources["n"] = len(possible)
        for r in group_stats(ds, tables, groups):
            r["joint_rho"] /= r["n"]
            if (
                r["kind"] == r["profile"] == "all"
                and r["run"] in ("mean", "frozen")
                and r["policy"] != "first"
            ):
                print(
                    ds,
                    r["method"],
                    r["policy"],
                    *(round(r[k], 4) for k in ["rho", "near", "joint_rho", "feasible", "max_mm"]),
                    flush=True,
                )
            summary.append(r)
        deltas += pairs(
            ds, tables, groups, "axis", ["frozen_original", "original", "ahead"], POLICIES
        )
        if ds != "clear":
            for model in ("frozen_original", *MODELS):
                deltas += pairs(ds, tables, groups, model, [model + "_plain"], POLICIES)
    for key, values in [("summary", summary), ("deltas", deltas)]:
        write_csv(TARGET / (key + ".csv"), values)
    save_json(
        TARGET / "audit.json",
        dict(
            data=audit, summary=digest(TARGET / "summary.csv"), deltas=digest(TARGET / "deltas.csv")
        ),
    )


def export(run):
    ds = "clear"
    cases, trials, audit = load_run(ds, run)
    task = config()["task"]
    ident = "local_" + run
    dst = BASE / ds / (ident + ".jsonl")
    tmp = dst.with_suffix(".tmp")
    names = ["original"] if run == "frozen" else ["original", "ahead", "axis"]
    n = 0
    with tmp.open("w") as f:
        for e, name, ts, obs in eligible_cases(False, True):
            if e["session"] != "261209_S1A2":
                continue
            gravity = x1_task(e, name, obs["pose"])[0]
            for p in ("PPP", "PPPP"):
                if compatible(ts[0], p) != "eligible":
                    continue
                k = key_name(e, name), p
                case = cases.pop(k)
                dest = info(e, name, ts, obs, p)
                q = condition(obs, task, p)
                if case["block"] != dest["session"] or case["kind"] != dest["kind"]:
                    raise ValueError("Unexpected CAD")
                output = {}
                memo = {}
                for model in names:
                    methods = case["methods"][model]
                    for policy in ("ranked", "reserve"):
                        inds = methods["chosen"][policy]
                        paths = [
                            dict(part=case["part"], anchors=methods["draws"][j], draw=j)
                            for j in inds
                        ]
                        geometry(q, paths)
                        for c in paths:
                            a = tuple(c["anchors"])
                            if a not in memo:
                                memo[a] = score(q, a, task, case["part"])
                            c["rho"] = memo[a]
                        winner = pick(paths, 0.0 if policy == "reserve" else 1.0)
                        t = trials[k, model, policy]
                        if (
                            winner["draw"] != int(t["draw"])
                            or (winner["rho"] or 0.0) != float(t["rho"])
                            or (winner["rho"] is not None) != bool(int(t["feasible"]))
                            or abs(winner["max_distance_mm"] - float(t["max_mm"])) > 1e-5
                        ):
                            raise ValueError("Winner mismatch")
                        sol = solution(e, ts, q, winner, False)
                        tag = model + "_" + policy
                        output[tag] = dict(
                            index=paths.index(winner),
                            selected=sol,
                            unique=True,
                            checked=paths,
                            rho=winner["rho"],
                            x1_rho=score(q, winner["anchors"], gravity, winner["part"]),
                        )
                f.write(
                    json.dumps(dict(dest, results=output), separators=(",", ":"), allow_nan=False)
                    + "\n"
                )
                n += 1
                if n % 40 == 0:
                    print(run, "checked", n, flush=True)
    if n != 108 or (dst.is_file() and digest(dst) != digest(tmp)):
        raise ValueError("Input changed")
    tmp.replace(dst)
    save_json(dst.with_suffix(".json"), dict(n=n, models=names, source=audit, sha256=digest(dst)))
    print(run, "verified", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", choices=RUNS)
    a = p.parse_args()
    if a.export:
        export(a.export)
    else:
        aggregate()
