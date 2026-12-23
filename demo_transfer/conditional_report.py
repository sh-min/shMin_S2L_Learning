"""Summarize repeated experiments, pairing by observation before resampling.

Treat each observation and contact count as the repeated unit, then resample
public sequences as clusters. Report a leave-one-session-out range on S1.
No independence assumption for multiple random seeds on the same observation.
"""

import argparse, json
from collections import defaultdict
from statistics import fmean, median, stdev
import numpy as np
from .common import ROOT, digest, save_json
from .condex_tables import BASE, read, trials
from .condex_pairs import bootstrap
from .tables import write_csv

FOLDER = ROOT / "runs/hot3d_study/conditional"
NAMES = ("original", "focused", "ahead")
LENGTH = {"fixed": 399, "clear": 399, "val": 321}


def load_info(p):
    return json.loads(p.read_text())


def inspect(run):
    d = FOLDER / run
    result = load_info(d / "result.json")
    settings = result["settings"]
    history = list(map(json.loads, (d / "history.jsonl").read_text().splitlines()))
    if (
        not result["complete"]
        or settings["run"] != run
        or settings["n"] != 1879
        or digest(d / "history.jsonl") != result["history"]
        or digest(d / "selected.pt") != result["selected"]
        or [r["epoch"] for r in history] != list(range(1, settings["epochs"] + 1))
        or any(r["n"] != settings["n"] for r in history)
        or any(settings[ds] != digest(FOLDER / ds / "manifest.json") for ds in ["val", "train"])
    ):
        raise ValueError("Incomplete or modified run")
    if set(result["scores"]) != set(settings["params"]) or set(result["epochs"]) != set(
        settings["params"]
    ):
        raise ValueError("Scored networks changed")
    if settings.get("refined"):
        meta = load_info(FOLDER / "refined/targets.json")
        if (
            meta["sha256"] != settings["targets_sha256"]
            or meta["manifest"] != settings["train"]
            or meta["n"] != settings["n"]
            or digest(FOLDER / "refined/targets.jsonl") != meta["sha256"]
        ):
            raise ValueError("Changed refined targets")
    for name in settings["params"]:
        best = max(history, key=lambda h: h["score"][name])
        if result["epochs"][name] != best["epoch"] or result["scores"][name] != best["score"][name]:
            raise ValueError("Checkpoint mismatch")
    return result


def read_predictions(run, ds, config, groups):
    path = FOLDER / run / "eval" / (ds + ".jsonl")
    cfg = load_info(path.with_suffix(".json"))
    expected = (
        {"original", "ahead", "prn_stats"} if run == "frozen" else set(config["settings"]["params"])
    )
    if (
        set(cfg["models"]) != expected
        or cfg["ds"] != ds
        or cfg["limit"]
        or cfg["n"] != LENGTH[ds]
        or cfg["data"] != digest(FOLDER / ds / "manifest.json")
        or (
            config
            and (
                cfg["source"]["checkpoint"] != config["selected"]
                or cfg["source"]["epochs"] != config["epochs"]
                or cfg["seed"] != config["settings"]["seed"]
            )
        )
    ):
        raise ValueError("Query set drift")
    result = defaultdict(dict)
    count = 0
    for r in read(path, cfg):
        key = (r["id"], r["profile"])
        count += 1
        if set(r["paths"]) != expected:
            raise ValueError("Unpaired output")
        for method, modes in r["paths"].items():
            if set(modes) != {"greedy", "beam"}:
                raise ValueError("Missing policy")
            for policy, candidates in modes.items():
                if len(candidates) != {"greedy": 1, "beam": 4}[policy]:
                    raise ValueError("Budget mismatch")
                for c in candidates:
                    label = (c["part"], r["block"], r["kind"])
                    if groups.setdefault(key, label) != label:
                        raise ValueError("Different assignments across models")
                    if len(set(c["anchors"])) != len(r["profile"]):
                        raise ValueError("Reused site")
                dest = result[method, policy]
                if key in dest:
                    raise ValueError("Repeated condition")
                best = max(candidates, key=lambda c: c["rho"] if c["rho"] is not None else -1.0)
                feasible = best["rho"] is not None
                dist = best["max_distance_mm"]
                dest[key] = dict(
                    rho=float(best["rho"] or 0.0),
                    feasible=int(feasible),
                    near=int(feasible and dist <= 10),
                    max_mm=dist,
                )
    if count != LENGTH[ds]:
        raise ValueError("Missing trials")
    if config and ds == "val":
        for name in expected:
            avg = fmean(r["rho"] for r in result[name, "beam"].values())
            if not np.isclose(config["scores"][name], avg, atol=1e-7, rtol=1e-7):
                raise ValueError(("Independent validation mismatch", name, avg))
    return result, cfg["sha256"]


def metric_average(arr, k):
    return (
        median(z[k] for z in arr)
        if k == "max_mm"
        else fmean(z[k] for z in arr) if k == "rho" else sum(z[k] for z in arr)
    )


def group_stats(ds, methods, groups):
    values = []
    for (label, policy), rr in methods.items():
        if any(set(block) != set(groups) for block in rr.values()):
            raise ValueError("Cohort mismatch")
        for p in ["all", "PPP", "PPPP"]:
            for kind in ["all"] + sorted(set(g[2] for g in groups.values())):
                keys = sorted(
                    k
                    for k in groups
                    if (k[1] == p or p == "all") and (groups[k][2] == kind or kind == "all")
                )
                if not keys:
                    continue
                per_run = []
                for run, block in rr.items():
                    selected = [block[k] for k in keys]
                    stats = {m: metric_average(selected, m) for m in selected[0]}
                    item = dict(
                        dataset=ds,
                        policy=policy,
                        method=label,
                        profile=p,
                        kind=kind,
                        n=len(keys),
                        run=run,
                        **stats,
                        rho_sd=None,
                        rho_min=None,
                        rho_max=None,
                    )
                    per_run.append(item)
                    values.append(item)
                if label.startswith("frozen_"):
                    continue
                means = {m: fmean(s[m] for s in per_run) for m in selected[0]}
                rho = [s["rho"] for s in per_run]
                values.append(
                    dict(
                        item,
                        run="mean",
                        **means,
                        rho_sd=stdev(rho) if len(rho) > 1 else None,
                        rho_min=min(rho),
                        rho_max=max(rho),
                    )
                )
    return values


def pairs(
    ds,
    methods,
    groups,
    new="ahead",
    baselines=("original", "focused", "frozen_original", "frozen_ahead"),
    policies=("greedy", "beam"),
):
    compare = []
    keys = sorted(groups)
    by_block = defaultdict(list)
    for i, k in enumerate(keys):
        by_block[groups[k][1]].append(i)
    for policy in policies:
        for old in baselines:
            if (old, policy) not in methods:
                continue
            missing = (new, policy) not in methods
            if missing:
                raise ValueError("Missing experimental condition")
            m = methods[new, policy]
            metrics = list(next(iter(m.values()))[keys[0]])

            def collect(method):
                return np.array(
                    [
                        [[d[k][metric] for metric in metrics] for k in keys]
                        for d in methods[method, policy].values()
                    ]
                )

            a, b = collect(old), collect(new)
            paired = b - a
            delta = paired.mean(0)
            sums = np.stack(
                [np.r_[len(ids), delta[ids].sum(0)] for name, ids in sorted(by_block.items())]
            )
            if len(sums) < 2:
                raise ValueError("Need multiple evaluation blocks")
            rest = sums.sum(0) - sums
            omitted = rest[:, 1:] / rest[:, :1]
            bounds = bootstrap(sums) if ds == "val" else None
            for j, metric in enumerate(metrics):
                z = delta[:, j]
                compare.append(
                    dict(
                        dataset=ds,
                        policy=policy,
                        baseline=old,
                        candidate=new,
                        metric=metric,
                        n=len(keys),
                        clusters=len(by_block),
                        baseline_value=a[:, :, j].mean(),
                        value=b[:, :, j].mean(),
                        delta=z.mean(),
                        higher=(z > 1e-8).sum(),
                        tied=(abs(z) <= 1e-8).sum(),
                        lower=(z < -1e-8).sum(),
                        higher_each_seed=(paired[:, :, j] > 1e-8).all(0).sum(),
                        lower_each_seed=(paired[:, :, j] < -1e-8).all(0).sum(),
                        leave_one_out_min=omitted[:, j].min(),
                        leave_one_out_max=omitted[:, j].max(),
                        seq025=bounds[0, j] if bounds is not None else None,
                        seq975=bounds[1, j] if bounds is not None else None,
                    )
                )
    return compare


def physics(run, expected):
    name = "paired_" + run
    file = BASE / "clear" / (name + ".jsonl")
    cfg = load_info(file.with_suffix(".json"))
    if cfg["source"] != expected:
        raise ValueError("Dynamic results from different predictions")
    spec, cur = trials("clear", name)
    if not (
        spec["load"] == "gravity"
        and spec["push_n"] == 5
        and spec.get("axis", [1, 0, 0]) == [1, 0, 0]
        and spec["clear"]
        and spec["force_servo"]
        and spec["dt"] == 0.0005
        and spec["sockets"]
        and spec["tip_norm"] is None
        and spec["source"] == name
    ):
        raise ValueError("Different physics protocol")
    ref = {(r["id"], r["profile"]): r for r in read(file, cfg)}
    if not cur or len(ref) != 108 or any(set(ref) != set(values) for values in cur.values()):
        raise ValueError("Nonmatching 108 conditions")
    out = {}
    for name, values in cur.items():
        method = name.removesuffix("_lp")
        policy = "beam" if method != name else "greedy"
        target = out[method, policy] = {}
        for key, r in values.items():
            case = ref[key]["results"][name]
            if (
                not r["attempted"]
                or case["rho"] != r["rho"]
                or case["selected"]["within10"] != r["near"]
            ):
                raise ValueError("Inconsistent dynamic scoring")
            target[key] = dict(
                kind=r["kind"],
                rho=r["rho"] or 0.0,
                **{
                    s: int(r[s])
                    for s in (
                        "strict",
                        "near_strict",
                        "clean",
                        "pose_hold",
                        "prepush",
                        "bad_collision",
                        "contact_pass",
                    )
                },
            )
    return out


def main(runs, datasets, exclude_dynamics, report):
    results = {r: inspect(r) for r in runs}
    if set(next(iter(results.values()))["settings"]["params"]) != set(NAMES):
        raise ValueError("Use the matched-family report for supplemental models")
    if len({z["settings"]["seed"] for z in results.values()}) != len(runs):
        raise ValueError("Repeated random seeds")
    opts = [
        {k: v for k, v in z["settings"].items() if k not in ("run", "seed")}
        for z in results.values()
    ]
    if not opts or any(opt != opts[0] for opt in opts):
        raise ValueError("Training settings differ")
    folder = FOLDER / report
    folder.mkdir(exist_ok=True, parents=True)
    stats = []
    deltas = []
    dynamics = []
    changes = []
    audit = dict(
        runs=list(runs),
        settings=opts[0],
        checkpoints={r: s["selected"] for r, s in results.items()},
        data={},
        physics=False,
    )
    for ds in datasets:
        tables = defaultdict(dict)
        groups = {}
        audit["data"][ds] = {}
        for run in [*runs, "frozen"]:
            block, sha = read_predictions(run, ds, results.get(run), groups)
            audit["data"][ds][run] = sha
            for (model, policy), d in block.items():
                name = ("frozen_" if run == "frozen" else "") + model
                tables[name, policy][run] = d
        ss = group_stats(ds, tables, groups)
        stats.extend(ss)
        deltas.extend(pairs(ds, tables, groups))
        for s in ss:
            if s["run"] in ("mean", "frozen") and s["profile"] == s["kind"] == "all":
                print(
                    ds,
                    s["policy"],
                    s["method"],
                    *[round(s[k], 4) for k in ("rho", "feasible", "near", "max_mm")],
                    flush=True,
                )
    if not exclude_dynamics and "clear" in datasets:
        tables = defaultdict(dict)
        groups = {}
        for run in [*runs, "frozen"]:
            for (model, policy), d in physics(run, audit["data"]["clear"][run]).items():
                name = ("frozen_" if run == "frozen" else "") + model
                tables[name, policy][run] = {}
                for key, r in d.items():
                    kind = r.pop("kind")
                    group = (None, key[0], kind)
                    if groups.setdefault(key, group) != group:
                        raise ValueError("Inconsistent dynamics")
                    tables[name, policy][run][key] = r
        dynamics = group_stats("dynamic", tables, groups)
        changes = pairs("dynamic", tables, groups)
        for s in dynamics:
            if s["run"] in ("mean", "frozen") and s["profile"] == s["kind"] == "all":
                print(
                    "dynamic",
                    s["policy"],
                    s["method"],
                    *[
                        round(s[k], 3)
                        for k in ("strict", "near_strict", "pose_hold", "bad_collision")
                    ],
                    flush=True,
                )
        audit["physics"] = True
        write_csv(folder / "dynamic.csv", dynamics)
        write_csv(folder / "dynamic-deltas.csv", changes)
    write_csv(folder / "summary.csv", stats)
    write_csv(folder / "deltas.csv", deltas)
    save_json(folder / "audit.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", default=["seed3", "seed17", "seed37"])
    p.add_argument("--datasets", nargs="+", choices=list(LENGTH), default=list(LENGTH))
    p.add_argument("--exclude-dynamics", action="store_true")
    p.add_argument("--report", default="aggregate")
    a = p.parse_args()
    if not all(s.replace("_", "").isalnum() for s in a.runs + [a.report]):
        p.error("Invalid run")
    main(**vars(a))
