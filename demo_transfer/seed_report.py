"""Matched supervised targets across independent fine-tuning orders.

All estimates first average identical conditions over seeds. For a paired
difference, resample validation sequences with all their clips and profiles
together. For four private sessions use leave-one-session-out only.
"""

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from statistics import fmean
import numpy as np
from .common import RUN, digest, save_json
from .condex_pairs import bootstrap
from .tables import write_csv

ROOT = RUN / "condex"
ARCH = ROOT / "architecture"
FORCE = ROOT / "preload"
STUDY = RUN.parent / "hot3d_study"
LABELS = {"one_axis_metric": "single_mix", "one_region10": "region10", "one_region30": "region30"}
ORIG = "original"
POP = {"both": 436, "hot3d_val": 321, "fixed": 399, "leg": 42, "top": 66}
FIELDS = ("rho", "feasible", "near", "joint_rho", "max_mm")
AXES = ("px", "nx", "py", "ny", "pz", "nz")
HELD = ("success", "near_success", "all_six", "none", *AXES)


def dirname(seed):
    return "regional" if seed == 3 else "s" + str(seed)


def variant(m, seed):
    return m if seed == 3 or m == ORIG else m + "_s" + str(seed)


def read_csv(file, sig, book):
    if digest(file) != sig:
        raise ValueError("Changed source " + str(file))
    book[str(file.relative_to(ROOT))] = sig
    with file.open(encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def validate_targets():
    audit = json.loads((STUDY / "region_search/summary.json").read_text())
    fingerprints = {}
    with (STUDY / "single_mix/val.jsonl").open("rb") as fp:
        config = json.loads(fp.readline())
        raw = fp.read()
    for source in LABELS.values():
        checks = {k: digest(STUDY / source / (k + ".jsonl")) for k in ("train", "val")}
        size = source.removeprefix("region")
        spec = (
            audit["info"]["source"]
            if source == "single_mix"
            else {k: audit["files"][size + "_" + k] for k in checks}
        )
        if checks != spec:
            raise ValueError("Unverified source files")
        with (STUDY / source / "val.jsonl").open("rb") as fp:
            cfg = json.loads(fp.readline())
            row = cfg.pop("coordinate_refinement", None)
            if source != "single_mix" and (
                not row
                or row["threshold_mm"] != int(size)
                or row["source"] != audit["info"]["source"]
                or row["search"] != audit["search"]
                or row["recipe"] != audit["info"]["recipe"]
            ):
                raise ValueError("Changed search procedure")
            if cfg != config or fp.read() != raw:
                raise ValueError("Validation examples changed")
        fingerprints[source] = checks
    return fingerprints


def check_runs(seeds):
    shared = None
    results = []
    fingerprints = validate_targets()
    for seed in seeds:
        summary = json.loads((ARCH / (dirname(seed) + ".json")).read_text())
        for model, source in LABELS.items():
            run = variant(model, seed)
            path = STUDY / run
            w = summary["weights"][run]
            h = list(map(json.loads, (path / "fit.jsonl").read_text().splitlines()))
            opt = w["options"]
            if (
                not h
                or any(z["options"] != opt for z in h)
                or [z["epoch"] for z in h] != [1, 2, 3]
                or opt["seed"] != seed
                or opt["labels"] != "runs/hot3d_study/" + source
                or opt["init"] != "runs/hot3d_study/prn_stats/fit.best.pt"
                or not opt["round_axes"]
                or not opt["metric_targets"]
                or digest(path / "fit.best.pt") != w["checkpoint_sha256"]
                or any(
                    z["metrics"]["train"]["samples"] != 6375
                    or z["metrics"]["val"]["samples"] != 756
                    for z in h
                )
            ):
                raise ValueError("Changed training protocol " + run)
            common = {k: v for k, v in opt.items() if k not in ("out", "seed", "labels")}
            if shared is None:
                shared = common
            if common != shared:
                raise ValueError("Confounded runs")
            high = max(h, key=lambda z: z["metrics"]["score"])
            if high["epoch"] != w["epoch"]:
                raise ValueError("Unmatched validation checkpoint " + run)
            results.append(
                dict(
                    model=model,
                    seed=seed,
                    run=run,
                    labels=source,
                    train_sha256=fingerprints[source]["train"],
                    val_sha256=fingerprints[source]["val"],
                    checkpoint_sha256=w["checkpoint_sha256"],
                    n_parameters=w["params"],
                    epoch=w["epoch"],
                    score=high["metrics"]["score"],
                    seconds=sum(z["metrics"]["seconds"] for z in h),
                )
            )
    if len(set(r["n_parameters"] for r in results)) != 1:
        raise ValueError("Changed architecture")
    return results


def static_rows(seed, book):
    name = dirname(seed)
    mapping = {variant(n, seed): n for n in [ORIG, *LABELS]}
    fold = ARCH / (name + "_policy")
    src = json.loads((fold / "manifest.json").read_text())
    expected = {}
    for r in read_csv(fold / "trials.csv", src["outputs"]["trials"], book):
        if r["model"] not in mapping:
            continue
        k = r["dataset"], mapping[r["model"]], r["id"], r["profile"]
        if r["policy"] != "near":
            expected[k, r["policy"]] = (
                r["anchors"],
                float(r["rho"]),
                int(r["feasible"]),
                int(r["checks"]),
            )
        vals = [float(r[f]) for f in FIELDS]
        if vals[2] != (vals[1] and vals[4] <= 10.0) or vals[3] != vals[0] * vals[2]:
            raise ValueError("Bad proximity")
        yield *k, r["policy"], r["block"], int(r["checks"]), vals
    meta = json.loads((ARCH / (name + ".json")).read_text())
    for r in read_csv(ARCH / (name + "-trials.csv"), meta["sha256"]["trials"], book):
        if r["model"] not in mapping or r["policy"] == "shared":
            continue
        k = r["dataset"], mapping[r["model"]], r["id"], r["profile"]
        ok = int(r["feasible"] == "True")
        val = float(r["rho"] or 0.0)
        if r["policy"] == "greedy":
            near = int(r["near_feasible"] == "True")
            yield *k, "greedy", r["cluster"], int(r["checked"]), [
                val,
                ok,
                near,
                near * val,
                float(r["max_mm"]),
            ]
        else:
            exp = expected.pop((k, {"beam_top": "first", "beam_best": "best"}[r["policy"]]))
            if (
                r["anchors"] != exp[0]
                or abs(exp[1] - val) > 1e-7
                or (ok, int(r["checked"])) != exp[2:]
            ):
                raise ValueError(
                    ("Original rank or budget changed", k, r["policy"], exp, r["anchors"])
                )
    if expected:
        raise ValueError("Missing original-policy checks")


def dynamic_rows(seed, book):
    name = dirname(seed)
    mapping = {variant(n, seed): n for n in [ORIG, *LABELS]}
    fold = FORCE / ("full_regional" if seed == 3 else "full_" + name)
    meta = json.loads((fold / "manifest.json").read_text())
    for r in read_csv(fold / "per-condition.csv", meta["records"], book):
        if r["model"] not in mapping:
            continue
        if r["run"] != (
            "free"
            if r["model"] == ORIG
            else "axes" if seed == 3 and r["model"] == "one_axis_metric" else name
        ):
            raise ValueError("Incorrect force run")
        n = int(r["success"])
        directions = [int(r[f]) for f in AXES]
        if (
            n != sum(directions)
            or int(r["all_six"]) != int(n == 6)
            or r["near"] not in ("True", "False")
        ):
            raise ValueError("Inconsistent force verdict")
        yield r["kind"], mapping[r["model"]], r["id"], r["profile"], r["policy"], r["id"], 6, [
            n,
            n * int(r["near"] == "True"),
            int(n == 6),
            int(n == 0),
            *directions,
        ]


def effect(seedarr, cl, metrics, d, pol, ref, model, profile):
    dif = seedarr[model] - seedarr[ref]
    delta = dif.mean(0)
    groups = defaultdict(list)
    for k, block in enumerate(cl):
        groups[block].append(k)
    totals = np.stack([np.r_[len(ix), delta[ix].sum(0)] for _, ix in sorted(groups.items())])
    omit = totals.sum(0) - totals
    omit = omit[:, 1:] / omit[:, 0:1]
    limits = bootstrap(totals) if d in ("both", "hot3d_val") and profile == "all" else None
    for j, metric in enumerate(metrics):
        x = delta[:, j]
        each = dif[:, :, j]
        yield dict(
            dataset=d,
            policy=pol,
            profile=profile,
            base=ref,
            model=model,
            metric=metric,
            n=len(delta),
            clusters=len(groups),
            original=seedarr[ref][:, :, j].mean(),
            current=seedarr[model][:, :, j].mean(),
            delta=x.mean(),
            min_seed_delta=each.mean(1).min(),
            max_seed_delta=each.mean(1).max(),
            higher=int(sum(x > 1e-8)),
            tied=int(sum(abs(x) <= 1e-8)),
            lower=int(sum(x < -1e-8)),
            higher_all_seeds=int((each > 1e-8).all(0).sum()),
            lower_all_seeds=int((each < -1e-8).all(0).sum()),
            omit_min=omit[:, j].min(),
            omit_max=omit[:, j].max(),
            low=limits[0, j] if limits is not None else None,
            high=limits[1, j] if limits is not None else None,
        )


def assemble(seeds, book, force=False):
    make_rows = dynamic_rows if force else static_rows
    metrics = HELD if force else FIELDS
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    shared = {}
    for seed in seeds:
        for ds, model, tag, p, pol, block, budget, vals in make_rows(seed, book):
            k = tag, p
            group = groups[ds, pol][model][seed]
            if k in group or shared.setdefault((ds, pol, k), (block, budget)) != (block, budget):
                raise ValueError("Mismatched trial sets")
            group[k] = vals
    totals = []
    changes = []
    detail = []
    expected = (
        {("leg", i) for i in ("base", "five", "mean", "balanced")}
        | {("top", i) for i in ("base", "five", "mean", "balanced")}
        if force
        else {
            (d, i)
            for d in ("both", "hot3d_val", "fixed")
            for i in ("greedy", "first", "best", "near")
            if (d, i) != ("both", "greedy")
        }
    )
    if set(groups) != expected:
        raise ValueError("Missing policy")
    for (ds, pol), models in sorted(groups.items()):
        names = list(LABELS) if ds == "both" else [ORIG, *LABELS]
        all_keys = sorted(models[names[0]][seeds[0]])
        if (
            set(models) != set(names)
            or len(all_keys) != POP[ds]
            or any(sorted(models[m][s]) != all_keys for m in names for s in seeds)
        ):
            raise ValueError("Incomplete pairs")
        for profile in ("all", "PPP", "PPPP"):
            keys = [k for k in all_keys if profile == "all" or k[1] == profile]
            cl = [shared[ds, pol, k][0] for k in keys]
            budget = fmean(shared[ds, pol, k][1] for k in keys)
            seedarr = {}
            for m in names:
                mat = np.array([[models[m][s][k] for k in keys] for s in seeds])
                if m == ORIG and not (mat == mat[0]).all():
                    raise ValueError("Changed release")
                seedarr[m] = mat

                def summary(identifier, a):
                    avg = dict(zip(metrics, a.mean(0)))
                    cnt = {
                        k: avg[k] * len(keys) for k in metrics if force or k in ("feasible", "near")
                    }
                    if force:
                        avg = dict(
                            strict_rate=avg["success"] / 6.0, near_rate=avg["near_success"] / 6.0
                        )
                    return dict(
                        dataset=ds,
                        policy=pol,
                        model=m,
                        profile=profile,
                        seed=identifier,
                        n=len(keys),
                        checks=budget,
                        **{**avg, **cnt},
                    )

                if m == ORIG:
                    totals.append(summary("released", mat[0]))
                else:
                    totals.extend(summary(s, z) for s, z in zip(seeds, mat))
                    totals.append(summary("mean", mat.mean(0)))
                if profile == "all":
                    for (i, p), b, z in zip(keys, cl, mat.mean(0)):
                        detail.append(
                            dict(
                                dataset=ds,
                                policy=pol,
                                model=m,
                                id=i,
                                profile=p,
                                block=b,
                                **dict(zip(metrics, z)),
                            )
                        )
                    r = totals[-1]
                    if pol in ("best", "near", "five", "balanced"):
                        print(
                            ds,
                            pol,
                            m,
                            *[
                                round(r[t], 4)
                                for t in (
                                    ("success", "near_success", "all_six")
                                    if force
                                    else ("rho", "feasible", "near", "joint_rho")
                                )
                            ],
                            flush=True,
                        )
            for b, m in combinations(names, 2):
                changes.extend(effect(seedarr, cl, metrics, ds, pol, b, m, profile))
    return {"summary": totals, "deltas": changes, "conditions": detail}


def main(seeds, folder, static_only):
    if not seeds or seeds != [3, 17, 37][: len(seeds)]:
        raise ValueError("Unexpected seed list")
    folder.mkdir(exist_ok=True, parents=True)
    book = {}
    results = {"training": check_runs(seeds)}
    for f in ([False] if static_only else [False, True]):
        prefix = "mujoco" if f else "static"
        for key, rows in assemble(seeds, book, f).items():
            results[prefix + "-" + key] = rows
    files = {}
    for name, block in results.items():
        p = folder / (name + ".csv")
        write_csv(p, block)
        files[p.name] = digest(p)
    save_json(
        folder / "manifest.json",
        dict(
            seeds=seeds,
            inputs=book,
            outputs=files,
            grouping="Identical cases averaged across training seeds before paired sequence or session analysis",
            unit="Static differences are per observation. Dynamic success differences are directions per grasp.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[3, 17, 37])
    p.add_argument("--static-only", action="store_true")
    p.add_argument("--name", default="seeds")
    args = p.parse_args()
    if not args.name.replace("_", "").isalnum():
        p.error("Invalid path")
    main(args.seeds, ARCH / args.name, args.static_only)
