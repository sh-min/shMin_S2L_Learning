"""Compare quality predictors on frozen blind draws before any LP verification.

A single source of 128 draws per decoder and case is used for all rerankers.
Selections of every arm are persisted before solving any LPs. Caching identical
tuples does not change the number of physical checks available to any policy.
"""

import argparse, csv, json, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from contactnet.quality import load_scorer
from contactnet.decoding import estimate, geometry, select
from contactnet.teacher import score
from .conditional_model import Population
from .conditional_report import group_stats, pairs, inspect, LENGTH
from .condex_hot3d import config
from .condex_tables import read
from .common import digest, save_json
from .distance_beam import pick
from .infer import HOT, PATHS
from .sample_decoders import OPTIONS, DIR
from .tables import write_csv

RUNS = ["frozen"] + [f"seed{n}_{suffix}" for n in (3, 17, 37) for suffix in ("e24", "mechanics")]
TARGET = DIR / "rerank"
QUALITY = ("quality", "mixquality", "mixquality_axis")
POLICIES = ("top1", "ranked", "reserve")


def load_inputs(ds, data):
    rows = {}
    sources = {}
    for run in RUNS:
        folder = DIR / "runs" / run
        path = folder / (ds + "-blind.jsonl")
        meta = json.loads(path.with_suffix(".json").read_text())
        cfg = meta["settings"]
        expected = (
            ["original", "prn_stats", "one_rho"]
            if run == "frozen"
            else ["axis"] if run.endswith("mechanics") else ["original", "ahead"]
        )
        if (
            cfg["models"] != expected
            or cfg["dataset"] != ds
            or cfg["quality"] != digest(PATHS["round"][1])
            or cfg["options"] != OPTIONS
            or cfg["n"] != len(data.index)
            or cfg["n"] != LENGTH[ds]
            or cfg["data"] != digest(data.folder / "manifest.json")
            or cfg["batch"] != 32
            or cfg["device"] != "cuda"
        ):
            raise ValueError("Different draw distribution")
        if run != "frozen" and inspect(run)["selected"] != cfg["source"]["checkpoint"]:
            raise ValueError("Stale checkpoint")
        sources[run] = meta["sha256"]
        for i, r in enumerate(read(path, meta)):
            if r["spec"] != cfg or r["index"] != i or list(r["methods"]) != expected:
                raise ValueError("Inconsistent draw sequence")
            header = {k: r[k] for k in ("id", "profile", "kind", "block", "part")}
            previous = rows.setdefault(i, dict(info=header, methods={}))
            if header != previous["info"]:
                raise ValueError("Unpaired observations")
            for model, v in r["methods"].items():
                key = (run, model)
                if key in previous["methods"] or len(v["draws"]) != OPTIONS["count"]:
                    raise ValueError("Repeated decoder or changed count")
                previous["methods"][key] = v
    if len(rows) != LENGTH[ds] or any(len(row["methods"]) != 12 for row in rows.values()):
        raise ValueError("Incomplete sample archive")
    return sources, rows


def check_case(data, i, source):
    case, x, label = data.item(i)
    if label is not None or dict(case, part=x["part"]) != source["info"]:
        raise ValueError("Incompatible case")
    return case, x


def shortlist(paths, n):
    items = select(
        paths,
        OPTIONS["budget"],
        OPTIONS["quality_penalty"],
        deduplicate=True,
        reserve_near=n,
        distance_limit_mm=OPTIONS["limit_mm"],
        method="quality",
    )
    if len(items) != 8:
        raise ValueError("Unequal LP budget")
    return [c["draw"] for c in items]


@torch.inference_mode()
def commit(ds, data, rows, sources, device, out, limit):
    cfg = config()
    if data.task != cfg["task"]:
        raise ValueError("Changed wrench")
    ckpts = {k: HOT / k / "quality.best.pt" for k in QUALITY}
    nets = {k: load_scorer(p, data.task, cfg["split"], device) for k, p in ckpts.items()}
    n = min(limit or len(rows), len(rows))
    path = out / (ds + "-choices.jsonl")
    meta = dict(
        sources=sources,
        quality={k: digest(p) for k, p in ckpts.items()},
        device=device,
        n=n,
        options=OPTIONS,
        dataset=ds,
    )
    if path.with_suffix(".json").exists():
        old = json.loads(path.with_suffix(".json").read_text())
        if dict(meta, sha256=digest(path)) != old:
            raise ValueError("Previously committed selections differ")
        return path, old
    start = time.monotonic()
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for i in range(n):
            src = rows[i]
            case, x = check_case(data, i, src)
            q = x["q"]
            packs = []
            for (run, name), m in src["methods"].items():
                a = np.asarray(m["draws"])
                if (
                    a.shape != (128, len(case["profile"]))
                    or a.min() < 0
                    or a.max() >= x["mask"].shape[1]
                    or not x["mask"].numpy()[np.arange(a.shape[1])[None], a].all()
                    or np.any(np.diff(np.sort(a, axis=1), axis=1) == 0)
                ):
                    raise ValueError("Invalid draw")
                paths = [
                    dict(draw=j, part=x["part"], anchors=ids) for j, ids in enumerate(m["draws"])
                ]
                packs.append((run, name, paths))
            batch = [c for _, _, paths in packs for c in paths]
            geometry(q, batch)
            choices = []
            for key, scorer in nets.items():
                if key == QUALITY[0]:
                    # Preserve the reference's batch shape for a bitwise index check.
                    for _, _, paths in packs:
                        estimate(q, paths, data.task, scorer)
                else:
                    estimate(q, batch, data.task, scorer)
                for run, name, paths in packs:
                    ranked = shortlist(paths, 0)
                    reserve = shortlist(paths, OPTIONS["near"])
                    if key == QUALITY[0]:
                        ref = src["methods"][run, name]["chosen"]
                        if ranked != ref["ranked"] or reserve != ref["reserve"]:
                            raise ValueError(("Reference draw mismatch", ds, i, run, name))
                    choices.append(
                        dict(run=run, model=name, scorer=key, ranked=ranked, reserve=reserve)
                    )
            stream.write(
                json.dumps(dict(i=i, **case, choices=choices), separators=(",", ":")) + "\n"
            )
            if i % 50 == 0:
                print(ds, "commit", i + 1, round(time.monotonic() - start, 2), flush=True)
    tmp.replace(path)
    meta.update(sha256=digest(path))
    save_json(path.with_suffix(".json"), meta)
    return path, meta


def verify(ds, data, rows, path, meta, out, full):
    trials = []
    groups = {}
    tables = defaultdict(lambda: defaultdict(dict))
    start = time.monotonic()
    count = 0
    for i, row in enumerate(read(path, meta)):
        src = rows[i]
        case, x = check_case(data, i, src)
        if row["i"] != i or not all(row[k] == v for k, v in case.items()):
            raise ValueError("Unpaired selections")
        key = case["id"], case["profile"]
        if key in groups:
            raise ValueError("Duplicate query")
        groups[key] = (x["part"], case["block"], case["kind"])
        q = x["q"]
        memo = {}
        all_entries = {}
        for choice in row["choices"]:
            run, model, rank = choice["run"], choice["model"], choice["scorer"]
            record = src["methods"][run, model]
            tag = (run, model, rank)
            if tag in all_entries:
                raise ValueError("Repeated method")
            ordered = {}
            for policy in POLICIES:
                selected = choice["ranked"][:1] if policy == "top1" else choice[policy]
                if len(selected) != (1 if policy == "top1" else 8) or len(
                    {tuple(sorted(record["draws"][j])) for j in selected}
                ) != len(selected):
                    raise ValueError("Repeated LP check")
                items = []
                for j in selected:
                    a = tuple(record["draws"][j])
                    k = a
                    if k not in memo:
                        memo[k] = score(q, a, data.task, x["part"])
                    items.append(dict(draw=j, part=x["part"], anchors=list(a), rho=memo[k]))
                ordered[policy] = items
            all_entries[tag] = ordered
        count += len(memo)
        flat = [c for entry in all_entries.values() for v in entry.values() for c in v]
        geometry(q, flat)
        for (run, model, rank), entry in all_entries.items():
            tag = ("frozen_" if run == "frozen" else "") + model + "_" + rank
            for policy, candidates in entry.items():
                item = pick(candidates, 0.0 if policy == "reserve" else 1.0)
                feasible = item["rho"] is not None
                stats = dict(
                    rho=float(item["rho"] or 0.0),
                    feasible=int(feasible),
                    near=int(feasible and item["max_distance_mm"] <= 10),
                    max_mm=item["max_distance_mm"],
                )
                tables[tag, policy][run][key] = stats
                trials.append(
                    dict(
                        **case,
                        run=run,
                        model=model,
                        scorer=rank,
                        policy=policy,
                        draw=item["draw"],
                        **stats,
                    )
                )
        if i % 50 == 0:
            print(ds, "LP", i + 1, count, round(time.monotonic() - start, 1), flush=True)
    if len(groups) != meta["n"] or len(trials) != len(groups) * 12 * 3 * 3:
        raise ValueError("Missing outcomes")
    stats = group_stats(ds, tables, groups)
    for s in stats:
        if s["profile"] == s["kind"] == "all" and s["run"] in ("mean", "frozen"):
            print(ds, s["method"], s["policy"], round(s["rho"], 5), round(s["near"], 1), flush=True)
    if full:
        with (DIR / "summary.csv").open(encoding="utf-8-sig") as f:
            ref = {
                (r["method"], r["run"], r["policy"]): r
                for r in csv.DictReader(f)
                if r["dataset"] == ds and r["kind"] == r["profile"] == "all"
            }
        for s in stats:
            if (
                s["profile"] == s["kind"] == "all"
                and s["method"].endswith("_quality")
                and s["policy"] in ("ranked", "reserve")
            ):
                baseline = ref[s["method"][:-8], s["run"], s["policy"]]
                for k in ("rho", "feasible", "near"):
                    if abs(float(baseline[k]) - s[k]) > 1e-6:
                        raise ValueError((s, baseline))
    delta = []
    if full:
        for model in (
            "frozen_original",
            "frozen_prn_stats",
            "frozen_one_rho",
            "original",
            "ahead",
            "axis",
        ):
            a, b, c = [model + "_" + s for s in QUALITY]
            delta += pairs(ds, tables, groups, b, [a], POLICIES)
            delta += pairs(ds, tables, groups, c, [a, b], POLICIES)
        for rank in QUALITY:
            delta += pairs(
                ds,
                tables,
                groups,
                "axis_" + rank,
                [m + "_" + rank for m in ("original", "frozen_original", "ahead")],
                POLICIES,
            )
    outputs = {}
    for k, arr in [("trials", trials), ("summary", stats), ("deltas", delta)]:
        if arr:
            file = out / (ds + "-" + k + ".csv")
            write_csv(file, arr)
            outputs[k] = digest(file)
    save_json(
        out / (ds + "-audit.json"),
        dict(source=meta["sha256"], files=outputs, unique_physical_checks=count),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["val", "fixed"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("Invalid limit")
    ds = a.dataset
    out = TARGET if not a.limit else TARGET / ("debug" + str(a.limit))
    out.mkdir(exist_ok=True, parents=True)
    data = Population(ds)
    sources, rows = load_inputs(ds, data)
    path, meta = commit(ds, data, rows, sources, a.device, out, a.limit)
    verify(ds, data, rows, path, meta, out, not a.limit)


if __name__ == "__main__":
    main()
