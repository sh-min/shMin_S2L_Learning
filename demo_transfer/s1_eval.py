"""Paired evaluation on 261209. Predictions and archive replay use the same LP budgets.

Report the 106 unique conditions and the previous 108-row convention separately.
This script has no optimizer and makes no choice of epoch or model.
"""

import argparse
import json
import time
from collections import defaultdict
from functools import lru_cache

import torch

from contactnet.decoding import geometry
from contactnet.teacher import score

from .common import DATA, RUN, digest, save_json
from .condex_tables import read
from .gravity import x1_task
from .infer import solution
from .s1_data import (
    OUT,
    SPLITS,
    SURFACES,
    TASK,
    compact,
    query,
    rows,
    train_key,
)
from .s1_fit import arguments, before_or_after, case_list, metrics, predict, select
from .tables import write_csv

PRED = RUN / "condex"
DEST = OUT / "evaluation"
RULES = ("greedy", "first", "best", "near")
METRICS = ("rho", "support", "near", "joint_rho", "max_mm", "gravity_rho", "gravity_support")


def held_index():
    records = {train_key(r): r for r in rows("held", False)}
    if len(records) != 108 or sum(r["unique"] for r in records.values()) != 106:
        raise ValueError("Invalid S1 assessment split")
    return records


@lru_cache(maxsize=1)
def scenes():
    doc = json.loads((DATA / (SPLITS["held"][0] + ".json")).read_text())
    return {e["id"] + "_" + t["name"]: (e, [t]) for e in doc["frames"] for t in e["targets"]}


def load_records(path, session_key="session"):
    manifest = json.loads(path.with_suffix(".json").read_text())
    data = {}
    for r in read(path, manifest):
        if r[session_key] != SPLITS["held"][0]:
            continue
        k = train_key(r)
        if k in data:
            raise ValueError("Duplicate prediction")
        data[k] = r
    if data.keys() != held_index().keys():
        raise ValueError("Unpaired session")
    return data, manifest


def prior(surface, model, ref, cases):
    if model == "original":
        return {
            k: {
                "beam": v["results"]["original_beam"]["checked"],
                "greedy": v["results"]["original"]["checked"],
            }
            for k, v in ref.items()
        }
    case = next(c for c in cases if model == c.source)
    if surface == "fixed":
        data, cfg = load_records(PRED / "architecture" / ("fixed-" + model + ".jsonl"), "block")
        if cfg["checkpoint_sha256"] != digest(case.path) or cfg["device"] != "cpu":
            raise ValueError("Mismatched original source")
        return {k: {key: v["paths"][key] for key in ("beam", "greedy")} for k, v in data.items()}
    folder = "regional" if case.seed == 3 else "s" + str(case.seed)
    data, cfg = load_records(PRED / "clear" / (folder + ".jsonl"))
    if cfg["models"][model] != digest(case.path):
        raise ValueError("Incorrect source checkpoint")
    return {
        k: {
            "beam": v["results"][model + "_lp"]["checked"],
            "greedy": v["results"][model]["checked"],
        }
        for k, v in data.items()
    }


def check_paths(q, paths, budget, memo):
    if not (len(paths["greedy"]) == 1 and len(paths["beam"]) == budget and budget in (4, 8)):
        raise ValueError("Unfair LP budget")
    decoded = paths["beam"] + paths["greedy"]
    saved = [c["max_distance_mm"] for c in decoded]
    geometry(q, decoded)
    for c, mm in zip(decoded, saved, strict=True):
        ids = tuple(c["anchors"])
        if abs(c["max_distance_mm"] - mm) > 0.0005:
            raise ValueError("Distance drift")
        if ids not in memo:
            memo[ids] = None if len(set(ids)) != len(ids) else score(q, ids, TASK, c["part"])
        value = memo[ids]
        if (value is None) != (c["rho"] is None) or (
            value is not None and abs(c["rho"] - value) > 1.0e-6
        ):
            raise ValueError("LP failed replay")


def choices(paths):
    b = paths["beam"]
    return {
        "greedy": paths["greedy"][0],
        "first": b[0],
        "best": b[select(b)],
        "near": b[select(b, True)],
    }


def collect(r, surface, ref, paths, model, q, cache):
    e, targets = scenes()[r["id"]]
    task = x1_task(e, r["part"], q["pose"])[0]
    result = []
    for rule, c in choices(paths).items():
        ids = tuple(c["anchors"])
        if ids not in cache:
            cache[ids] = score(q, ids, task, c["part"]) if len(set(ids)) == len(ids) else None
        g = cache[ids]
        result.append(
            dict(
                id=r["id"],
                profile=r["profile"],
                unique=r["unique"],
                surface=surface,
                kind=r["kind"],
                k=r["keyframe"],
                model=model,
                rule=rule,
                budget=ref["matched_beam"] if rule in ("best", "near") else 1,
                **metrics(c),
                gravity_rho=g or 0.0,
                gravity_support=int(g is not None),
            )
        )
    b = paths["beam"]
    idx = select(b)
    c = b[idx]
    ids = tuple(c["anchors"])
    sol = solution(e, targets, q, c, False)
    if abs(max(gr["distance_mm"] for gr in sol["groups"]) - sol["max_mm"]) > 0.0005:
        raise ValueError("Invalid pose mapping")
    if model == "original" and (
        idx != ref["results"]["original_lp"]["index"]
        or cache[ids] != ref["results"]["original_lp"]["x1_rho"]
    ):
        raise ValueError("Original result mismatch")
    return result, {
        "selected": sol,
        "index": idx,
        "rho": c["rho"],
        "x1_rho": cache[ids],
        "unique": len(set(ids)) == len(ids),
        "checked": b,
    }


def summarize(data, fields=METRICS):
    buckets = defaultdict(list)
    for r in data:
        for scope in ["unique", "events"] if r["unique"] else ["events"]:
            for p in ("all", r["profile"]):
                for kind in ("all", r["kind"]):
                    k = scope, r["surface"], r["model"], r["rule"], kind, p
                    buckets[k].append(r)
    out = []
    for (scope, s, m, rule, kind, p), records in buckets.items():
        n = len(records)
        if kind == p == "all" and n != {"unique": 106, "events": 108}[scope]:
            raise ValueError("Unexpected denominator")
        out.append(
            dict(
                scope=scope,
                surface=s,
                model=m,
                rule=rule,
                kind=kind,
                profile=p,
                n=n,
                **{k: sum(r[k] for r in records) / n for k in fields},
            )
        )
    return out


def paired(data, cases):
    groups = defaultdict(dict)
    for r in data:
        if r["unique"]:
            a = groups[r["surface"], r["rule"], r["id"], r["kind"], r["profile"]]
            if r["model"] in a:
                raise ValueError("Duplicate method")
            a[r["model"]] = r

    def treatment(c):
        return c.name.rsplit("_s", 1)[0]

    variants = list(dict.fromkeys(map(treatment, cases)))
    records = []
    for v in variants:
        matches = [c for c in cases if treatment(c) == v]
        for source in ("before", "original"):
            for (s, rule, tag, kind, p), row in groups.items():
                out = {
                    "surface": s,
                    "rule": rule,
                    "id": tag,
                    "kind": kind,
                    "profile": p,
                    "compare": source,
                    "model": v,
                    "model_seeds": len(matches),
                }
                for k in METRICS:
                    after = [row[c.name][k] for c in matches]
                    before = [
                        row[c.source if source == "before" else "original"][k] for c in matches
                    ]
                    out["before_" + k] = sum(before) / len(before)
                    out["after_" + k] = sum(after) / len(after)
                    out["delta_" + k] = out["after_" + k] - out["before_" + k]
                records.append(out)
    buckets = defaultdict(list)
    for r in records:
        for kind in ("all", r["kind"]):
            for p in ("all", r["profile"]):
                buckets[r["surface"], r["rule"], r["compare"], r["model"], kind, p].append(r)
    summary = []
    for (s, rule, compare, method, kind, p), group in buckets.items():
        n = len(group)
        delta = [r["delta_rho"] for r in group]
        up = sum(d > 1.0e-6 for d in delta)
        down = sum(d < -1.0e-6 for d in delta)
        table = {
            "surface": s,
            "rule": rule,
            "compare": compare,
            "model": method,
            "kind": kind,
            "profile": p,
            "n": n,
            "model_seeds": group[0]["model_seeds"],
            "up": up,
            "down": down,
            "tie": n - up - down,
        }
        for k in METRICS:
            for key in ("before_", "after_", "delta_"):
                table[key + k] = sum(r[key + k] for r in group) / n
        summary.append(table)
    return records, summary


def predictions(case, folder, surface, held, source):
    """Keep a single CPU model resident. Reuse only complete, verified scene lists."""
    net, meta = before_or_after(case, "cpu")
    directory = folder / "predictions"
    directory.mkdir(exist_ok=True)
    path = directory / (case.name + "-" + surface + ".jsonl")
    manifest = path.with_suffix(".json")
    settings = {
        "version": 1,
        "method": meta,
        "surface": surface,
        "reference": source,
        "n": len(held),
        "device": "cpu",
    }
    if not path.exists() or not manifest.exists():
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for r in held.values():
                paths = predict(net, query(r, surface), include_greedy=True)
                rec = {"id": r["id"], "profile": r["profile"], "paths": paths}
                f.write(compact(rec) + "\n")
        tmp.replace(path)
        save_json(manifest, {"settings": settings, "sha256": digest(path)})
    check = json.loads(manifest.read_text())
    if check["settings"] != settings:
        raise ValueError("Changed model, scene, or decoding settings")
    decoded = list(read(path, check))
    if [train_key(r) for r in decoded] != list(held):
        raise ValueError("Missing, duplicate or reordered input")
    print("checked", surface, case.name, len(decoded), flush=True)
    return {train_key(r): r["paths"] for r in decoded}, meta


@torch.inference_mode()
def evaluate(cases, reference_only, name):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not name.replace("_", "").isalnum():
        raise ValueError("Invalid output name")
    if not reference_only and any(not (c.directory / "complete.json").exists() for c in cases):
        raise ValueError("Finish the entire training set before assessing transfer")
    start = time.monotonic()
    folder = DEST / name
    folder.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(["original"] + [c.source for c in cases]))
    trained = [] if reference_only else cases
    book = {
        "training": {},
        "inputs": {},
        "device": "cpu",
        "sources": {c.source: digest(c.path) for c in cases},
        "reference_only": reference_only,
        "unique_conditions": 106,
        "events": 108,
    }
    results = []
    for s in SURFACES:
        ref, cfg = load_records(PRED / s / "verified.jsonl")
        base = {m: prior(s, m, ref, cases) for m in methods}
        held = held_index()
        for case in trained:
            base[case.name], meta = predictions(case, folder, s, held, cfg["sha256"])
            if book["training"].setdefault(case.name, meta) != meta:
                raise ValueError("Model changed between surfaces")
        output = folder / (s + ".jsonl")
        with output.with_suffix(".tmp").open("w") as f:
            for j, (k, r) in enumerate(held.items(), 1):
                q = query(r, s)
                z = ref[k]
                if (
                    z["surface"] != q["meta"]["surface"]
                    or z["target"] != r["part"]
                    or z["kind"] != r["kind"]
                ):
                    raise ValueError("Mismatched surfaces")
                record = {key: v for key, v in z.items() if key != "results"}
                record["results"] = {}
                expected = z["matched_beam"]
                lp_cache = {}
                gravity = {}
                for model, table in base.items():
                    paths = table[k]
                    check_paths(q, paths, expected, lp_cache)
                    rec, chosen = collect(r, s, z, paths, model, q, gravity)
                    results.extend(rec)
                    record["results"][model + "_lp"] = chosen
                f.write(compact(record) + "\n")
                if j == 1 or j % 25 == 0:
                    print(s, j, round(time.monotonic() - start, 1), flush=True)
        output.with_suffix(".tmp").replace(output)
        book["inputs"][s] = {"source": cfg["sha256"], "sha256": digest(output), "n": len(held)}
        save_json(output.with_suffix(".json"), book["inputs"][s])
    summary = summarize(results)
    files = {"metrics.csv": results, "means.csv": summary}
    if trained:
        comps, agg = paired(results, cases)
        files["paired-conditions.csv"] = comps
        files["paired.csv"] = agg
        for a in agg:
            if (
                a["kind"] == a["profile"] == "all"
                and a["rule"] == "best"
                and a["compare"] == "before"
            ):
                print(
                    a["surface"],
                    a["model"],
                    a["n"],
                    *[
                        round(a[k], 4)
                        for k in (
                            "before_rho",
                            "after_rho",
                            "before_near",
                            "after_near",
                            "before_gravity_rho",
                            "after_gravity_rho",
                        )
                    ],
                    flush=True,
                )
    for fname, data in files.items():
        write_csv(folder / fname, data)
    book["files"] = {p: digest(folder / p) for p in files}
    save_json(folder / "summary.json", book)
    print(name, "done", len(results), round(time.monotonic() - start, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.set_defaults(device="cpu")
    p.add_argument("--reference-only", action="store_true")
    p.add_argument("--name", default="s1_transfer")
    a = p.parse_args()
    if a.device != "cpu":
        p.error("Use CPU for a matched comparison")
    evaluate(case_list(a), a.reference_only, a.name)
