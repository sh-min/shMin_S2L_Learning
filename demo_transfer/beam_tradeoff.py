"""Replay the same candidate lists with nearest-feasible and unrestricted scoring.

An assembled pool is frozen before changing the winner criterion. The original
one-hand LP is recomputed independently and checked against the historical report.
"""

import argparse, csv, json
from collections import defaultdict
from statistics import fmean, median
from itertools import combinations
import numpy as np
from contactnet.teacher import condition, score
from .architecture import HOT, OUT, BASE, signature, output_file
from .architecture_table import DOMAINS, PAST
from .condex_eval import distinct
from .condex_pairs import bootstrap
from .condex_hot3d import config, HOT as DATA, observation
from .condex_tables import read
from .common import digest, save_json
from .tables import write_csv

FIELDS = ("rho", "feasible", "near", "joint_rho", "max_mm")


def original(ds, records):
    if ds == "fixed":
        p = BASE / ds / "verified.jsonl"
        records["fixed/original"] = digest(p)
        for r in read(p, json.loads(p.with_suffix(".json").read_text())):
            c = r["results"]["original_beam"]["checked"]
            i = best(c, False)
            if len(c) != r["matched_beam"] or r["results"]["original_lp"]["index"] != i:
                raise ValueError("Fixed selection changed")
            yield r["id"], r["profile"], r["session"], r["kind"], c
        return
    if ds != "hot3d_val":
        raise ValueError("No two-hand checkpoint")
    p = BASE / ds / "blind.jsonl"
    ref = BASE / ds / "trials.csv"
    if digest(ref) != json.loads((ref.parent / "verified.json").read_text())["trials"]:
        raise ValueError("Changed scores")
    with ref.open(encoding="utf-8-sig") as f:
        refs = {
            (r["clip"], int(r["row"]), r["profile"]): r
            for r in csv.DictReader(f)
            if r["method"] == "original_lp"
        }
    task = config()["task"]
    records["hot3d_val/original"] = [digest(p), digest(ref)]
    for r in read(p, json.loads(p.with_suffix(".json").read_text())):
        m = r["meta"]
        p0 = r["profile"]
        obs = observation(DATA, (m["clip"], m["row"]))
        if obs["meta"] != m:
            raise ValueError("Input drift")
        q = condition(obs, task, p0)
        c = r["candidates"]["original_beam"]
        for a in c:
            a["rho"] = score(q, a["anchors"], task, a["part"]) if distinct(a) else None
        z = refs.pop((m["clip"], m["row"], p0))
        top = c[best(c, False)]
        if (
            len(c) != int(z["n_lp"])
            or top["rho"] != (float(z["rho"]) if z["rho"] else None)
            or abs(top["max_distance_mm"] - float(z["max_mm"])) > 0.0001
        ):
            raise ValueError("Reference did not replay")
        yield m["clip"] + "#" + str(m["row"]), p0, m["sequence"], str(m["object_id"]), c
    if refs:
        raise ValueError("Missing reference rows")


def generated(ds, model, records):
    if model == "original":
        yield from original(ds, records)
        return
    if ds == "both":
        p = HOT / PAST.get(model, model + "_both") / "metrics.jsonl"
        meta = json.loads((p.parent / "summary.json").read_text())
        if (
            meta["config"]["mode"] != "both"
            or meta["args"]["split"] != "val"
            or (HOT.parent.parent / meta["args"]["init"]).resolve()
            != (HOT / model / "fit.best.pt").resolve()
        ):
            raise ValueError("Unmatched cohort")
        records[ds + "/" + model] = [digest(p), digest(HOT / model / "fit.best.pt")]
        for r in map(json.loads, p.open()):
            m = r["meta"]
            b = r["out"]["base"]
            c = b["selected"]
            if len(c) != b["cost"] or (c[best(c, False)]["rho"] or 0.0) != b["beam"]:
                raise ValueError("Budget or selection changed")
            yield m["clip"] + "#" + str(m["row"]), r["profile"], m["sequence"], str(
                m["object_id"]
            ), c
    else:
        p = output_file(model, ds)
        meta = json.loads(p.with_suffix(".json").read_text())
        if meta["checkpoint_sha256"] != digest(HOT / model / "fit.best.pt") or meta[
            "source"
        ] != signature(ds):
            raise ValueError("Snapshot mismatch")
        records[ds + "/" + model] = [meta["sha256"], meta["checkpoint_sha256"]]
        for r in read(p, meta):
            if len(r["paths"]["beam"]) != r["budget"]:
                raise ValueError("Missing candidate")
            yield r["id"], r["profile"], r["block"], r["kind"], r["paths"]["beam"]


def best(items, near):
    if not 1 <= len(items) <= 8:
        raise ValueError("Invalid allocation")

    def rank(i):
        c = items[i]
        rho = c["rho"]
        if rho is not None and (not np.isfinite(rho) or rho < 0):
            raise ValueError("Invalid score")
        return (
            bool(near and rho is not None and c["max_distance_mm"] <= 10),
            -1.0 if rho is None else rho,
        )

    return max(range(len(items)), key=rank)


def cases(ds, model, records):
    for tag, p, block, kind, cands in generated(ds, model, records):
        i = best(cands, False)
        for method, j in [("first", 0), ("best", i), ("near", best(cands, True))]:
            c = cands[j]
            val = c["rho"]
            if val is not None and len(set(c["anchors"])) != len(p):
                raise ValueError("Duplicates")
            near = val is not None and c["max_distance_mm"] <= 10
            yield dict(
                dataset=ds,
                model=model,
                policy=method,
                id=tag,
                profile=p,
                block=block,
                kind=kind,
                checks=1 if method == "first" else len(cands),
                choice=j,
                changed=int(j != i),
                rho=val or 0.0,
                feasible=int(val is not None),
                near=int(near),
                joint_rho=val if near else 0.0,
                max_mm=c["max_distance_mm"],
                anchors=" ".join(map(str, c["anchors"])),
            )


def summarize(name, models, datasets):
    records = {}
    changes = []
    totals = []
    rows = []
    for ds in datasets:
        groups = defaultdict(lambda: defaultdict(dict))
        peers = ["original", *models] if ds != "both" else models
        inputs = {}
        for model in peers:
            for r in cases(ds, model, records):
                key = (r["id"], r["profile"])
                spec = (r["block"], r["kind"], r["checks"])
                if inputs.setdefault((r["policy"], key), spec) != spec:
                    raise ValueError("Inconsistent pairing")
                pack = groups[r["policy"]][model]
                if key in pack:
                    raise ValueError("Repeated condition")
                pack[key] = r
                rows.append(r)
        for policy, g in groups.items():
            if set(g) != set(peers) or any(len(pool) != DOMAINS[ds] for pool in g.values()):
                raise ValueError("Incomplete experiment")
            keys = sorted(g[peers[0]])
            clusters = defaultdict(list)
            for i, k in enumerate(keys):
                clusters[g[peers[0]][k]["block"]].append(i)
            matrices = {}
            for model in peers:
                a = [g[model][key] for key in keys]
                matrices[model] = np.asarray([[r[k] for k in FIELDS] for r in a])
                for prof in ("all", "PPP", "PPPP"):
                    q = [r for r in a if prof == "all" or r["profile"] == prof]
                    t = dict(
                        dataset=ds,
                        policy=policy,
                        model=model,
                        profile=prof,
                        n=len(q),
                        checks=fmean(r["checks"] for r in q),
                        rho=fmean(r["rho"] for r in q),
                        feasible=sum(r["feasible"] for r in q),
                        near=sum(r["near"] for r in q),
                        joint_rho=fmean(r["joint_rho"] for r in q),
                        changed=sum(r["changed"] for r in q),
                        median_max_mm=median(r["max_mm"] for r in q),
                    )
                    totals.append(t)
                    if prof == "all" and policy == "near":
                        print(
                            ds,
                            model,
                            *[round(t[k], 4) for k in ("rho", "feasible", "near", "joint_rho")],
                            flush=True,
                        )
            for b, c in combinations(peers, 2):
                diff = matrices[c] - matrices[b]
                blocks = np.stack(
                    [np.r_[len(ix), diff[ix].sum(0)] for _, ix in sorted(clusters.items())]
                )
                short = blocks.sum(0) - blocks
                leave = short[:, 1:] / short[:, :1]
                bounds = bootstrap(blocks) if ds != "fixed" else None
                for j, field in enumerate(FIELDS):
                    d = diff[:, j]
                    changes.append(
                        dict(
                            dataset=ds,
                            policy=policy,
                            base=b,
                            model=c,
                            metric=field,
                            n=len(d),
                            clusters=len(clusters),
                            before=matrices[b][:, j].mean(),
                            after=matrices[c][:, j].mean(),
                            delta=d.mean(),
                            higher=int(sum(d > 1.0e-8)),
                            tied=int(sum(abs(d) <= 1.0e-8)),
                            lower=int(sum(d < -1.0e-8)),
                            omit_min=leave[:, j].min(),
                            omit_max=leave[:, j].max(),
                            low=bounds[0, j] if bounds is not None else None,
                            high=bounds[1, j] if bounds is not None else None,
                        )
                    )
    dst = OUT / name
    dst.mkdir(exist_ok=True)
    files = {}
    for tag, block in [("summary", totals), ("deltas", changes), ("trials", rows)]:
        path = dst / (tag + ".csv")
        write_csv(path, block)
        files[tag] = digest(path)
    save_json(
        dst / "manifest.json",
        dict(
            inputs=records,
            outputs=files,
            models=models,
            datasets=datasets,
            criteria="first beam hypothesis, best rho, best rho within 10 mm if feasible",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--datasets", nargs="+", choices=list(DOMAINS), default=list(DOMAINS))
    p.add_argument("--name", required=True)
    a = p.parse_args()
    if len(a.models) != len(set(a.models)) or not all(
        x.replace("_", "").isalnum() for x in a.models + [a.name]
    ):
        p.error("Invalid path")
    summarize(a.name, a.models, a.datasets)
