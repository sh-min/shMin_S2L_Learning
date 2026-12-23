"""Compare ablations on exactly paired observations, at identical final LP budgets."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from statistics import fmean, median
from .common import digest, save_json
from .architecture import BASE, OUT, HOT, VARIANTS, output_file, signature, load
from .condex_pairs import paired_change
from .condex_tables import read
from .tables import write_csv

PAST = dict(
    focused="focus_prior20",
    closure="closure_prior20",
    ahead="ahead_prior20",
    prn_stats="prn_control",
)
ORIGINAL = {
    "greedy": "original",
    "shared": "original",
    "beam_top": "original_beam",
    "beam_best": "original_lp",
}
CURRENT = {"greedy": "tro", "shared": "tro_net2", "beam_top": "tro_beam", "beam_best": "tro_lp"}
DOMAINS = {"both": 436, "hot3d_val": 321, "fixed": 399}


def choose(candidates):
    return max(candidates, key=lambda c: -1.0 if c["rho"] is None else c["rho"])


def point(variant, dataset, tag, block, kind, p, policy, budget, c):
    ok = c["rho"] is not None
    mm = c["max_distance_mm"]
    return dict(
        dataset=dataset,
        model=variant,
        id=tag,
        cluster=block,
        kind=kind,
        profile=p,
        policy=policy,
        checked=budget,
        feasible=ok,
        rho=c["rho"],
        near_feasible=ok and mm <= 10,
        max_mm=mm,
        anchors=" ".join(map(str, c["anchors"])),
    )


def combined(variant, extra, records):
    path = HOT / (PAST[variant] if variant in PAST else extra[variant])
    cfg = json.loads((path / "summary.json").read_text())
    if cfg["config"]["mode"] != "both" or cfg["args"]["device"] != "cuda":
        raise ValueError("Different validation setting")
    if (HOT.parent.parent / cfg["args"]["init"]).resolve() != (
        HOT / variant / "fit.best.pt"
    ).resolve():
        raise ValueError("Wrong source")
    records["both/" + variant] = digest(path / "metrics.jsonl")
    with (path / "metrics.jsonl").open() as f:
        for r in map(json.loads, f):
            m = r["meta"]
            vals = r["out"]["base"]
            candidates = vals["selected"]
            if len(candidates) != vals["cost"]:
                raise ValueError("Unexpected candidate set")
            for policy, budget, c in (
                ("beam_top", 1, candidates[0]),
                ("beam_best", len(candidates), choose(candidates)),
            ):
                if (
                    abs((c["rho"] or 0.0) - vals["beam" if policy == "beam_best" else "top1"])
                    > 1.0e-7
                ):
                    raise ValueError("Inconsistent selection")
                yield point(
                    variant,
                    "both",
                    m["clip"] + "#" + str(m["row"]),
                    m["sequence"],
                    str(m["object_id"]),
                    r["profile"],
                    policy,
                    budget,
                    c,
                )


def recomputed(variant, ds, records):
    path = output_file(variant, ds)
    info = json.loads(path.with_suffix(".json").read_text())
    if info["checkpoint_sha256"] != digest(HOT / variant / "fit.best.pt") or info[
        "source"
    ] != signature(ds):
        raise ValueError("Changed weights or data")
    records[ds + "/" + variant] = info["sha256"]
    for r in read(path, info):
        paths = r["paths"]
        n = r["budget"]
        if len(paths["beam"]) != n:
            raise ValueError("Missing candidate")
        for policy, budget, c in (
            ("beam_top", 1, paths["beam"][0]),
            ("beam_best", n, choose(paths["beam"])),
            ("greedy", 1, paths["greedy"][0]),
            ("shared", 1, paths["shared"][0]),
        ):
            yield point(
                variant, ds, r["id"], r["block"], r["kind"], r["profile"], policy, budget, c
            )


def frozen(ds, reference):
    path = BASE / ds
    info = json.loads((path / "verified.json").read_text())
    raw = path / ("trial-metrics.csv" if ds == "fixed" else "trials.csv")
    if digest(raw) != info.get("trials", info.get("trials_sha256")):
        raise ValueError("Stale frozen results")
    lookup = {}
    with raw.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            tag = r["id"] if ds == "fixed" else r["clip"] + "#" + r["row"]
            lookup[tag, r["profile"], r["method"]] = r

    def fetch(name, row):
        rec = lookup[row["id"], row["profile"], name]
        if int(rec.get("tested", rec.get("n_lp"))) != row["checked"]:
            raise ValueError("Unequal verification budget")
        ok = rec["rho"] != ""
        d = float(rec["max_mm"])
        return dict(
            model="original",
            feasible=ok,
            rho=float(rec["rho"]) if ok else None,
            near_feasible=ok and d <= 10,
            max_mm=d,
            anchors=rec["anchors"],
        )

    for r in reference:
        key = r["policy"]
        check = fetch(CURRENT[key], r)
        if (
            any(check[k] != r[k] for k in ("anchors", "rho", "feasible"))
            or abs(check["max_mm"] - r["max_mm"]) > 0.001
        ):
            raise ValueError(("Unmatched validation", ds, r["id"], r["profile"], key, check, r))
        yield dict(r, **fetch(ORIGINAL[key], r))


def statistics(rows):
    groups = defaultdict(list)
    for r in rows:
        for p in (r["profile"], "all"):
            for kind in (r["kind"], "all"):
                groups[r["dataset"], r["policy"], r["model"], kind, p].append(r)
    return [
        dict(
            dataset=d,
            policy=m,
            model=k,
            kind=t,
            profile=p,
            n=len(q),
            clusters=len({v["cluster"] for v in q}),
            checks=fmean(v["checked"] for v in q),
            avg_rho=fmean(v["rho"] or 0.0 for v in q),
            feasible=sum(v["feasible"] for v in q),
            near_feasible=sum(v["near_feasible"] for v in q),
            median_max_mm=median(v["max_mm"] for v in q),
        )
        for (d, m, k, t, p), q in sorted(groups.items())
    ]


def compare(rows, extra):
    groups = defaultdict(lambda: defaultdict(dict))
    budgets = {}
    for r in rows:
        k = r["dataset"], r["policy"]
        id_ = r["id"], r["profile"]
        col = groups[k][r["model"]]
        if id_ in col or budgets.setdefault((k, id_), r["checked"]) != r["checked"]:
            raise ValueError("Unequal observation sets")
        col[id_] = [r["cluster"], r["feasible"], r["rho"] or 0.0, r["max_mm"]]
    for (d, m), table in groups.items():
        if any(len(z) != DOMAINS[d] for z in table.values()):
            raise ValueError("Changed population")
        pairs = [*zip(VARIANTS[:-1], VARIANTS[1:]), ("focused", "prn_stats")]
        if d != "both":
            pairs += [("original", "prn_stats")]
        for model in extra:
            pairs.append(("prn_stats", model))
            if d != "both":
                pairs.append(("original", model))
        pairs.extend(combinations(extra, 2))
        for before, after in pairs:
            for change in paired_change(table, ("hot3d_val" if d == "both" else d), before, after):
                change["experiment"] = d
                yield dict(policy=m, **change)


def main(datasets, name, extra):
    OUT.mkdir(exist_ok=True)
    records = {}
    rows = []
    all_models = [*VARIANTS, *extra]
    weights = {v: load(v)[1] for v in all_models}
    for d in datasets:
        for model in all_models:
            group = list(
                combined(model, extra, records) if d == "both" else recomputed(model, d, records)
            )
            rows.extend(group)
            if model == "prn_stats" and d != "both":
                rows.extend(frozen(d, group))
    summary = statistics(rows)
    deltas = list(compare(rows, extra))
    for suffix, q in [("trials", rows), ("summary", summary), ("deltas", deltas)]:
        write_csv(OUT / (name + "-" + suffix + ".csv"), q)
    save_json(
        OUT / (name + ".json"),
        dict(
            inputs=records,
            weights=weights,
            datasets=datasets,
            extra=extra,
            sha256={
                s: digest(OUT / (name + "-" + s + ".csv")) for s in ["trials", "summary", "deltas"]
            },
        ),
    )
    for x in summary:
        if x["kind"] == x["profile"] == "all" and x["policy"] != "beam_top":
            print(
                x["dataset"],
                x["policy"],
                x["model"],
                round(x["avg_rho"], 4),
                x["feasible"],
                x["near_feasible"],
                round(x["median_max_mm"], 2),
            )
    for r in deltas:
        if (
            r["metric"] == "avg_rho"
            and r["policy"] == "beam_best"
            and r["old"] == "focused"
            and r["new"] == "prn_stats"
        ):
            print(r["experiment"], "paired effect", r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=list(DOMAINS), default=list(DOMAINS))
    p.add_argument("--name", default="steps")
    p.add_argument(
        "--extra", nargs="*", default=[], help="Additional model:HOT3D_both_evaluation pairs"
    )
    a = p.parse_args()
    if not a.name.replace("_", "").isalnum():
        p.error("Bad output name")
    main(a.datasets, a.name, dict(s.split(":", 1) for s in a.extra))
