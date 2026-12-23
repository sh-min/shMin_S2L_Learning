"""Resummarize paired tip controls without treating repeats as extra observations."""

import argparse, json
from collections import defaultdict
from statistics import fmean
import numpy as np
from .common import save_json, digest
from .condex_tables import BASE, read
from .tables import write_csv
from .preload import bias, POLICIES, LIMIT, MU

ROOT = BASE / "preload"
RUNS = ["paired_seed3", "paired_seed17", "paired_seed37", "paired_frozen"]


def verify(plan):
    sol = plan["solution"]
    if not sol:
        return
    r = np.array(plan["arms_m"])
    f = np.array(sol["guide_n"])
    R = np.array(plan["R"])
    w = (R @ f[:, :, None])[:, :, 0]
    if (
        not np.allclose(w, sol["world_n"], atol=1e-7)
        or np.linalg.norm(w.sum(0) - plan["support_n"]) > 2e-6
        or np.linalg.norm(np.cross(r, w).sum(0)) > 2e-6
        or np.max(f[:, 2]) > LIMIT + 1e-7
        or np.any(np.linalg.norm(f[:, :2], axis=1) > MU * f[:, 2] + 1e-7)
    ):
        raise ValueError("Unbalanced force or torque")
    if sol["margin_n"] > 1e-6:
        np.testing.assert_allclose(bias(plan, "mean")[:, 2].sum(), f[:, 2].sum(), atol=1e-7)


def load(name, tag):
    folder = ROOT / name
    meta = json.loads((folder / "bias.json").read_text())
    if meta["spec"]["source"] != digest(
        BASE / "clear" / (("verified" if name == "free" else name) + ".jsonl")
    ):
        raise ValueError("Source changed")
    keys = {}
    for z in read(folder / "bias.jsonl", meta):
        verify(z)
        key = z["id"], z["profile"], z["method"]
        if key in keys:
            raise ValueError("Repeated configuration")
        keys[key] = z
    d = folder / tag
    summary = json.loads((d / "summary.json").read_text())
    spec = summary["settings"]
    if (
        spec["name"] != name
        or spec["plan"] != meta["sha256"]
        or tag != f"{spec['axis']}_{spec['force']:g}N_{spec['dt']*1e6:g}us"
    ):
        raise ValueError("Mismatched trial settings")
    grouped = defaultdict(dict)
    for z in read(d / "trials.jsonl", summary):
        key = z["id"], z["profile"], z["method"]
        plan = keys[key]
        policy = z["policy"]
        if policy in grouped[key]:
            raise ValueError("Duplicate trial")
        expected = (
            z["clean"]
            and not z["bad_collision"]
            and z["max_tip_n"] <= 10
            and z["end_s"] >= 2.0 - spec["dt"] / 2
            and z["max_mm"] <= 10
            and z["max_deg"] <= 10
            and min(z["on"], z["end_on"]) >= 0.8
        )
        if z["strict"] != expected or z["near_strict"] != (expected and z["near"]):
            raise ValueError("Inconsistent strict criterion")
        grouped[key][policy] = z
    if len(keys) != 108 * len(spec["methods"]) or set(grouped) != set(keys):
        raise ValueError("Missing configurations")
    for key, arms in grouped.items():
        if set(arms) != set(POLICIES):
            raise ValueError("Missing trial")
        for label in ("rho", "near", "max_distance_mm", "clean", "gravity_rho", "kind"):
            if len({r[label] for r in arms.values()}) != 1:
                raise ValueError("Site or initial geometry changed")
        if abs(arms["mean"]["planned_normal_n"] - arms["balanced"]["planned_normal_n"]) > 1.0e-7:
            raise ValueError("Different total preload")
        if arms["balanced"]["reused"]:
            if any(
                arms["base"][k] != arms["balanced"][k]
                for k in ("strict", "first_exit", "max_mm", "max_deg")
            ):
                raise ValueError("Fallback changed")
    return grouped, summary["sha256"]


def main(runs, tag, name):
    records = {}
    hashes = {}
    out = ROOT / name
    out.mkdir(exist_ok=True)
    details = []
    stats = []
    for run in runs:
        all_trials, hashes[run] = load(run, tag)
        per_net = defaultdict(dict)
        for (case, p, m), policies in all_trials.items():
            per_net[m][case, p] = policies
            base = policies["base"]
            details.append(
                dict(
                    run=run,
                    id=case,
                    profile=p,
                    network=m,
                    kind=base["kind"],
                    rho=base["rho"],
                    gravity_rho=base["gravity_rho"],
                    margin=base["margin_n"],
                    distance_mm=base["max_distance_mm"],
                    **{k: policies[k]["strict"] for k in POLICIES},
                )
            )
        for m, table in per_net.items():
            model = ("frozen_" if run == "paired_frozen" else "") + m.removesuffix("_lp")
            records.setdefault(model, {})[run] = table
    for model, sets in records.items():
        ref = next(iter(sets.values()))
        if len(ref) != 108 or any(set(t) != set(ref) for t in sets.values()):
            raise ValueError("Unpaired")
        for kind in ["all", "leg", "top"]:
            for p in ["all", "PPP", "PPPP"]:
                idx = [
                    key
                    for key, x in ref.items()
                    if (kind == "all" or x["base"]["kind"] == kind) and (p == "all" or p == key[1])
                ]
                for policy in POLICIES:
                    row = []
                    for run, table in sets.items():
                        aa = [table[k]["base"] for k in idx]
                        bb = [table[k][policy] for k in idx]
                        values = {
                            c: sum(bool(x[c]) for x in bb)
                            for c in (
                                "strict",
                                "near_strict",
                                "pose_hold",
                                "contact_pass",
                                "prepush",
                                "bad_collision",
                                "clean",
                            )
                        }
                        values.update(
                            gains=sum(b["strict"] and not a["strict"] for a, b in zip(aa, bb)),
                            losses=sum(not b["strict"] and a["strict"] for a, b in zip(aa, bb)),
                            over_limit=sum(x["max_tip_n"] > 10 for x in bb),
                            lp_positive=sum((x["margin_n"] or 0.0) > 1.0e-6 for x in bb),
                        )
                        record = dict(
                            model=model,
                            kind=kind,
                            profile=p,
                            policy=policy,
                            n=len(idx),
                            run=run,
                            **values,
                        )
                        stats.append(record)
                        row.append(record)
                    if model.startswith("frozen_"):
                        continue
                    stats.append(
                        dict(record, run="mean", **{k: fmean(z[k] for z in row) for k in values})
                    )
    write_csv(out / "summary.csv", stats)
    write_csv(out / "trials.csv", details)
    save_json(
        out / "audit.json",
        dict(
            runs=runs,
            tag=tag,
            source=hashes,
            n=len(details) * 4,
            summary=digest(out / "summary.csv"),
            results=digest(out / "trials.csv"),
        ),
    )
    for z in stats:
        if z["kind"] == z["profile"] == "all" and (
            z["run"] == "mean" or z["model"].startswith("frozen_")
        ):
            print(
                z["model"],
                z["policy"],
                *[
                    round(z[k], 3)
                    for k in ("strict", "near_strict", "pose_hold", "over_limit", "gains", "losses")
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--tag", default="px_5N_500us")
    p.add_argument("--name", default="aggregate")
    x = p.parse_args()
    if any(not z.replace("_", "").isalnum() for z in x.runs + [x.tag, x.name]):
        p.error("Invalid path")
    main(**vars(x))
