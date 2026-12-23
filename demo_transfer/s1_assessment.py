"""Read-only checks of the saved S1 comparisons, including the distance constraint.

The recorded weights, single-model and maximum-rho decisions are final.  The
two-model analysis replays the first K/2 proposals of each independently
trained network in descending likelihood order before looking at feasibility
or quality.  It uses two network evaluations and K stored LP scores, never
the best result of a sweep. No checkpoint is changed by this module.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import pairwise, product
from statistics import fmean

from .s1_choice import BASE, DEST, SEEDS, decision, digest, read, scores

SURFACES = ("fixed", "clear")
ROOTS = tuple(BASE / "evaluation" / v for v in ["s1_transfer", "s1_revised"])
METHODS = ("before", "rho", "mined", "margin")
AXES = ("px", "nx", "py", "ny", "pz", "nz")
METRICS = ("rho", "max_mm", "near", "joint_rho", "support", "gravity_rho", "gravity_support")
MODES = ("best", "near", "greedy", "first")
RADII = (10, 30)
FIELDS = ("n", "up", "down", "tie")
KINDS = ("all", "top", "leg")
PROFILES = ("all", "PPP", "PPPP")
LIMITS = (5, 10, 20, 30, 50, 100, 200)
POLS = ("five", "balanced")


def require(cond, message):
    if not cond:
        raise ValueError(message)


def check(a, b):
    if not math.isclose(a, b, abs_tol=1.0e-8, rel_tol=1.0e-9):
        raise ValueError(f"Mismatched results {a} != {b}")


def verify_path(p, signature):
    require(digest(p) == signature, "Evidence differs from manifest: " + str(p))


def loadcsv(path, expected):
    verify_path(path, expected)
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def savecsv(path, rows):
    with path.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def validate_choice():
    rows, manifest = scores()
    frozen = read(DEST / "choice.json")
    require(
        frozen
        == {
            "evidence": manifest,
            "models": decision(rows),
            "seeds": list(SEEDS),
            "selection_sessions": ["261127_S1C2"],
        },
        "Validation mismatch",
    )
    meta = read(DEST / "targets.json")
    old = read(BASE / "targets.json")
    for folder, record in ((BASE, old), (DEST, meta)):
        verify_path(folder / "targets.jsonl", record["sha256"])
        require(
            sum(d["labels"] for d in record["surfaces"].values()) == record["replayed"],
            "Unverified teachers",
        )
    total = meta["replayed"]
    base = old["replayed"]
    beam = sum(q["beam"] for q in meta["surfaces"].values())
    extra = sum(q["other"] for q in meta["surfaces"].values())
    require(
        meta["generated"]["old"] == old["sha256"] and base + beam + extra == total,
        "Candidate count mismatch",
    )
    require(meta["generated"]["sessions"] == ["261127_S1A2", "261127_S1B2"], "Training leak")
    for v in frozen["models"].values():
        require(v["selected"] == "margin", "Unexpected winner")
    return frozen["models"], rows, {"total": total, "base": base, "beam": beam, "extra": extra}


def name(method, radius, seed):
    if method == "original":
        return method
    if method == "before":
        return f"one_region{radius}" + (f"_s{seed}" if seed != 3 else "")
    return f"{method}{radius}_s{seed}"


def summaries():
    rows = {}
    orig = {}
    for root in ROOTS:
        audit = read(root / "summary.json")
        require((audit["events"], audit["unique_conditions"]) == (108, 106), "Invalid scenes")
        for tag, src in audit["training"].items():
            n, seed = tag.rsplit("_s", 1)
            source = name("before", int(n[-2:]), int(seed))
            require(audit["sources"][source] == src["source"], "Unmatched source")
            verify_path(BASE.parents[2] / src["checkpoint"], src["checkpoint_sha256"])
        for r in loadcsv(root / "paired.csv", audit["files"]["paired.csv"]):
            m = r["model"][:-2]
            if m not in METHODS:
                continue
            radius = int(r["model"][-2:])
            cond = r["surface"], r["rule"], r["kind"], r["profile"]
            if r["compare"] == "original":
                orig[cond] = {k: float(r["before_" + k]) for k in METRICS}
                continue
            if r["compare"] != "before":
                continue
            k = (radius, m, *cond)
            ref = (radius, "before", *cond)
            pre = {f: float(r["before_" + f]) for f in METRICS}
            post = {f: float(r["after_" + f]) for f in METRICS}
            counts = {j: int(r[j]) for j in FIELDS}
            require(
                int(r["model_seeds"]) == 3 and counts["n"] == sum(counts[t] for t in FIELDS[1:]),
                "Counts",
            )
            require(k not in rows, "Duplicate method")
            if ref in rows:
                for f in METRICS:
                    check(rows[ref][f], pre[f])
            rows[ref] = dict(pre, n=counts["n"], up=0, down=0, tie=counts["n"])
            rows[k] = dict(post, **counts)
    require(set(rows) == set(product(RADII, METHODS, SURFACES, MODES, KINDS, PROFILES)), "Missing rows")
    return rows, orig


def proposals(path, surf, excluded):
    audit = read(path / "summary.json")["inputs"][surf]
    file = path / (surf + ".jsonl")
    verify_path(file, audit["sha256"])
    seen = set()
    with file.open() as f:
        for r in map(json.loads, f):
            point = r["id"], r["profile"]
            require(r["session"] == "261209_S1A2" and point not in seen, "Unpaired id")
            seen.add(point)
            if point not in excluded:
                yield r
    require(
        len(seen) == 108 and excluded <= seen and len(seen - excluded) == 106, "Incomplete conditions"
    )


def candidate_audit(stats):
    excluded = {tuple(r[:2]) for r in read(BASE / "sessions.json")["groups"]["held"]["duplicates"]}
    data = defaultdict(list)
    for surf in SURFACES:
        streams = (proposals(root, surf, excluded) for root in ROOTS)
        for one, two in zip(*streams, strict=True):
            a = one.pop("results")
            b = two.pop("results")
            require(one == two and one["matched_beam"] in (4, 8), "Unexpected change to evaluation")
            for key in a.keys() & b.keys():
                require(a[key] == b[key], "Prior control differs")
            joint = {**a, **b}
            for radius, seed in product(RADII, SEEDS):
                records = {}
                for m in METHODS:
                    q = joint[name(m, radius, seed) + "_lp"]
                    pool = q["checked"]
                    require(len(pool) == one["matched_beam"], "Unequal physics budgets")
                    require(
                        all(
                            a["log_probability"] >= b["log_probability"] - 1e-8
                            for a, b in pairwise(pool)
                        ),
                        "Unsorted proposals",
                    )
                    require(
                        all(len(c["anchors"]) == len(one["profile"]) for c in pool), "Wrong profile"
                    )
                    check(q["rho"] or 0.0, max((x["rho"] or 0.0) for x in pool))
                    records[m] = pool
                k = one["matched_beam"] // 2
                # Half the LP budget for the regular S1 model, half for the selected variant.
                # Keep repeated proposals if present, without extending the budget.
                records["half"] = records["rho"][:k] + records["margin"][:k]
                for m, pool in records.items():
                    valid = [(c["max_distance_mm"], c["rho"]) for c in pool if c["rho"] is not None]
                    data[surf, radius, m].append((valid, one["kind"], one["profile"]))
    rows = []
    for (s, r, m), items in sorted(data.items()):
        require(len(items) == 318, "Wrong seed count")
        for cap in LIMITS:
            agg = []
            for seq, _, _ in items:
                possibilities = [v for mm, v in seq if mm <= cap]
                high = max((v for _, v in seq), default=0.0)
                avg = max(possibilities, default=0.0)
                agg.append((bool(possibilities), avg, avg if possibilities else high, high))
            n = sum(q[0] for q in agg)
            frac = n / len(agg)
            strict, near, high = [fmean(q[j] for q in agg) for j in (1, 2, 3)]
            if m != "half" and cap == 10:
                best, preferred = [stats[r, m, s, rule, "all", "all"] for rule in ["best", "near"]]
                for a, b in [
                    (frac, preferred["near"]),
                    (strict, preferred["joint_rho"]),
                    (near, preferred["rho"]),
                    (high, best["rho"]),
                ]:
                    check(a, b)
            rows.append(
                {
                    "surface": s,
                    "radius": r,
                    "method": m,
                    "max_distance_mm": cap,
                    "n_conditions": 106,
                    "seeds": 3,
                    "network_passes": 2 if m == "half" else 1,
                    "eligible": n,
                    "denominator": len(agg),
                    "fraction": frac,
                    "rho_zero_if_missing": strict,
                    "rho_allow_fallback": near,
                    "rho_unconstrained": high,
                }
            )
    return rows


def read_trials(root):
    """Cross-check recorded force decisions and their condition and direction totals."""
    folder = root / "force"
    raw = read(folder / "trials.json")
    summary = read(folder / "summary.json")
    proto = read(folder / "protocol.json")
    verify_path(root / "clear.jsonl", proto["source"])
    verify_path(folder / "trials.jsonl", summary["raw"])
    verify_path(folder / "summary.csv", summary["summary"])
    require(proto == raw["settings"] and raw["sha256"] == summary["raw"], "Different trials")
    require(
        (set(proto["axes"]), set(proto["policies"]), proto["force"], proto["dt"], proto["n_conditions"])
        == (set(AXES), set(POLS), 5.0, 0.0005, 108),
        "Protocol mismatch",
    )
    by = {}
    for r in loadcsv(folder / "by-condition.csv", summary["by_condition"]):
        k = (r["id"], r["profile"], r["model"], r["policy"])
        require(k not in by and r["id"].startswith("261209_S1A2_"), "Duplicate or leaked trial")
        vec = tuple(int(r[a]) for a in AXES)
        require(
            all(x in (0, 1) for x in vec)
            and sum(vec) == int(r["success"])
            and all(vec) == bool(int(r["all_six"]))
            and (not any(vec)) == bool(int(r["none"])),
            "Unmatched outcomes",
        )
        by[k] = r
    require(len(by) == summary["n"] == 108 * 2 * (7 + len(proto["models"])), "Missing comparison")
    done = set()
    with (folder / "trials.jsonl").open() as f:
        for v in map(json.loads, f):
            key = (v["id"], v["profile"], v["model"], v["policy"])
            triple = key + (v["axis"],)
            require(
                triple not in done and v["model"] in proto["models"] and v["axis"] in AXES, "Trial key"
            )
            done.add(triple)
            passed = bool(
                v["clean"]
                and not v["bad_collision"]
                and v["max_tip_n"] <= 10
                and v["end_s"] >= 2.0 - proto["dt"] / 2
                and v["max_mm"] <= 10
                and v["max_deg"] <= 10
                and min(v["on"], v["end_on"]) >= 0.8
            )
            require(
                passed == v["strict"] == bool(int(by[key][v["axis"]]))
                and v["near_strict"] == bool(v["near"] and passed),
                "Trial criteria",
            )
            require(v["session"] == "261209_S1A2" and v["kind"] == by[key]["kind"], "Trial labels")
            require(
                int(by[key]["near_success"]) == int(by[key]["success"]) * int(v["near"]),
                "Near outcomes",
            )
    require(len(done) == raw["n"] == len(proto["models"]) * 108 * 6 * 2, "Some trials were lost")
    return {k: r for k, r in by.items() if r["unique"] == "True"}


def aggregate_forces(a, b):
    require(all(a[k] == b[k] for k in a.keys() & b.keys()), "Archived controls changed")
    source = a | b
    ids = sorted((i, p) for i, p, m, pol in source if m == "original" and pol == "five")
    require(len(ids) == 106, "Wrong unique plots")
    summary = {}
    for r, m, part, n, policy in product(RADII, METHODS, KINDS, PROFILES, POLS):
        allrows = []
        for (tag, profile), seed in product(ids, SEEDS):
            pre = source[tag, profile, name("before", r, seed), policy]
            post = source[tag, profile, name(m, r, seed), policy]
            require(pre["kind"] == post["kind"], "Part differs")
            if part not in ("all", post["kind"]) or n not in ("all", profile):
                continue
            allrows.append((pre, post))
        expected = {"leg": (42, 21, 21), "top": (64, 33, 31), "all": (106, 54, 52)}[part][
            PROFILES.index(n)
        ] * 3
        require(len(allrows) == expected, "Force denominator")
        per_axis = {axis: sum(int(y[axis]) for x, y in allrows) for axis in AXES}
        failures = sum(int(x[z]) > int(y[z]) for x, y in allrows for z in AXES)
        gains = sum(int(x[z]) < int(y[z]) for x, y in allrows for z in AXES)
        base = sum(int(rx["success"]) for rx, ry in allrows)
        successes = sum(per_axis.values())
        all_six = sum(int(ry["all_six"]) for rx, ry in allrows)
        near = sum(int(ry["near_success"]) for rx, ry in allrows)
        require(base + gains - failures == successes, "Direction pairing")
        summary[r, m, part, n, policy] = dict(
            conditions=expected // 3,
            seed_cases=expected,
            trials=expected * 6,
            passed=successes,
            rate=successes / (expected * 6),
            near_passed=near,
            near_rate=near / (expected * 6),
            all_six=all_six,
            full_rate=all_six / expected,
            gained=gains,
            lost=failures,
            **per_axis,
        )
    return summary


def prepush(verify=True):
    import xml.etree.ElementTree as etree
    import zipfile
    from .common import SOURCE
    from statistics import median

    with zipfile.ZipFile(SOURCE / "demo_share_261209.zip") as z:
        tree = etree.fromstring(z.read("demo_share_261209/assets/mujoco/scene_real_x1.xml"))
    masses = {
        part: float(tree.find(".//body[@name='" + part + "']/inertial").get("mass"))
        for part in ["top", "leg1", "leg2", "leg3", "leg4"]
    }
    require(len({v for k, v in masses.items() if k != "top"}) == 1, "Leg masses differ")
    masses["leg"] = masses["leg1"]
    excluded = {tuple(r[:2]) for r in read(BASE / "sessions.json")["groups"]["held"]["duplicates"]}
    d = defaultdict(dict)
    for root in ROOTS:
        src = root / "force/trials.jsonl"
        if verify:
            verify_path(src, read(root / "force/trials.json")["sha256"])
        with src.open() as file:
            for q in map(json.loads, file):
                if (q["id"], q["profile"]) in excluded:
                    continue
                key = (q["id"], q["profile"], q["model"], q["policy"])
                require(q["axis"] not in d[key], "Duplicate directions")
                d[key][q["axis"]] = q
    by = defaultdict(list)
    for (tag, profile, m, pol), axes in d.items():
        if verify:
            require(set(axes) == set(AXES), "Incomplete axes")
        if "px" not in axes:
            continue
        q = axes["px"]
        if any(a["prepush"] != q["prepush"] for a in axes.values()):
            raise ValueError("Inconsistent pre-push state")
        if not q["prepush"] and q["clean"]:
            require(q["first_exit"] is not None and q["first_exit"] < 0.75, "Unexpected failure")
            for a in axes.values():
                check(a["first_exit"], q["first_exit"])
        group = m.split("_s")[0]
        by[group, pol, q["kind"]].append(q)
    rows = []
    for (m, pol, kind), q in sorted(by.items()):
        times = [v["first_exit"] for v in q if v["first_exit"] is not None and v["first_exit"] < 0.75]
        if verify:
            require(len(q) == 3 * (42 if kind == "leg" else 64), "Wrong prepush denominator")
        rows.append(
            {
                "method": m,
                "policy": pol,
                "kind": kind,
                "n": len(q),
                "mass_kg": masses[kind],
                "weight_n": 9.81 * masses[kind],
                "gravity_lp": sum(r["gravity_rho"] is not None for r in q),
                "free_start": sum(a["clean"] for a in q),
                "held": sum(a["prepush"] for a in q),
                "early": len(times),
                "first": min(times, default=None),
                "median": median(times) if times else None,
                "last": max(times, default=None),
            }
        )
    return rows


def build(force=True, export=False):
    validation, rows, teachers = validate_choice()
    stats, original = summaries()
    cap = candidate_audit(stats)
    directions = aggregate_forces(*(read_trials(q) for q in ROOTS)) if force else {}
    gravity = prepush() if force else []
    if export:
        savecsv(BASE / "s1-revised-locality.csv", cap)
        savecsv(
            BASE / "s1-revised-static.csv",
            [
                dict(radius=r, method=m, surface=s, rule=rule, kind=k, profile=p, **v)
                for (r, m, s, rule, k, p), v in sorted(stats.items())
            ],
        )
        if force:
            savecsv(BASE / "s1-revised-gravity.csv", gravity)
            savecsv(
                BASE / "s1-revised-directions.csv",
                [
                    dict(radius=r, method=m, kind=k, profile=p, policy=pol, **v)
                    for (r, m, k, p, pol), v in sorted(directions.items())
                ],
            )
    return {
        "validation": validation,
        "epochs": rows,
        "teachers": teachers,
        "static": stats,
        "original": original,
        "distances": cap,
        "dynamic": directions,
        "gravity": gravity,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--static-only", action="store_true")
    args = cli.parse_args()
    report = build(not args.static_only, export=True)
    for radius in RADII:
        for method in METHODS:
            row = report["static"][radius, method, "fixed", "best", "all", "all"]
            d = report["dynamic"].get((radius, method, "leg", "all", "five"))
            print(
                radius,
                method,
                round(row["rho"], 4),
                round(row["max_mm"], 2),
                round(100 * row["near"], 1),
                d["passed"] if d else "",
            )
