"""Exploratory S1 MuJoCo replay with a local-first selection rule.

All choices are frozen before reading any of the force trials. There is one
new score-agnostic combination of networks, not a search over split ratios.
All physics decisions are paired on the same 106 conditions, with repeats
over seeds. Existing trials are reused only for identical scenes and groups.
"""

import argparse
import json
import time
from collections import defaultdict
from hashlib import sha256
from itertools import product
from statistics import fmean

from .s1_assessment import (
    AXES,
    BASE,
    METHODS,
    POLS,
    RADII,
    ROOTS,
    SEEDS,
    check,
    digest,
    name,
    proposals,
    read,
    read_trials,
    require,
    savecsv,
    verify_path,
)

OUT = BASE / "evaluation/s1_near"
PLAN = OUT / "candidates.jsonl"
MAP = OUT / "assignments.jsonl"
TRIALS = OUT / "trials.jsonl"
PROTOCOL = OUT / "protocol.json"
METHODS2 = (*METHODS, "half")


def compact(entry):
    return json.dumps(entry, sort_keys=True, allow_nan=False, separators=(",", ":"))


def put(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(data)
    temp.replace(path)


def encode(entries):
    return "".join(compact(z) + "\n" for z in entries)


def readlines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def source_manifest():
    return {folder.name: digest(folder / "clear.jsonl") for folder in ROOTS}


def pool_choice(rows, method, radius, seed, limit):
    def get(which):
        v = rows[name(which, radius, seed) + "_lp"]["checked"]
        require(len(v) == limit and limit in (4, 8), "Budget")
        return v

    if method == "half":
        k = limit // 2
        return get("rho")[:k] + get("margin")[:k]
    return get(method)


def fingerprint(record, sol):
    # Group order is retained, including both world coordinates and normals,
    # with distance labels and associated hand slots.
    values = (record["id"], record["profile"], record["T_world_from_object"], sol)
    return sha256(compact(values).encode()).hexdigest()


def pack():
    from .s1_data import train_key
    from .s1_eval import (
        TASK,
        held_index,
        query,
        scenes,
        score,
        select,
        solution,
        x1_task,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    active = held_index()
    samples = {}
    mappings = []
    exc = {k for k in active if not active[k]["unique"]}
    print("Packing the local-first candidate lists", flush=True)
    for i, (r1, r2) in enumerate(
        zip(*(proposals(root, "clear", exc) for root in ROOTS), strict=True), 1
    ):
        both = r1.pop("results") | r2.pop("results")
        require(r1 == r2 and r1["session"] == "261209_S1A2", "Scene changed")
        ticket = active[train_key(r1)]
        q = query(ticket, "clear")
        event, parts = scenes()[ticket["id"]]
        gt = x1_task(event, ticket["part"], q["pose"])[0]
        reusable = defaultdict(list)
        for method, h in both.items():
            reusable[fingerprint(r1, h["selected"])].append(method.removesuffix("_lp"))
        for radius, seed, m in product(RADII, SEEDS, METHODS2):
            arr = pool_choice(both, m, radius, seed, r1["matched_beam"])
            c = arr[select(arr, True)]
            sol = solution(event, parts, q, c, False)
            ids = c["anchors"]
            require(len(set(ids)) == len(ids) == len(ticket["profile"]), "Duplicate anchor")
            mm = max(gr["distance_mm"] for gr in sol["groups"])
            require(abs(mm - c["max_distance_mm"]) < 0.0005, "Geometry mismatch")
            uid = fingerprint(r1, sol)
            if uid not in samples:
                value = score(q, ids, TASK, c["part"])
                require((value is None) == (c["rho"] is None), "Reference differs")
                check(value or 0.0, c["rho"] or 0.0)
                grav = score(q, ids, gt, c["part"])
                for src in reusable[uid]:
                    ref = both[src + "_lp"]
                    check(ref["rho"] or 0.0, value or 0.0)
                    check(ref["x1_rho"] or 0.0, grav or 0.0)
                solution_data = {"selected": sol, "rho": value, "x1_rho": grav, "unique": True}
                obs = dict(r1, results={"near_lp": solution_data})
                samples[uid] = {"uid": uid, "from_models": reusable[uid], "obs": obs}
            mappings.append(
                {
                    "id": ticket["id"],
                    "profile": ticket["profile"],
                    "kind": ticket["kind"],
                    "radius": radius,
                    "method": m,
                    "seed": seed,
                    "budget": len(arr),
                    "uid": uid,
                    "rho": c["rho"] or 0.0,
                    "max_mm": c["max_distance_mm"],
                    "eligible": bool(c["rho"] is not None and sol["within10"]),
                }
            )
        if i % 25 == 0:
            print(i, len(samples), flush=True)
    require(len(mappings) == 106 * len(SEEDS) * len(RADII) * len(METHODS2), "Missing choices")
    plans = encode(samples.values())
    tags = encode(mappings)
    spec = {
        "version": 1,
        "source": source_manifest(),
        "options": list(METHODS2),
        "seeds": list(SEEDS),
        "radii": list(RADII),
        "n": len(mappings),
        "distinct": len(samples),
        "new": sum(not z["from_models"] for z in samples.values()),
        "choices": sha256(tags.encode()).hexdigest(),
        "packed": sha256(plans.encode()).hexdigest(),
        "policies": list(POLS),
        "axes": list(AXES),
        "force": 5.0,
        "dt": 0.0005,
        "cap_mm": 10,
        "rule": "highest feasible rho within 10 mm, else unrestricted within the same budget",
        "half": "First K/2 proposals of rho, then first K/2 proposals of margin, ranked independently by probability.",
    }
    if PROTOCOL.exists():
        require(read(PROTOCOL) == spec, "Selection protocol changed")
    put(MAP, tags)
    put(PLAN, plans)
    put(PROTOCOL, json.dumps(spec, indent=2) + "\n")
    print("Paired", spec["n"], "Distinct", spec["distinct"], "New", spec["new"], flush=True)


def audit():
    cfg = read(PROTOCOL)
    require(cfg["source"] == source_manifest() and cfg["version"] == 1, "Prediction changes")
    verify_path(PLAN, cfg["packed"])
    verify_path(MAP, cfg["choices"])
    items = {v["uid"]: v for v in readlines(PLAN)}
    links = list(readlines(MAP))
    require(
        len(items) == cfg["distinct"]
        and len(links) == cfg["n"]
        and set(items) == {x["uid"] for x in links},
        "Assignments",
    )
    for uid, z in items.items():
        require(
            uid == fingerprint(z["obs"], z["obs"]["results"]["near_lp"]["selected"]), "Plan altered"
        )
    return cfg, items, links


def reuse(items):
    raw = [read_trials(folder) for folder in ROOTS]
    require(all(raw[0][k] == raw[1][k] for k in raw[0].keys() & raw[1].keys()), "Shared control change")
    by = raw[0] | raw[1]
    frozen = {}
    for uid, v in items.items():
        obs = v["obs"]
        for src, pol in product(v["from_models"], POLS):
            r = by[obs["id"], obs["profile"], src, pol]
            for ax in AXES:
                choice = frozen.setdefault((uid, pol, ax), bool(int(r[ax])))
                require(choice == bool(int(r[ax])), "Archived decisions differ for identical contacts")
    return frozen


def repeats(items):
    # Two controls of each part, one per contact count.
    found = {}
    for uid, v in items.items():
        if v["from_models"]:
            a = v["obs"]
            found.setdefault((a["kind"], a["profile"]), uid)
    require(len(found) == 4, "Replay checks incomplete")
    return set(found.values())


def key(z):
    return (z["uid"], z["policy"], z["axis"])


def verify_result(z, items, frozen):
    from .s1_force import valid

    valid(z)
    uid = z["uid"]
    record = items[uid]["obs"]
    req = record["results"]["near_lp"]
    require(all(record[k] == z[k] for k in ["id", "session", "profile", "kind"]), "Wrong sample")
    require(
        req["rho"] == z["rho"] and req["selected"]["max_mm"] == z["max_distance_mm"],
        "Changed evaluation",
    )
    if key(z) in frozen:
        require(frozen[key(z)] == z["strict"], "Control replay failed")


def simulate():
    from .s1_force import DT, FORCE, execute, prepare

    cfg, items, _ = audit()
    require(cfg["force"] == FORCE and cfg["dt"] == DT, "Simulation mismatch")
    frozen = reuse(items)
    repeat = repeats(items)
    done = set()
    if TRIALS.exists():
        raw = TRIALS.read_bytes()
        if not raw.endswith(b"\n"):
            TRIALS.write_bytes(raw[: raw.rfind(b"\n") + 1])
        for z in readlines(TRIALS):
            verify_result(z, items, frozen)
            require(key(z) not in done, "Duplicate trial")
            done.add(key(z))
    settings = [uid for uid, v in items.items() if not v["from_models"] or uid in repeat]
    settings.sort(key=lambda s: s not in repeat)
    expected = set(product(settings, POLS, AXES))
    require(len(settings) == cfg["new"] + len(repeat) and done <= expected, "Conditions")
    start = time.monotonic()
    with TRIALS.open("a") as out:
        for i, uid in enumerate(settings, 1):
            pending = [(pol, ax) for pol, ax in product(POLS, AXES) if (uid, pol, ax) not in done]
            if not pending:
                continue
            obs = items[uid]["obs"]
            geometry = prepare(obs, "near")
            for pol, ax in pending:
                v = execute(obs, "near", geometry, pol, ax)
                v.update(uid=uid)
                verify_result(v, items, frozen)
                done.add(key(v))
                out.write(compact(v) + "\n")
            out.flush()
            if i == 1 or i % 10 == 0 or i == len(settings):
                print(
                    "Simulated",
                    i,
                    len(settings),
                    len(done),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    require(done == expected, "Missing replay")
    put(
        OUT / "trials.json",
        json.dumps({"protocol": digest(PROTOCOL), "sha256": digest(TRIALS), "n": len(done)}, indent=2)
        + "\n",
    )
    summarize()


def summarize():
    cfg, items, links = audit()
    checks = read(OUT / "trials.json")
    require(digest(PROTOCOL) == checks["protocol"], "New choices after replay")
    verify_path(TRIALS, checks["sha256"])
    recorded = reuse(items)
    repeat = repeats(items)
    seen = set()
    for z in readlines(TRIALS):
        k = key(z)
        require(k not in seen and z["uid"] in items, "Bad replay id")
        seen.add(k)
        require((k in recorded) == (z["uid"] in repeat), "Unplanned repetition")
        if k in recorded:
            require(recorded[k] == z["strict"], "Control mismatch")
        recorded[k] = z["strict"]
    require(
        len(seen) == checks["n"] == (cfg["new"] + len(repeat)) * len(POLS) * len(AXES), "Missing trials"
    )
    require(set(recorded) == set(product(items, POLS, AXES)), "Missing simulations")
    by = defaultdict(list)
    details = []
    for z in links:
        for pol in POLS:
            count = {a: int(recorded[z["uid"], pol, a]) for a in AXES}
            trials = sum(count.values())
            v = dict(z, policy=pol, passed=trials, passed_near=trials * int(z["eligible"]), **count)
            details.append(v)
            for kind in [z["kind"], "all"]:
                for profile in [z["profile"], "all"]:
                    by[z["radius"], z["method"], pol, kind, profile].append(v)
    out = []
    for (r, m, pol, kind, p), lst in sorted(by.items()):
        n = len(lst)
        require(n == 3 * len({(v["id"], v["profile"]) for v in lst}), "Unequal seeds")
        match = by[r, "before", pol, kind, p]
        require(
            [(q["id"], q["profile"], q["seed"]) for q in match]
            == [(q["id"], q["profile"], q["seed"]) for q in lst],
            "Pairing",
        )
        counts = {k: sum(q[k] for q in lst) for k in [*AXES, "passed", "passed_near"]}
        improved = sum(x[k] < y[k] for x, y in zip(match, lst, strict=True) for k in AXES)
        lost = sum(x[k] > y[k] for x, y in zip(match, lst, strict=True) for k in AXES)
        require(
            improved - lost == counts["passed"] - sum(x["passed"] for x in match), "Invalid changes"
        )
        out.append(
            dict(
                radius=r,
                method=m,
                policy=pol,
                kind=kind,
                profile=p,
                conditions=n // 3,
                seed_cases=n,
                trials=n * 6,
                near=fmean(q["eligible"] for q in lst),
                rho=fmean(q["rho"] for q in lst),
                max_mm=fmean(q["max_mm"] for q in lst),
                pass_rate=counts["passed"] / (6 * n),
                near_rate=counts["passed_near"] / (6 * n),
                all_six=sum(q["passed"] == 6 for q in lst),
                gained=improved,
                lost=lost,
                **counts,
            )
        )
    savecsv(OUT / "observations.csv", details)
    savecsv(OUT / "summary.csv", out)
    put(
        OUT / "summary.json",
        json.dumps(
            {
                "trials": digest(OUT / "trials.json"),
                "summary": digest(OUT / "summary.csv"),
                "detail": digest(OUT / "observations.csv"),
                "references": [digest(f / "force/summary.json") for f in ROOTS],
                "controls": len(repeat) * len(AXES) * len(POLS),
                "distinct": cfg["distinct"],
                "new": cfg["new"],
            },
            indent=2,
        )
        + "\n",
    )
    for v in out:
        if (v["kind"], v["profile"], v["policy"]) == ("leg", "all", "five"):
            print(
                v["radius"],
                v["method"],
                v["passed"],
                v["passed_near"],
                v["all_six"],
                round(v["rho"], 3),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pack", "simulate", "summary"])
    stage = cli.parse_args().stage
    {"pack": pack, "simulate": simulate, "summary": summarize}[stage]()
