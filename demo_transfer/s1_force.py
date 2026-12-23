"""Post-adaptation MuJoCo assessment, using identical fixed and balanced controllers.

Re-run the frozen pre-transfer control on two scene types and verify the archived
trials before reusing them. The overloaded tabletop stays in every denominator.
"""

import argparse
import json
import time
from collections import defaultdict
from statistics import fmean

from .common import digest, save_json
from .condex_mujoco import query
from .condex_tables import AXES, read
from .mj_scene import build
from .preload import plan
from .preload_report import load, verify
from .preload_testbed import integrate
from .s1_data import OUT, compact, ordered_map, rows, train_key
from .tables import write_csv

FORCE = 5.0
DT = 0.0005
POLICIES = ("five", "balanced")
REF = "original"


def valid(v):
    if v["session"] != "261209_S1A2" or v["profile"] not in ("PPP", "PPPP"):
        raise ValueError("Trial outside S1 evaluation")
    passed = bool(
        v["clean"]
        and not v["bad_collision"]
        and v["max_tip_n"] <= 10
        and v["end_s"] >= 2.0 - DT / 2
        and v["max_mm"] <= 10
        and v["max_deg"] <= 10
        and min(v["on"], v["end_on"]) >= 0.8
    )
    if passed != v["strict"] or bool(passed and v["near"]) != v["near_strict"]:
        raise ValueError("Trial result mismatch")


def source_name(key):
    if key == REF:
        return "free"
    if not key.startswith("one_region"):
        raise ValueError("Not a published comparison")
    suffix = key.split("_s")
    return "regional" if len(suffix) == 1 else "s" + suffix[1]


def load_eval(folder):
    cfg = json.loads((folder / "summary.json").read_text())
    data = {train_key(z): z for z in read(folder / "clear.jsonl", cfg["inputs"]["clear"])}
    if len(data) != 108 or data.keys() != {train_key(r) for r in rows("held", False)}:
        raise ValueError("Wrong population")
    adapted = sorted(cfg["training"])
    archive = sorted([REF, *cfg["sources"]])
    if any(set(r["results"]) != {n + "_lp" for n in adapted + archive} for r in data.values()):
        raise ValueError("Method mismatch")
    return data, adapted, archive


def prepare(r, name):
    method = name + "_lp"
    x = query(r, method)
    m, d, _, info = build(x)
    choice = plan(m, d, info, x["selected"]["groups"])
    verify(choice)
    return choice


def execute(r, name, choice, policy, axis):
    verdict = integrate(r, name + "_lp", choice, policy, FORCE, axis, DT)
    valid(verdict)
    return dict(verdict, axis=axis, policy=policy, model=name)


def frozen(data, methods, axis, replay=False):
    references = {}
    src = {}
    for name in methods:
        folder = source_name(name)
        if folder not in src:
            src[folder] = load(folder, axis + "_5N_500us")[0]
        old = src[folder]
        check = set()
        for key, r in data.items():
            name_lp = name + "_lp"
            res = r["results"][name_lp]
            for pol in POLICIES:
                v = old[(*key, name_lp)][pol]
                valid(v)
                if (
                    v["rho"] != res["rho"]
                    or v["gravity_rho"] != res["x1_rho"]
                    or abs(v["max_distance_mm"] - res["selected"]["max_mm"]) > 5.0e-4
                ):
                    raise ValueError("Source predictions differ from archived release")
                if replay and r["kind"] not in check:
                    trial = execute(r, name, prepare(r, name), pol, axis)
                    if any(
                        v[k] != trial[k]
                        for k in ("strict", "near_strict", "first_exit", "max_mm", "max_deg")
                    ):
                        raise ValueError("Stored trial cannot be reproduced")
                references[(*key, name, pol)] = dict(v, axis=axis, model=name)
            check.add(r["kind"])
    return references


def trial(job):
    r, name, axis = job
    c = prepare(r, name)
    return [execute(r, name, c, p, axis) for p in POLICIES]


def run(folder, workers):
    data, new, old = load_eval(folder)
    if not new:
        raise ValueError("No post-transfer predictions")
    dest = folder / "force"
    dest.mkdir(exist_ok=True)
    spec = {
        "source": digest(folder / "clear.jsonl"),
        "models": new,
        "policies": list(POLICIES),
        "dt": DT,
        "force": FORCE,
        "axes": AXES,
        "n_conditions": len(data),
    }
    cfg = dest / "protocol.json"
    if cfg.exists() and json.loads(cfg.read_text()) != spec:
        raise ValueError("Incompatible previous trial")
    save_json(cfg, spec)
    # Confirm that replaying paired controls uses the same physics.
    frozen(data, old, "px", True)
    keys = set()
    path = dest / "trials.jsonl"
    if path.exists():
        raw = path.read_bytes()
        if not raw.endswith(b"\n"):
            path.write_bytes(raw[: raw.rfind(b"\n") + 1])
        for r in map(json.loads, path.open()):
            valid(r)
            k = (r["id"], r["profile"], r["model"], r["axis"], r["policy"])
            if k in keys:
                raise ValueError("Repeated trial")
            keys.add(k)
    start = time.monotonic()
    jobs = []
    for ax in AXES:
        for (tag, p), r in sorted(data.items(), key=lambda it: (it[1]["kind"], it[0])):
            for n in new:
                if any((tag, p, n, ax, pol) not in keys for pol in POLICIES):
                    jobs.append((r, n, ax))
    with path.open("a") as stream:
        for i, pack in enumerate(ordered_map(trial, jobs, workers, chunksize=3), 1):
            for rec in pack:
                k = (rec["id"], rec["profile"], rec["model"], rec["axis"], rec["policy"])
                if k not in keys:
                    keys.add(k)
                    stream.write(compact(rec) + "\n")
            stream.flush()
            if i == 1 or i % 100 == 0:
                print(i, len(jobs), len(keys), round(time.monotonic() - start, 2), flush=True)
    if len(keys) != 108 * len(new) * len(AXES) * len(POLICIES):
        raise ValueError("Incomplete experiment")
    save_json(dest / "trials.json", {"settings": spec, "sha256": digest(path), "n": len(keys)})


def read_all(folder):
    data, new, old = load_eval(folder)
    dest = folder / "force"
    cfg = json.loads((dest / "trials.json").read_text())
    if cfg["settings"]["source"] != digest(folder / "clear.jsonl"):
        raise ValueError("Changed predictions")
    combined = defaultdict(dict)

    def add(r):
        valid(r)
        k = r["id"], r["profile"], r["model"], r["policy"]
        if r["axis"] in combined[k]:
            raise ValueError("Repeated direction")
        combined[k][r["axis"]] = r

    for r in read(dest / "trials.jsonl", cfg):
        add(r)
    for axis in AXES:
        for v in frozen(data, old, axis).values():
            add(v)
    expected = {(*k, n, p) for k in data for n in new + old for p in POLICIES}
    if set(combined) != expected or any(set(d) != set(AXES) for d in combined.values()):
        raise ValueError("Directions do not pair")
    return combined


def summarize(folder):
    results = read_all(folder)
    unique = {train_key(r) for r in rows("held")}
    d = folder / "force"
    records = []
    per = defaultdict(list)
    for (tag, p, name, pol), arms in results.items():
        z = arms["px"]
        if any(
            any(z[k] != other[k] for k in ("rho", "near", "max_distance_mm", "gravity_rho", "kind"))
            for other in arms.values()
        ):
            raise ValueError("Geometry changed between directions")
        count = sum(r["strict"] for r in arms.values())
        row = dict(
            id=tag,
            profile=p,
            kind=z["kind"],
            unique=(tag, p) in unique,
            model=name,
            policy=pol,
            success=count,
            near_success=count * int(z["near"]),
            all_six=int(count == 6),
            none=int(count == 0),
            **{a: int(arms[a]["strict"]) for a in AXES},
        )
        records.append(row)
        for scope in ["events", "unique"] if row["unique"] else ["events"]:
            for kind in ("all", z["kind"]):
                for pr in ("all", p):
                    per[scope, kind, pr, name, pol].append(row)
    fields = ["success", "near_success", "all_six", "none", *AXES]
    summary = []
    groups = defaultdict(list)
    for (scope, kind, pr, name, pol), items in per.items():
        stats = {k: sum(r[k] for r in items) for k in fields}
        root = name.rsplit("_s", 1)[0]
        line = dict(
            scope=scope,
            kind=kind,
            profile=pr,
            model=root,
            policy=pol,
            n=len(items),
            trials=len(items) * 6,
            seed=(name.split("_s")[-1] if "_s" in name else "released" if name == REF else "3"),
            **stats,
        )
        summary.append(line)
        if name != REF:
            groups[scope, kind, pr, root, pol].append(line)
    for seq in groups.values():
        if len({r["seed"] for r in seq}) != len(seq) or len({r["n"] for r in seq}) != 1:
            raise ValueError("Unpaired repetitions")
        summary.append(dict(seq[0], seed="mean", **{k: fmean(r[k] for r in seq) for k in fields}))
    write_csv(d / "by-condition.csv", records)
    write_csv(d / "summary.csv", summary)
    for r in summary:
        if (
            r["scope"] == "unique"
            and r["profile"] == "all"
            and r["kind"] in ("leg", "top")
            and r["seed"] in ("released", "mean")
        ):
            print(
                r["kind"],
                r["model"],
                r["policy"],
                r["trials"],
                r["success"],
                r["near_success"],
                r["all_six"],
            )
    save_json(
        d / "summary.json",
        {
            "summary": digest(d / "summary.csv"),
            "raw": digest(d / "trials.jsonl"),
            "by_condition": digest(d / "by-condition.csv"),
            "n": len(records),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="s1_transfer")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Unexpected path")
    src = OUT / "evaluation" / args.name
    if args.check:
        data, _, methods = load_eval(src)
        for direction in AXES:
            known = frozen(data, methods, direction, direction == "px")
            print(direction, len(known), "checks", flush=True)
    else:
        if not args.summary:
            run(src, args.workers)
        summarize(src)
