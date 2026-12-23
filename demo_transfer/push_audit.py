"""Post hoc checks on sites fixed before seeing a disturbance.

The local LP uses the same inscribed cone as the preload optimizer.
Its reactions may change with the push. No reaction is fed to the simulator.
"""

import argparse, json
from collections import defaultdict
from statistics import fmean
import numpy as np
from .common import digest, save_json
from .condex_tables import read, AXES
from .direction_report import names
from .preload_report import ROOT, load
from .preload import solve, POLICIES, LIMIT, MU
from .tables import write_csv


def additional_support(plan, direction, strength=5.0):
    axis = np.asarray(direction, float)
    if axis.shape != (3,) or not np.isclose(axis @ axis, 1.0) or strength < 0:
        raise ValueError("Invalid push")
    # The tips react against gravity and the imposed force at the center of mass.
    required = np.asarray(plan["support_n"], float) - strength * axis
    return solve(plan["arms_m"], plan["R"], required)


def classify(row):
    if row["strict"]:
        return "pass"
    if not row["clean"]:
        return "initial"
    if not row["prepush"]:
        return "before_push"
    if row["bad_collision"]:
        return "collision"
    if row["max_tip_n"] > LIMIT:
        return "cap"
    if not row["pose_hold"]:
        return "pose"
    return "contacts"


def audit(runs, out):
    cases = []
    graph = {}
    cache = {}
    if len(set(runs)) != len(runs):
        raise ValueError("Repeated input")
    for tag in runs:
        graph[tag] = {}
        folder = ROOT / tag
        meta = json.loads((folder / "bias.json").read_text())
        if (
            meta["spec"]["mu"] != MU
            or meta["spec"]["limit"] != LIMIT
            or meta["spec"]["scene"] != "261209_S1A2"
        ):
            raise ValueError("Incompatible setting")
        plan = {(z["id"], z["profile"], z["method"]): z for z in read(folder / "bias.jsonl", meta)}
        graph[tag]["plan"] = meta["sha256"]
        for ax, d in AXES.items():
            data, sig = load(tag, ax + "_5N_500us")
            graph[tag][ax] = sig
            if set(plan) != set(data):
                raise ValueError("Missing trials")
            for key in sorted(data):
                p = plan[key]
                setup, method = names(tag, key[-1])
                pre = p["solution"] is not None
                k = (ax, json.dumps([p["arms_m"], p["R"], p["support_n"]]))
                if k not in cache:
                    x = additional_support(p, d) if pre else None
                    cache[k] = x["margin_n"] if x is not None else None
                margin = cache[k]
                for policy in POLICIES:
                    v = data[key][policy]
                    cases.append(
                        dict(
                            run=tag,
                            setup=setup,
                            method=method,
                            policy=policy,
                            id=key[0],
                            profile=key[1],
                            kind=v["kind"],
                            axis=ax,
                            near=int(v["near"]),
                            pilot=v["rho"],
                            gravity=v["gravity_rho"],
                            gravity_possible=int(pre),
                            static_possible=int(margin is not None),
                            slack_n=margin,
                            held=int(v["prepush"]),
                            strict=int(v["strict"]),
                            outcome=classify(v),
                        )
                    )
        print(tag, len(cases), len(cache), flush=True)
    groups = defaultdict(list)
    for v in cases:
        for prof in ("all", v["profile"]):
            groups[v["run"], v["setup"], v["method"], v["policy"], v["kind"], prof].append(v)
    rows = []
    totals = defaultdict(list)
    for (run, setup, m, p, b, prof), a in sorted(groups.items()):
        sizes = {
            "leg": {"all": 42, "PPP": 21, "PPPP": 21},
            "top": {"all": 66, "PPP": 34, "PPPP": 32},
        }
        n = sizes[b][prof] * 6
        if len(a) != n or len({(r["id"], r["profile"], r["axis"]) for r in a}) != n:
            raise ValueError("Unexpected coverage")
        sums = dict(
            trials=n,
            gravity_support=sum(v["gravity_possible"] for v in a),
            static_support=sum(v["static_possible"] for v in a),
            held=sum(v["held"] for v in a),
            strict=sum(v["strict"] for v in a),
            near_strict=sum(v["strict"] * v["near"] for v in a),
            static_and_strict=sum(v["static_possible"] * v["strict"] for v in a),
            static_only=sum(v["static_possible"] * (1 - v["strict"]) for v in a),
            strict_only=sum((1 - v["static_possible"]) * v["strict"] for v in a),
            failed_static_and_dynamic=sum(
                (1 - v["static_possible"]) * (1 - v["strict"]) for v in a
            ),
            **{
                key: sum(v["outcome"] == key for v in a)
                for key in ("initial", "before_push", "collision", "cap", "pose", "contacts")
            },
        )
        if (
            sum(
                sums[k]
                for k in [
                    "strict",
                    "initial",
                    "before_push",
                    "collision",
                    "cap",
                    "pose",
                    "contacts",
                ]
            )
            != n
        ):
            raise ValueError("Non-exhaustive")
        idx = setup, m, p, b, prof
        totals[idx].append(sums)
        rows.append(dict(run=run, setup=setup, method=m, policy=p, kind=b, profile=prof, **sums))
    for (setup, m, p, b, prof), a in sorted(totals.items()):
        if len(a) > 1:
            rows.append(
                dict(
                    run="mean",
                    setup=setup,
                    method=m,
                    policy=p,
                    kind=b,
                    profile=prof,
                    **{s: fmean(z[s] for z in a) for s in a[0]},
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "outcomes.csv", cases)
    write_csv(out / "summary.csv", rows)
    save_json(
        out / "manifest.json",
        dict(
            inputs=graph,
            force_n=5.0,
            point="COM",
            dt=0.0005,
            mu=MU,
            cap_n=LIMIT,
            labels="first matching check in initial, prepush, collision, cap, pose, contact order",
            outcomes=digest(out / "outcomes.csv"),
            summary=digest(out / "summary.csv"),
            n=len(cases),
        ),
    )
    for z in rows:
        if (
            z["profile"] == "all"
            and z["policy"] == "five"
            and (z["run"] == "mean" or "seed" not in z["run"])
        ):
            print(
                z["run"],
                z["method"],
                z["kind"],
                *(
                    round(z[k], 1)
                    for k in (
                        "gravity_support",
                        "static_support",
                        "held",
                        "strict",
                        "strict_only",
                        "before_push",
                        "cap",
                        "pose",
                        "contacts",
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    if not all(x.replace("_", "").isalnum() for x in a.runs + [a.name]):
        p.error("Invalid path")
    audit(a.runs, ROOT / a.name)
