"""Compare a COM gravity LP to stiffness reranking on the same 8 frozen proposals.

Neither predicted trial results nor the direction of the upcoming push are read.
The policy targets all six single-axis disturbances, known magnitudes only.
"""

import argparse, json
import numpy as np
from contactnet.elastic import stability
from contactnet.teacher import condition, score
from .condex_tables import BASE, read
from .condex_hot3d import config
from .condex_predict import eligible_cases, info
from .condex_original import compatible
from .gravity import x1_task
from .scenes import key_name
from .infer import solution
from .common import digest, save_json


def choose(items, rule, reserve):
    if rule not in ("gravity", "elastic"):
        raise ValueError("Unknown policy")
    supported = [j for j, c in enumerate(items) if c["gravity"] is not None]
    if not supported:
        return 0
    close = [j for j in supported if items[j]["max_distance_mm"] <= 10.0]
    options = close if reserve and close else supported

    def priority(i):
        c = items[i]
        p = c["linear"]
        return (
            (p["held"], p["directions"], p["mean"], c["gravity"])
            if rule == "elastic"
            else (c["gravity"],)
        )

    return max(options, key=priority)


def export(run):
    tag = "elastic_" + run
    folder = BASE / "clear"
    src = folder / ("local_" + run + ".jsonl")
    meta = json.loads(src.with_suffix(".json").read_text())
    cases = {(r["id"], r["profile"]): r for r in read(src, meta)}
    if len(cases) != 108:
        raise ValueError("Missing input")
    model = "original" if run == "frozen" else "axis"
    task = config()["task"]
    dst = folder / (tag + ".jsonl")
    tmp = dst.with_suffix(".tmp")
    stats = {}
    count = 0
    with tmp.open("w") as f:
        for e, name, ts, obs in eligible_cases(False, True):
            if e["session"] != "261209_S1A2":
                continue
            gravity, mass, com = x1_task(e, name, obs["pose"])
            R = np.asarray(obs["pose"])[:3, :3]
            for profile in ("PPP", "PPPP"):
                if compatible(ts[0], profile) != "eligible":
                    continue
                k = key_name(e, name), profile
                row = cases.pop(k)
                dest = info(e, name, ts, obs, profile)
                if (
                    row["surface"] != dest["surface"]
                    or row["target"] != name
                    or row["kind"] != dest["kind"]
                ):
                    raise ValueError("Geometry changed")
                q = condition(obs, task, profile)
                records = {}
                memo = {}
                for policy in ("ranked", "reserve"):
                    base = row["results"][model + "_" + policy]
                    items = base["checked"]
                    if len(items) != 8 or len({tuple(sorted(i["anchors"])) for i in items}) != 8:
                        raise ValueError("Budget")
                    for c in items:
                        ids = c["anchors"]
                        key = tuple(ids)
                        if key not in memo:
                            val = score(q, ids, gravity, c["part"])
                            arms = (q["surf"]["xyz"][ids] - com) @ R.T
                            normal = q["surf"]["normal"][ids] @ R.T
                            lin = stability(arms, normal, 9.81 * mass)
                            memo[key] = val, lin
                        c["gravity"], c["linear"] = memo[key]
                    if items[base["index"]]["gravity"] != base["x1_rho"]:
                        raise ValueError("Different gravity or COM")
                    for rule in ("gravity", "elastic"):
                        j = choose(items, rule, policy == "reserve")
                        c = items[j]
                        sol = solution(e, ts, q, c, False)
                        if (
                            sol["within10"] != (c["max_distance_mm"] <= 10.0)
                            or abs(max(a["distance_mm"] for a in sol["groups"]) - sol["max_mm"])
                            > 1e-4
                        ):
                            raise ValueError("Changed surface distances")
                        label = model + "_" + policy + "_" + rule
                        records[label] = dict(
                            index=j,
                            selected=sol,
                            unique=True,
                            checked=items,
                            rho=c["rho"],
                            x1_rho=c["gravity"],
                            linear=c["linear"],
                        )
                        z = stats.setdefault((label, row["kind"]), np.zeros(6))
                        z += np.array(
                            [
                                1,
                                j != base["index"],
                                sol["within10"],
                                c["gravity"] is not None,
                                c["linear"]["directions"],
                                c["gravity"] or 0.0,
                            ]
                        )
                f.write(
                    json.dumps(dict(dest, results=records), allow_nan=False, separators=(",", ":"))
                    + "\n"
                )
                count += 1
    if cases or count != 108 or (dst.exists() and digest(dst) != digest(tmp)):
        raise ValueError("Output changed")
    tmp.replace(dst)
    save_json(
        dst.with_suffix(".json"),
        dict(
            sha256=digest(dst),
            n=count,
            source=meta["sha256"],
            methods=list(records),
            task="x1_gravity",
            preload_n=5.0,
            disturbance_n=5.0,
            version=1,
        ),
    )
    for key, z in stats.items():
        print(tag, *key, *z[:5].astype(int), round(z[5] / z[0], 4), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", choices=["frozen", "seed3_refined", "seed17_refined", "seed37_refined"])
    a = p.parse_args()
    export(a.run)
