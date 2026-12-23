"""Move frozen conditional predictions to the same free-body trial inputs."""

import argparse, json
from contactnet.teacher import condition, score
from contactnet.decoding import geometry
from .conditional_teacher import OUT, verify_queries, VERSION
from .condex_predict import eligible_cases, info
from .condex_tables import BASE, read
from .common import digest, save_json
from .scenes import key_name
from .infer import solution
from .gravity import x1_task
from .condex_original import compatible


def export(run, ds):
    src = OUT / run / "eval" / (ds + ".jsonl")
    meta = json.loads(src.with_suffix(".json").read_text())
    cfg = verify_queries(ds, OUT / ds)
    if not (
        meta["ds"] == ds
        and meta["version"] == VERSION
        and meta["n"] == 399
        and meta["data"] == digest(OUT / ds / "manifest.json")
    ):
        raise ValueError("Different input query list")
    if run != "frozen" and meta["source"]["checkpoint"] != digest(OUT / run / "selected.pt"):
        raise ValueError("Different weights")
    pred = {(r["id"], r["profile"]): r for r in read(src, meta)}
    if len(pred) != 399:
        raise ValueError("Repeated queries")
    n = 0
    dst = BASE / ds / ("paired_" + run + ".jsonl")
    if (
        dst.with_suffix(".json").exists()
        and json.loads(dst.with_suffix(".json").read_text())["source"] != meta["sha256"]
    ):
        raise ValueError("Predictions changed")
    with dst.with_suffix(".tmp").open("w") as fp:
        for e, name, ts, obs in eligible_cases(False, ds == "clear"):
            if e["session"] != "261209_S1A2":
                continue
            tag = key_name(e, name)
            gravity = x1_task(e, name, obs["pose"])[0]
            for profile in ("PPP", "PPPP"):
                if compatible(ts[0], profile) != "eligible":
                    continue
                pick = pred.pop((tag, profile))
                q = condition(obs, cfg["task"], profile)
                r = info(e, name, ts, obs, profile)
                if pick["block"] != r["session"] or pick["kind"] != r["kind"]:
                    raise ValueError("Wrong metadata")
                results = {}
                part = pick["paths"][meta["models"][0]]["greedy"][0]["part"]
                memo = {}
                for network, modes in pick["paths"].items():
                    for mode, items in modes.items():
                        if len(items) != {"greedy": 1, "beam": 4}[mode]:
                            raise ValueError("Wrong number of candidates")
                        for c in items:
                            ids = tuple(c["anchors"])
                            if len(set(ids)) != len(profile) or c["part"] != part:
                                raise ValueError("Incompatible output")
                            if ids not in memo:
                                memo[ids] = score(q, ids, cfg["task"], part)
                            if c["rho"] != memo[ids]:
                                raise ValueError("Incorrect static reward")
                        idx = max(
                            range(len(items)),
                            key=lambda j: items[j]["rho"] if items[j]["rho"] is not None else -1.0,
                        )
                        cur = items[idx]
                        old_distance = cur["max_distance_mm"]
                        geometry(q, [cur])
                        if abs(old_distance - cur["max_distance_mm"]) > 1.0e-5:
                            raise ValueError("Changed observation")
                        sol = solution(e, ts, q, cur, False)
                        key = network + ("_lp" if mode == "beam" else "")
                        results[key] = dict(
                            selected=sol,
                            index=idx,
                            unique=True,
                            rho=cur["rho"],
                            x1_rho=score(q, cur["anchors"], gravity, part),
                            checked=items,
                        )
                fp.write(
                    json.dumps(dict(r, results=results), separators=(",", ":"), allow_nan=False)
                    + "\n"
                )
                n += 1
                if n == 1 or n % 30 == 0:
                    print(run, ds, n, tag, flush=True)
    if n != 108:
        raise ValueError("Incomplete physics subset")
    dst.with_suffix(".tmp").replace(dst)
    save_json(
        dst.with_suffix(".json"),
        dict(n=n, source=meta["sha256"], models=meta["models"], sha256=digest(dst)),
    )
    print(run, ds, n, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--data", default="clear", choices=["clear", "fixed"])
    a = p.parse_args()
    if not a.run.replace("_", "").isalnum():
        p.error("Invalid run")
    export(a.run, a.data)
