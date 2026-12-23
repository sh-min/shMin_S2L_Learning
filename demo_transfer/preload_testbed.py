"""Paired controls at identical network-predicted sites. No per-scene tuning."""

import argparse, json, time
from pathlib import Path
import numpy as np
from .common import digest, save_json
from .condex_tables import BASE, read, trials, AXES
from .tables import write_csv
from .condex_mujoco import query, reduce_result
from .mj_scene import build
from .mj_run import run
from .preload import POLICIES, BASE as PRELOAD, MU, FIXED, RAMP, LIMIT, bias, plan

ROOT = BASE / "preload"
DS = "clear"


def load_inputs(name):
    src = BASE / DS / (("verified" if name == "free" else name) + ".jsonl")
    cfg = json.loads(src.with_suffix(".json").read_text())
    rows = {(r["id"], r["profile"]): r for r in read(src, cfg) if r["session"] == "261209_S1A2"}
    if len(rows) != 108:
        raise ValueError("Missing x1 predictions")
    return cfg["sha256"], rows


def prepare(name, methods):
    sig, rows = load_inputs(name)
    dst = ROOT / name
    dst.mkdir(parents=True, exist_ok=True)
    spec = dict(
        source=sig,
        methods=methods,
        policies=list(POLICIES),
        mu=MU,
        limit=LIMIT,
        initial=PRELOAD,
        ramp=RAMP,
        five=FIXED,
        recipe="gravity-balance-1",
        scene="261209_S1A2",
        input=DS,
    )
    meta = dst / "bias.json"
    file = dst / "bias.jsonl"
    if meta.is_file():
        cfg = json.loads(meta.read_text())
        if cfg["spec"] != spec or cfg["sha256"] != digest(file):
            raise ValueError("Changed inputs")
        return rows, dst, cfg
    solved = 0
    pos = 0
    with file.with_suffix(".tmp").open("w") as fp:
        for key, r in sorted(rows.items()):
            for method in methods:
                row = query(r, method)
                m, d, xml, info = build(row)
                p = plan(m, d, info, row["selected"]["groups"])
                if p["solution"] is not None:
                    solved += 1
                rec = dict(id=r["id"], profile=r["profile"], method=method, **p)
                fp.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
                pos += 1
    file.with_suffix(".tmp").replace(file)
    cfg = dict(spec=spec, sha256=digest(file), n=pos, solved=solved)
    save_json(meta, cfg)
    print("Planned from geometry and gravity", name, solved, pos, flush=True)
    return rows, dst, cfg


def integrate(r, method, choice, policy, force, axis, dt, folder=None):
    x = query(r, method)
    u = bias(choice, policy)
    report, _ = run(
        "preload/" + method + "/" + policy,
        x["id"],
        x["profile"],
        push=force,
        axis=AXES[axis],
        dt=dt,
        preload=PRELOAD,
        folder=folder,
        row=x,
        clear=True,
        load="gravity",
        exact=True,
        bias=u,
    )
    verdict = reduce_result(r, method, report)
    if (
        report["object_driven"]
        or report["max_tip_cmd_n"] > LIMIT + 1e-6
        or report["axis"] != AXES[axis]
    ):
        raise ValueError("Unfair trial")
    return verdict


def arm(name, methods, force=5.0, axis="px", dt=0.0005, limit=None):
    start = time.monotonic()
    rows, dst, cfg = prepare(name, methods)
    choices = {(z["id"], z["profile"], z["method"]): z for z in read(dst / "bias.jsonl", cfg)}
    if len(choices) != 108 * len(methods):
        raise ValueError("Bad bias records")
    primary = force == 5.0 and axis == "px" and dt == 0.0005
    if primary:
        spec, prior = trials(DS, name)
        if not (
            spec["source"] == ("verified" if name == "free" else name)
            and spec["load"] == "gravity"
            and spec["dt"] == dt
            and spec["push_n"] == force
            and spec.get("axis", [1.0, 0.0, 0.0]) == AXES[axis]
            and spec["tip_norm"] is None
            and spec["clear"]
            and spec["sockets"]
            and spec["force_servo"]
        ):
            raise ValueError("Incompatible original trial")
    else:
        prior = None
    folder = dst / f"{axis}_{force:g}N_{dt*1.e6:g}us"
    folder.mkdir(exist_ok=True)
    settings = dict(
        name=name,
        plan=cfg["sha256"],
        force=force,
        axis=axis,
        dt=dt,
        policies=list(POLICIES),
        methods=methods,
    )
    header = folder / "settings.json"
    if header.exists() and json.loads(header.read_text()) != settings:
        raise ValueError("Wrong protocol")
    save_json(header, settings)
    log = folder / "trials.jsonl"
    done = {}
    if log.is_file():
        with log.open() as stream:
            for z in map(json.loads, stream):
                idx = (z["id"], z["profile"], z["method"], z["policy"])
                if idx in done:
                    raise ValueError("Duplicate result")
                done[idx] = z
    with log.open("a") as fp:
        for j, (key, r) in enumerate(sorted(rows.items(), key=lambda v: (v[1]["kind"], v[0])), 1):
            if limit and j > limit:
                break
            for method in methods:
                choice = choices[(*key, method)]
                for policy in POLICIES:
                    idx = (*key, method, policy)
                    if idx in done:
                        continue
                    u = bias(choice, policy)
                    reused = False
                    if policy == "base" and prior is not None:
                        orig = prior[method][key]
                        if orig["rho"] != r["results"][method]["rho"]:
                            raise ValueError("Different baseline")
                        verdict = dict(orig)
                        reused = True
                        if j == 1:
                            check = integrate(r, method, choice, policy, force, axis, dt)
                            if any(check[k] != orig[k] for k in check):
                                raise ValueError("Baseline did not reproduce")
                    elif policy != "base" and u is None:
                        verdict = dict(done[(*key, method, "base")])
                        reused = True
                    else:
                        verdict = integrate(r, method, choice, policy, force, axis, dt)
                    solution = choice["solution"]
                    z = dict(
                        verdict,
                        policy=policy,
                        reused=reused,
                        planned_normal_n=float(np.mean(u[:, 2])) if u is not None else PRELOAD,
                        margin_n=solution["margin_n"] if solution else None,
                    )
                    done[idx] = z
                    fp.write(json.dumps(z, separators=(",", ":"), allow_nan=False) + "\n")
                    fp.flush()
            if j == 1 or j % 10 == 0:
                print(name, j, r["kind"], len(done), round(time.monotonic() - start, 1), flush=True)
    if limit:
        return
    if len(done) != 108 * len(POLICIES) * len(methods):
        raise ValueError("Missing trials")
    stats = []
    for method in methods:
        for part in ["all", "leg", "top"]:
            for policy in POLICIES:
                items = [
                    v
                    for k, v in done.items()
                    if k[2:] == (method, policy) and (part == "all" or v["kind"] == part)
                ]
                saved = [done[(z["id"], z["profile"], method, "base")] for z in items]
                stats.append(
                    dict(
                        network=method,
                        kind=part,
                        policy=policy,
                        n=len(items),
                        lp_positive=sum((v["margin_n"] or 0) > 1.0e-6 for v in items),
                        gains=sum(x["strict"] and not s["strict"] for x, s in zip(items, saved)),
                        losses=sum(not x["strict"] and s["strict"] for x, s in zip(items, saved)),
                        **{
                            k: sum(int(x[k]) for x in items)
                            for k in [
                                "strict",
                                "near_strict",
                                "pose_hold",
                                "contact_pass",
                                "prepush",
                                "clean",
                                "bad_collision",
                            ]
                        },
                        over_limit=sum(x["max_tip_n"] > 10 for x in items),
                    )
                )
    write_csv(folder / "summary.csv", stats)
    write_csv(folder / "trials.csv", list(done.values()))
    save_json(
        folder / "summary.json",
        dict(settings=settings, sha256=digest(log), stats=stats, n=len(done)),
    )
    for z in stats:
        if z["kind"] == "all":
            print(
                z["network"],
                z["policy"],
                *[z[k] for k in ("strict", "gains", "losses", "pose_hold", "over_limit")],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--methods", nargs="+", default=["original_lp", "focused_lp", "ahead_lp"])
    p.add_argument("--force", type=float, default=5.0)
    p.add_argument("--axis", choices=list(AXES), default="px")
    p.add_argument("--dt", type=float, default=0.0005)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if not a.name.replace("_", "").isalnum() or a.dt <= 0 or a.force < 0:
        p.error("Invalid run")
    arm(**vars(a))
