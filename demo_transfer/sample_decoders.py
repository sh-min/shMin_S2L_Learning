"""Sample 128 complete tuples from each single-partition decoder, with common noise.

All proposals are committed and hashed before scoring any physical outcomes.
Both released and retrained predictors observe the same data, normalized wrench,
partition, point mask and index-exclusion rule. The public quality model is fixed.
"""

import argparse, json, time
from statistics import fmean
import numpy as np
import torch
from contactnet.teacher import group_dist, score, search_rng
from contactnet.decoding import geometry, estimate, select
from .conditional_model import Population
from .conditional_teacher import OUT
from .distance_beam import networks, pick, regions, available
from .condex_tables import read
from .common import digest, save_json
from .infer import model, PATHS
from .tables import write_csv

DIR = OUT / "sampling"
OPTIONS = dict(
    count=128,
    temperature=1.15,
    prior=20.0,
    seed=3,
    quality_penalty=4.0,
    budget=8,
    near=2,
    limit_mm=10.0,
)
POLICIES = ("first", "ranked", "reserve")
LOCAL = dict(OPTIONS, near=4, local_half=True)


def noise(q):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(search_rng(q, OPTIONS["seed"]).integers(2**31)))
    return torch.rand(
        (OPTIONS["count"], len(q["profile"])), device="cpu", generator=gen
    ).T.contiguous()


def constrained_logits(lp, sites, prefix):
    ok = np.zeros(tuple(lp.shape), bool)
    for j, prev in enumerate(prefix.tolist()):
        valid = available(sites, prev)
        if not valid:
            raise ValueError("Incomplete restricted assignment")
        ok[j, list(valid)] = True
    return lp.masked_fill(~torch.as_tensor(ok, device=lp.device), -torch.inf)


def predictions(family, name, x, batch, draws, dist, sites=None):
    device = family.device
    state = family.encode(name, x)
    out = []
    for offset in range(0, draws.shape[1], batch):
        u = draws[:, offset : offset + batch]
        b = u.shape[1]
        prefix = torch.empty((b, 0), device=device, dtype=torch.int64)
        memory = None
        for i in range(len(u)):
            # The first step is identical for every empty prefix.
            if i == 0:
                lp, memory = family.step(name, x, state, i, prefix[:1], None)
                lp = lp.expand(b, -1)
                if memory is not None:
                    memory = memory.expand(b, *memory.shape[1:])
            else:
                lp, memory = family.step(name, x, state, i, prefix, memory)
            if sites is not None and offset >= OPTIONS["count"] // 2:
                lp = constrained_logits(lp, sites, prefix)
            mass = (lp / OPTIONS["temperature"] - OPTIONS["prior"] * dist[i]).softmax(1)
            cdf = mass.cumsum(1)
            a = torch.searchsorted(
                cdf, (u[i, :, None] * cdf[:, -1:]).contiguous(), right=True
            ).clamp(max=cdf.shape[1] - 1)
            prefix = torch.cat((prefix, a), 1)
        out.extend(
            dict(anchors=ids, part=x["part"], draw=offset + j)
            for j, ids in enumerate(prefix.tolist())
        )
    return out


def choose(q, task, scorer, paths, options=OPTIONS):
    geometry(q, paths)
    estimate(q, paths, task, scorer)
    if len(paths) != OPTIONS["count"] or any(set(c) & {"rho", "feasible"} for c in paths):
        raise ValueError("Wrong proposal population")

    def shortlist(method, near=0):
        items = select(
            paths,
            OPTIONS["budget"],
            OPTIONS["quality_penalty"],
            deduplicate=True,
            reserve_near=near,
            distance_limit_mm=OPTIONS["limit_mm"],
            method=method,
        )
        return [c["draw"] for c in items]

    result = dict(
        first=shortlist("given"),
        ranked=shortlist("quality"),
        reserve=shortlist("quality", options["near"]),
    )
    n = len({tuple(sorted(c["anchors"])) for c in paths})
    if min(map(len, result.values())) != min(n, OPTIONS["budget"]):
        raise ValueError("Dropped candidate")
    return dict(draws=[c["anchors"] for c in paths], n=n, chosen=result)


@torch.inference_mode()
def generate(family, source, scorer, task, folder, ds, names, limit, batch, local=False):
    options = LOCAL if local else OPTIONS
    if local and batch != 32:
        raise ValueError("Stratified evaluation requires 32 draws per batch")
    start = time.monotonic()
    data = Population(ds)
    if task != data.task:
        raise ValueError("Different validation task")
    count = min(limit or len(data.index), len(data.index))
    path = folder / (ds + "-blind.jsonl")
    settings = dict(
        options=options,
        models=names,
        source=source,
        n=count,
        dataset=ds,
        device=family.device,
        batch=batch,
        quality=digest(PATHS["round"][1]),
        data=digest(data.folder / "manifest.json"),
    )
    if path.with_suffix(".json").exists():
        old = json.loads(path.with_suffix(".json").read_text())
        if old["settings"] != settings or old["sha256"] != digest(path):
            raise ValueError("Previous experiment differs")
        return data, old
    tmp = path.with_suffix(".tmp")
    written = 0
    if tmp.exists():
        for record in map(json.loads, tmp.read_text().splitlines()):
            if record["index"] != written or record["spec"] != settings:
                raise ValueError("Different interrupted job")
            written += 1
    with tmp.open("a") as stream:
        for i in range(written, count):
            meta, item, labels = data.item(i)
            if labels is not None:
                raise ValueError("Unexpected labels")
            x = family.to_device(item)
            q = x["q"]
            u = noise(q).to(family.device)
            d = torch.as_tensor(group_dist(q, x["part"]), device=family.device)
            nets = {}
            sites = None
            if local:
                allowed = regions(q, x["part"], item["mask"].numpy())
                if available(allowed, []):
                    sites = allowed
            for name in names:
                candidates = predictions(family, name, x, batch, u, d, sites)
                if any(len(set(c["anchors"])) != len(meta["profile"]) for c in candidates):
                    raise ValueError("Duplicate contact site")
                nets[name] = choose(q, task, scorer, candidates, options)
                if local:
                    nets[name]["possible"] = sites is not None
                    if sites and not all(
                        c["max_distance_mm"] <= options["limit_mm"] for c in candidates[64:]
                    ):
                        raise ValueError("Unrestricted site in local stratum")
            stream.write(
                json.dumps(
                    dict(meta, index=i, spec=settings, part=x["part"], methods=nets),
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            stream.flush()
            if i == 0 or (i + 1) % 50 == 0:
                print(
                    folder.name,
                    ds,
                    i + 1,
                    "proposed",
                    round(time.monotonic() - start, 1),
                    "s",
                    (
                        round(torch.cuda.max_memory_reserved() / 2**20)
                        if family.device == "cuda"
                        else 0
                    ),
                    "MiB",
                    flush=True,
                )
    tmp.replace(path)
    meta = dict(settings=settings, sha256=digest(path))
    save_json(path.with_suffix(".json"), meta)
    return data, meta


def assess(folder, ds, data, meta):
    path = folder / (ds + "-blind.jsonl")
    rows = []
    for idx, r in enumerate(read(path, meta)):
        case, x, _ = data.item(idx)
        if (
            any(case[k] != r[k] for k in case)
            or x["part"] != r["part"]
            or idx != r["index"]
            or r["spec"] != meta["settings"]
        ):
            raise ValueError("Drift")
        q = x["q"]
        mask = x["mask"].numpy()
        memo = {}
        for name, methods in r["methods"].items():
            ids = np.array(methods["draws"])
            if (
                ids.shape != (OPTIONS["count"], len(r["profile"]))
                or ids.max() >= mask.shape[1]
                or ids.min() < 0
            ):
                raise ValueError("Bad sample")
            if not mask[np.arange(ids.shape[1])[None], ids].all():
                raise ValueError("Bad mask")
            selected = {}
            for mode, indices in methods["chosen"].items():
                candidates = [
                    dict(draw=j, part=r["part"], anchors=methods["draws"][j]) for j in indices
                ]
                if len({tuple(sorted(c["anchors"])) for c in candidates}) != len(indices):
                    raise ValueError("Reused contact set")
                geometry(q, candidates)
                for c in candidates:
                    key = tuple(c["anchors"])
                    if key not in memo:
                        memo[key] = score(q, key, data.task, c["part"])
                    c["rho"] = memo[key]
                selected[mode] = candidates
            for mode, candidates in selected.items():
                item = pick(candidates, 0.0 if mode == "reserve" else 1.0)
                rows.append(
                    dict(
                        **case,
                        model=name,
                        policy=mode,
                        unique=methods["n"],
                        budget=len(candidates),
                        draw=item["draw"],
                        rho=float(item["rho"] or 0.0),
                        feasible=int(item["rho"] is not None),
                        max_mm=item["max_distance_mm"],
                        joint=int(
                            item["rho"] is not None
                            and item["max_distance_mm"] <= OPTIONS["limit_mm"]
                        ),
                    )
                )
    n = meta["settings"]["n"]
    if len(rows) != n * len(meta["settings"]["models"]) * len(POLICIES):
        raise ValueError("Incomplete comparison")
    table = []
    for name in meta["settings"]["models"]:
        for mode in POLICIES:
            a = [x for x in rows if x["model"] == name and x["policy"] == mode]
            table.append(
                dict(
                    data=ds,
                    model=name,
                    policy=mode,
                    n=len(a),
                    min_checks=min(r["budget"] for r in a),
                    unique=fmean(r["unique"] for r in a),
                    rho=fmean(r["rho"] for r in a),
                    feasible=sum(r["feasible"] for r in a),
                    joint=sum(r["joint"] for r in a),
                )
            )
            print(table[-1], flush=True)
    write_csv(folder / (ds + "-summary.csv"), table)
    write_csv(folder / (ds + "-trials.csv"), rows)
    save_json(
        folder / (ds + "-audit.json"),
        dict(
            source=meta["sha256"],
            summary=digest(folder / (ds + "-summary.csv")),
            outcomes=digest(folder / (ds + "-trials.csv")),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--local-half",
        action="store_true",
        help="Use the second 64 draws for restricted sampling whenever geometrically possible",
    )
    p.add_argument(
        "--datasets", nargs="+", choices=["val", "fixed", "clear"], default=["val", "fixed"]
    )
    a = p.parse_args()
    if (
        not a.run.replace("_", "").isalnum()
        or a.batch < 1
        or (a.limit is not None and a.limit <= 0)
    ):
        p.error("Invalid options")
    family, source = networks(a.run, a.device)
    if len(set(a.models)) != len(a.models) or not set(a.models).issubset(family.models):
        raise ValueError("Unknown model")
    _, scorer, task = model("round", a.device)
    folder = (DIR / "local" if a.local_half else DIR) / ("debug" if a.limit else "runs") / a.run
    folder.mkdir(exist_ok=True, parents=True)
    for ds in a.datasets:
        data, meta = generate(
            family, source, scorer, task, folder, ds, a.models, a.limit, a.batch, a.local_half
        )
        assess(folder, ds, data, meta)


if __name__ == "__main__":
    main()
