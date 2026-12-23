"""Build matched inputs for an architecture comparison with no learned score in its teacher.

One partition per condition from the frozen original Net1. ConDexScale's
observed-patch mask and exclusion of used indices are common to both decoders.
The static LP is called only on train and cannot influence validation features.
"""

import argparse
from collections import Counter
import json
import time
import numpy as np
import torch

from contactnet.data import observation
from contactnet.teacher import condition, group_dist, search_rng, score
from contactnet.fit_restart import write_atomic
from .common import digest, save_json
from .conditional_data import OUT, train_inputs, check_train
from .condex_hot3d import config, examples, HOT
from .condex_original import Original, compatible
from .condex_tables import BASE, read
from .condex_predict import eligible_cases
from .scenes import key_name

DRAWS = 96
KEEP = 6
LABEL_SEED = 2026
VERSION = "shared-group-v1"


def sample(q, part, mask, count=DRAWS):
    """First nearest; then local and uniform coverage on the same valid surface."""
    n = len(q["profile"])
    if mask.shape != (n, 2048) or mask.dtype != bool or mask.sum(1).min() < n:
        raise ValueError("Invalid common mask")
    rng = search_rng(q, LABEL_SEED, part)
    distances = group_dist(q, part)
    anchor = np.empty((count, n), dtype=np.int64)
    for i in range(n):
        ids = np.flatnonzero(mask[i])
        local = distances[i, ids]
        cost = rng.gumbel(size=(count, len(ids)))
        cost[0] = 0.0
        # One nearest, one third local draws, then unweighted coverage.
        cost[: 1 + count // 3] -= local[None] / 0.065
        if i:
            # Distinct sites are required by both decoders.
            use = np.isin(anchor[:, :i], ids)
            rr, cc = np.nonzero(use)
            cost[rr, np.searchsorted(ids, anchor[rr, cc])] = -np.inf
        anchor[:, i] = ids[cost.argmax(1)]
    return list(dict.fromkeys(map(tuple, anchor.tolist())))


def train_labels(q, task, part, allowed):
    pool = sample(q, part, allowed)
    valid = []
    for ids in pool:
        m = score(q, ids, task, part)
        if m is not None:
            valid.append(dict(anchors=list(ids), rho=m))
    valid.sort(key=lambda t: -t["rho"])
    return dict(attempted=len(pool), feasible=len(valid), target=valid[:KEEP])


def inputs(ds):
    if ds == "train":
        yield from train_inputs()
    elif ds == "val":
        yield from examples()
    elif ds in ("fixed", "clear"):
        for e, name, ts, obs in eligible_cases(False, ds == "clear"):
            yield dict(id=key_name(e, name)), e, ts[0], obs, None
    else:
        raise ValueError(ds)


def source(ds):
    path = (
        OUT / "train-observations.json"
        if ds == "train"
        else BASE / ("hot3d_val" if ds == "val" else ds) / "blind.jsonl"
    )
    return digest(path)


def references(ds):
    if ds == "train":
        return {}
    folder = BASE / ("hot3d_val" if ds == "val" else ds)
    refs = {}
    for r in read(folder / "blind.jsonl", json.loads((folder / "blind.json").read_text())):
        if ds in ("fixed", "clear"):
            tag = r["id"]
        else:
            tag = r["meta"]["clip"] + "#" + str(r["meta"]["row"])
        refs[tag, r["profile"]] = r.get("methods", r.get("candidates"))["original"][0]
    return refs


def identity(z):
    return z["id"] if "id" in z else z["clip"] + "#" + str(z["row"])


def validate_record(rec, meta, ds, reference=None):
    if rec["meta"] != meta:
        raise ValueError("Unexpected observation")
    if ds == "train":
        check_train(meta, config()["split"])
    for p, a in rec["conditions"].items():
        n = len(p)
        mask = a["mask"]
        if mask.shape != (n, 2048) or mask.dtype != torch.bool or int(mask.sum(1).min()) < n:
            raise ValueError("Insufficient common mask")
        if a["part"].count(0) != 1 or set(a["part"]) - {-1} != set(range(n)):
            raise ValueError("Bad hand grouping")
        if ds != "train":
            if "target" in a or "rho" in a:
                raise ValueError("Evaluation target leaked")
            if reference is not None:
                b = reference.pop((rec["id"], p))
                if (
                    b["part"] != a["part"]
                    or b["partition_id"] != a["cid"]
                    or b["n_mask"] != mask.sum(1).tolist()
                ):
                    raise ValueError("Different reference conditions")
        else:
            if (
                len(a["target"]) != min(KEEP, a["feasible"])
                or not a["feasible"] <= a["attempted"] <= DRAWS
            ):
                raise ValueError("Invalid supervision")
            for c in a["target"]:
                anchors = c["anchors"]
                if (
                    len(anchors) != n
                    or len(set(anchors)) != n
                    or not all(mask[i, j].item() and 0 <= j < 2048 for i, j in enumerate(anchors))
                ):
                    raise ValueError("Target outside common support")
                if not 0 <= c["rho"] < 1000:
                    raise ValueError("Incorrect physical score")


def verify_queries(ds, folder):
    info = json.loads((folder / "manifest.json").read_text())
    if info["version"] != VERSION or info["split"] != ds or info["source"] != source(ds):
        raise ValueError("Changed conditional inputs")
    if info["task"] != config()["task"]:
        raise ValueError("Different task")
    for row in info["rows"]:
        if digest(folder / row["file"]) != row["sha256"]:
            raise ValueError("Changed cached features")
    return info


@torch.inference_mode()
def build(ds, net):
    folder = OUT / ds
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    task = config()["task"]
    opts = dict(
        version=VERSION,
        split=ds,
        source=source(ds),
        task=task,
        net1=net.meta["checkpoints"]["stage1_v11"]["sha256"],
        revision=net.meta["revision"],
        seed=LABEL_SEED,
        draws=DRAWS,
        keep=KEEP,
    )
    spec = folder / "options.json"
    if spec.exists():
        if json.loads(spec.read_text()) != opts:
            raise ValueError("Settings changed")
    elif any(folder.glob("*.pt")):
        raise ValueError("Unknown input files")
    else:
        save_json(spec, opts)
    refs = references(ds)
    rows = []
    counts = Counter()
    minmask = 2048
    identities = set()
    for i, (z, e, t, obs, cad) in enumerate(inputs(ds), 1):
        tag = identity(z)
        if tag in identities:
            raise ValueError("Duplicate scene")
        identities.add(tag)
        path = folder / f"{i:05d}.pt"
        profiles = [p for p in ("PPP", "PPPP") if compatible(t, p) == "eligible"]
        if path.exists():
            rec = torch.load(path, map_location="cpu", weights_only=True)
        else:
            x = net.inputs(e, t, obs, segments=z.get("segments"), cad=cad)
            rec = dict(id=tag, meta=obs["meta"], features=x["features"], conditions={})
            for p in profiles:
                cid = int(net.partitions(x, len(p))[0][0])
                run, _, _, part, mask, ref, _ = net.encoded(x, cid)
                values = dict(cid=cid, part=part, mask=run["cond_mask"][0], ug=run["cond_ug"][0])
                if ds == "train":
                    q = condition(obs, task, p)
                    values.update(train_labels(q, task, part, mask))
                rec["conditions"][p] = values
            validate_record(rec, obs["meta"], ds)
            write_atomic(path, lambda stream: torch.save(rec, stream))
        if rec["id"] != tag or list(rec["conditions"]) != profiles:
            raise ValueError("Old cache order")
        validate_record(rec, obs["meta"], ds, refs)
        row = dict(id=tag, profiles=profiles, file=path.name, sha256=digest(path))
        if ds in ("train", "val"):
            row.update(clip=z["clip"], row=z["row"])
        else:
            row.update(kind=t["shape"], session=e["session"])
        if ds == "train":
            row.update(labeled=[p for p in profiles if rec["conditions"][p]["target"]])
        rows.append(row)
        for p, v in rec["conditions"].items():
            counts[p] += 1
            minmask = min(minmask, int(v["mask"].sum(1).min()))
            if ds == "train":
                counts["labeled_" + p] += int(bool(v["target"]))
                counts["sampled"] += v["attempted"]
                counts["feasible"] += v["feasible"]
                counts["targets"] += len(v["target"])
        if i == 1 or i % 50 == 0:
            print(ds, i, dict(counts), minmask, round(time.monotonic() - start, 2), flush=True)
    if not rows or refs:
        raise ValueError("Missing cases")
    save_json(folder / "manifest.json", dict(opts, counts=counts, min_mask=minmask, rows=rows))
    print(
        "complete",
        ds,
        len(rows),
        dict(counts),
        minmask,
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=["train", "val", "fixed", "clear"], required=True
    )
    args = parser.parse_args()
    original = Original("cpu")
    for ds in args.datasets:
        build(ds, original)
