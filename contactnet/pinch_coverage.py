"""Separate missing 2F-85 geometry from limitations of a learned contact proposal."""

import argparse
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from .data import observation
from .pinch import PROFILE, ROOT, registry, attach
from .pinch_teacher import RUN, check_split


def measure(data, split):
    hd, records = registry(data, split)
    rows = []
    for k, record in records.items():
        obs = observation(ROOT / "processed" / data, k)
        m = obs["meta"]
        check_split(m, hd)
        pair = attach(obs, hd, record)
        closest = []
        partner = []
        if pair is not None:
            points = obs["x"] * obs["surf"]["radius"] + obs["surf"]["origin"]
            links = obs["slot"] // 12
            on_link = pair["anchor"] // 2048
            for i in np.unique(on_link):
                tree = cKDTree(points[links == i])
                for pad, dest in enumerate([closest, partner]):
                    dest.extend((tree.query(pair["xyz"][on_link == i, pad])[0] * 1000.0).tolist())
        rows.append(
            dict(
                meta=m,
                sites=len(closest),
                dmin_mm=min(closest, default=None),
                min_either_mm=min(closest + partner, default=None),
                sites10=sum(x <= 10 for x in closest),
                sites5=sum(x <= 5 for x in closest),
            )
        )
    return rows


def stats(rows):
    valid = [r for r in rows if r["sites"]]
    return dict(
        observations=len(rows),
        available=len(valid),
        within_10mm=sum(bool(x["sites10"]) for x in rows),
        within_5mm=sum(bool(x["sites5"]) for x in rows),
        either_10mm=sum(x["min_either_mm"] <= 10.0 for x in valid),
        best_gdist=float(np.mean([x["dmin_mm"] for x in valid])) if valid else None,
        median_sites=float(np.median([r["sites"] for r in rows])),
    )


def run(data, split, dest):
    rr = measure(data, split)
    by_object = defaultdict(list)
    for row in rr:
        m = row["meta"]
        group = m["object_uid"].split(".")[0] if data == "arctic" else str(m["object_id"])
        by_object[group].append(row)
    result = dict(
        catalog=PROFILE,
        all=stats(rr),
        by_object={k: stats(v) for k, v in by_object.items()},
        details=rr,
    )
    dest.mkdir(exist_ok=True, parents=True)
    (dest / f"{data}_{split}.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(data, split, result["all"])
    for k, r in sorted(result["by_object"].items()):
        print(k, r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("hot3d", "arctic"), nargs="+", default=["hot3d", "arctic"])
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--out", type=Path, default=RUN / "coverage")
    args = p.parse_args()
    for d in args.data:
        run(d, args.split, args.out)
