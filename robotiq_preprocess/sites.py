"""Build a canonical 2F-85 site catalog for the selected object/link surfaces."""

import argparse
import multiprocessing as mp
from pathlib import Path
import json
import time
import numpy as np

from .geometry import ROOT, DEST, candidates, PARAM, native, object_model, surface, file_hash


def ids(data):
    if data == "arctic":
        return list(range(101, 123))
    with (ROOT / "runs/hot3d_study/labels/train.jsonl").open() as f:
        test = set(json.loads(next(f))["split"]["test_objects"])
    if data == "test":
        return sorted(test)
    if data == "hot3d":
        return sorted(set(range(1, 34)) - test)
    return ids("hot3d") + ids("arctic")


def generate(job):
    oid, path, limit = job
    path = path / f"obj_{oid:06d}.npz"
    t = time.monotonic()
    extra = int(oid >= 101)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if not (
                z["oid"] == oid
                and z["native"] == native()["digest"]
                and z["params"] == json.dumps(PARAM, sort_keys=True)
                and z["mesh"] == object_model(oid)[1]
                and z["surface"] == surface(oid)[2]
                and z["limit"] == limit
                and z["extra_rotations"] == extra
            ):
                raise ValueError(f"Mismatched catalog settings {path}")
            stats = json.loads(str(z["stats"]))
    else:
        data, stats = candidates(oid, limit, extra)
        widths = native()["aperture"][data["index"]] * 1000
        stats["width_mm"] = (
            np.round(np.percentile(widths, [0, 50, 100]), 3).tolist() if len(widths) else []
        )
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **data, stats=json.dumps(stats))
        path.with_suffix(".tmp").replace(path)
    return oid, dict(**stats, sha256=file_hash(path)), round(time.monotonic() - t, 1)


def main():
    from .profile import PROFILE

    if PROFILE != "standard":
        raise ValueError("Use robotiq_preprocess.extended for the alternate catalog")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["hot3d", "arctic", "dev", "test"], default="dev")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, default=DEST / "sites")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(x, a.out, a.limit) for x in ids(a.data)]
    summary = {}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for oid, stats, seconds in pool.imap_unordered(generate, jobs):
            summary[oid] = stats
            print(
                oid,
                *[stats[k] for k in ("paired", "anchors", "poses", "width_mm")],
                seconds,
                flush=True,
            )
    (a.out / f"{a.data}.json").write_text(json.dumps(summary, sort_keys=True, indent=2))
    print(
        "anchors",
        sum(s["anchors"] for s in summary.values()),
        "objects with sites",
        sum(s["anchors"] > 0 for s in summary.values()),
        "/",
        len(jobs),
    )


if __name__ == "__main__":
    main()
