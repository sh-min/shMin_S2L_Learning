"""Convert local ARCTIC training and validation sequences. Never ingest the official test."""

import argparse
import os
from collections import Counter
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import trimesh

from hot3d_preprocess.cli import save
from hot3d_preprocess.geometry import SIDES, UNITS
from hot3d_preprocess.clips import FRAME_MODES
from .geometry import process, mesh, PARTS, NAMES, object_id

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(os.environ.get("ARCTIC_ROOT", ROOT / "datasets/arctic")).expanduser()


def protocol(root):
    data = root / "arctic_data/data"
    p = json.loads((data / "splits_json/protocol_p1.json").read_text())
    if set(p) != {"train", "val", "test"} or len(sum(p.values(), [])) != len(set(sum(p.values(), []))):
        raise ValueError("P1 sequence overlap")
    sets = [{s.split("/")[0] for s in lst} for lst in p.values()]
    if any(a & b for i, a in enumerate(sets) for b in sets[:i]):
        raise ValueError("P1 subject overlap")
    return p


def prepare(root, out):
    raw = root / "arctic_data/data"
    meta = raw / "meta/object_vtemplates"
    (out / "objects").mkdir(exist_ok=True, parents=True)
    (out / "train_arctic").mkdir(exist_ok=True)
    links = {}
    models = [root / "body_models/mano" / f"MANO_{side.upper()}.pkl" for side in SIDES]
    digest = sha256()
    for path in models:
        digest.update(path.read_bytes())
    for name in NAMES:
        for i, link in enumerate(PARTS):
            path = meta / name / (link + ".obj")
            oid = object_id(name, i)
            m = mesh(path)
            center = m.centroid
            links[name + "." + link] = dict(
                id=oid,
                surface_center_m=center.tolist(),
                watertight=bool(m.is_watertight),
                winding_consistent=bool(m.is_winding_consistent),
            )
            if not m.is_winding_consistent:
                raise ValueError(f"Review surface {path}")
            xyz, f = trimesh.sample.sample_surface(m, 2048, seed=oid)
            xyz = (xyz - center).astype("f")
            n = m.face_normals[f].astype("f")
            digest.update(path.read_bytes())
            digest.update(xyz.tobytes() + n.tobytes())
            target = out / "objects" / f"obj_{oid:06d}.npz"
            data = dict(object_id=oid, object_xyz=xyz, object_normal=n)
            if target.exists():
                with np.load(target, allow_pickle=False) as z:
                    if not all(np.array_equal(z[k], v) for k, v in data.items()):
                        raise ValueError(f"Surface mismatch {target}. Use a separate output.")
            else:
                save(target, data)
    config = dict(
        schema=1,
        units="m",
        contact_source="arctic_mano_link_mesh",
        hand_order=list(SIDES),
        unit_order=list(UNITS),
        frame_modes=list(FRAME_MODES),
        points=2048,
        stride=1,
        distance_mm=5.0,
        max_dot=-0.3,
        min_vertices=3,
        model_sha256=digest.hexdigest(),
        links=links,
        split="protocol_p1",
        timestamp="sequence-relative nominal 30 Hz",
        hinge_axis=[0, 0, -1],
    )
    settings = out / "config.json"
    if settings.exists() and json.loads(settings.read_text()) != config:
        raise ValueError("Conversion settings changed. Select another output.")
    save(settings, config)
    return config


def summarize(d):
    mask = d["active_mask"].reshape(-1, 2, 12)
    by_link = mask.any(2)
    both = mask[:, :, :6].any(2) & mask[:, :, 6:].any(2)
    two_hands = mask[:, :, :6].any((1, 2)) & mask[:, :, 6:].any((1, 2))
    single = (by_link.sum(1) == 1) & both.any(1)
    multi = two_hands & by_link.all(1)
    enough = mask.sum((1, 2)) >= 4
    return dict(
        sequences=1,
        frames=len(mask),
        contacts=len(d["contact_xyz"]),
        both=int(two_hands.sum()),
        single=int(single.sum()),
        single4=int((single & enough).sum()),
        multi=int(multi.sum()),
        multi4=int((multi & enough).sum()),
        split_finger=int((multi & mask.all(1).any(1)).sum()),
    )


def convert(job):
    root, out, cfg, split, name = job
    s = sha256(json.dumps(cfg, sort_keys=True).encode())
    for suffix in (".mano.npy", ".object.npy"):
        s.update((root / "arctic_data/data/raw_seqs" / (name + suffix)).read_bytes())
    signature = s.hexdigest()
    path = out / "train_arctic" / ("clip-" + name.replace("/", "--") + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if (
                str(d["signature"]) == signature
                and str(d["sequence_id"]) == name
                and str(d["split"]) == split
            ):
                return split, name, "cached", summarize(d)
    d = process(root, name, cfg, signature)
    d["split"] = split
    save(path, d)
    return split, name, "processed", summarize(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=ROOT / "processed/arctic")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    splits = protocol(args.root)
    cfg = prepare(args.root, args.out)
    jobs = [(args.root, args.out, cfg, key, name) for key in ("train", "val") for name in splits[key]]
    jobs.sort(key=lambda t: t[-1].split("/")[1].split("_")[0])
    print("P1", {k: len(v) for k, v in splits.items()}, "selected", len(jobs), flush=True)
    rng = mp.get_context("spawn")
    counts = {k: Counter() for k in ("train", "val")}
    records = {}
    start = time.monotonic()
    with rng.Pool(args.workers) as pool:
        for j, (split, name, status, stats) in enumerate(pool.imap_unordered(convert, jobs), 1):
            records[name] = dict(split=split, **stats)
            counts[split].update(stats)
            if j == 1 or j % 20 == 0 or j == len(jobs):
                print(j, name, status, round(time.monotonic() - start, 1), "s", flush=True)
    save(args.out / "summary.json", dict(totals=counts, sequences=dict(sorted(records.items()))))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
