"""Prepare single-hand training inputs for the matched decoder experiment.

Uses the list of HOT3D training observations but no previous teacher's groups,
targets, physical scores or anchor choices. Held-out people or objects are
rejected even if only one of the two attributes is held out.
"""

import argparse, json, time
from collections import Counter
from pathlib import Path
import numpy as np
from contactnet.data import observation, clip
from .condex_hot3d import HOT, DATA, assignments, config
from .common import ROOT, digest, save_json

STUDY = ROOT / "runs/hot3d_study"
OUT = STUDY / "conditional"
TRAIN = STUDY / "single_labels/train.jsonl"


def check_train(m, split):
    if (
        m["participant"] in split["test_people"] + split["val_people"]
        or m["object_id"] in split["test_objects"] + split["val_objects"]
    ):
        raise ValueError("Held-out sample")


def prepare():
    from hot3d_preprocess.geometry import load_mesh

    cfg = config()
    split = cfg["split"]
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    observations = {}
    counts = Counter()
    with TRAIN.open() as f:
        settings = json.loads(next(f))
        if (
            settings["split"] != split
            or settings["task"] != cfg["task"]
            or settings["mode"] != "single-per-object"
        ):
            raise ValueError("Wrong source")
        for line in f:
            r = json.loads(line)
            m = r["meta"]
            check_train(m, split)
            if r["profile"] != "PPP":
                continue
            rel = m["clip"]
            if rel in observations:
                raise ValueError("Multiple observations per clip")
            observations[rel] = m
    cache = OUT / "train-map.jsonl"
    saved = {}
    if cache.exists():
        with cache.open() as f:
            for rec in map(json.loads, f):
                rel = rec["clip"]
                if rel in saved:
                    raise ValueError("Duplicate clip in cache")
                saved[rel] = rec
    rows = []
    with cache.open("a") as fp:
        for i, (rel, m) in enumerate(observations.items(), 1):
            row = m["row"]
            path = HOT / rel
            d = clip(path)
            active = np.flatnonzero(d["active_mask"][row]).tolist()
            if len(active) < 3 or active[0] // 6 != active[-1] // 6:
                raise ValueError("Unexpected contact set")
            if 0 not in active and 6 not in active:
                counts["no_thumb"] += 1
                continue
            obs = observation(HOT, (rel, row))
            if obs["meta"] != m:
                raise ValueError("Changed observation")
            saved_row = saved.pop(rel, None)
            if saved_row:
                if (
                    saved_row["meta"] != m
                    or saved_row["active"] != active
                    or saved_row["sha"] != digest(path)
                ):
                    raise ValueError("Stale observation cache")
                rec = saved_row
            else:
                sl = slice(*d["offsets"][row : row + 2])
                with np.load(path) as z:
                    segments = assignments(
                        (DATA / rel).with_suffix(".tar"), z["vertex_id"][sl], z["unit_id"][sl]
                    )
                rec = dict(
                    clip=rel,
                    row=row,
                    meta=m,
                    object_id=m["object_id"],
                    active=active,
                    segments=segments,
                    sha=digest(path),
                )
                fp.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fp.flush()
            rows.append(rec)
            counts["PPP"] += 1
            counts["PPPP"] += int(len(active) >= 4)
            if i == 1 or i % 100 == 0:
                print(i, dict(counts), round(time.monotonic() - start, 1), flush=True)
    if saved:
        raise ValueError("Unexpected cached entries")
    shapes = {}
    for oid in sorted({r["object_id"] for r in rows}):
        path = DATA / "object_models" / f"obj_{oid:06d}.glb"
        mesh = load_mesh(path)
        com = mesh.center_mass
        if (
            not np.isfinite(com).all()
            or np.any(com < mesh.bounds[0])
            or np.any(com > mesh.bounds[1])
        ):
            raise ValueError("Invalid CAD center")
        radius = np.linalg.norm(mesh.vertices - com, axis=1).max()
        surf = HOT / "objects" / f"obj_{oid:06d}.npz"
        with np.load(surf) as sq:
            if (
                sq["object_xyz"].shape != (2048, 3)
                or np.max(np.linalg.norm(sq["object_xyz"] - com, axis=1)) > radius + 0.00001
            ):
                raise ValueError("Surface frame mismatch")
        shapes[str(oid)] = dict(
            radius_m=float(radius), center=com.tolist(), cad=digest(path), surface=digest(surf)
        )
    save_json(
        OUT / "train-observations.json",
        dict(
            split=split,
            source=digest(TRAIN),
            counts=counts,
            shapes=shapes,
            clips=len(rows),
            sequences=len({r["meta"]["sequence"] for r in rows}),
            people=sorted({r["meta"]["participant"] for r in rows}),
            objects=sorted({r["object_id"] for r in rows}),
            observations=rows,
        ),
    )
    print(dict(counts), len(rows), round(time.monotonic() - start, 1), flush=True)


def train_inputs():
    src = json.loads((OUT / "train-observations.json").read_text())
    if src["split"] != config()["split"] or src["source"] != digest(TRAIN):
        raise ValueError("Train set changed")
    for oid, sh in src["shapes"].items():
        if sh["surface"] != digest(HOT / "objects" / f"obj_{int(oid):06d}.npz"):
            raise ValueError("Surface changed")
    for z in src["observations"]:
        rel, row = z["clip"], z["row"]
        if digest(HOT / rel) != z["sha"]:
            raise ValueError("Clip changed")
        check_train(z["meta"], src["split"])
        d = clip(HOT / rel)
        obs = observation(HOT, (rel, row))
        if obs["meta"] != z["meta"]:
            raise ValueError("Clip identity changed")
        sh = src["shapes"][str(z["object_id"])]
        cad = dict(
            cad_center_mass=sh["center"], surface_centroid=[0.0, 0.0, 0.0], radius_m=sh["radius_m"]
        )
        xyz = d["contact_xyz"][slice(*d["offsets"][row : row + 2])]
        t = dict(
            name="object_" + str(z["object_id"]), active=z["active"], surface_mesh_m=xyz.tolist()
        )
        e = dict(world_from_mesh={t["name"]: obs["pose"].tolist()})
        yield z, e, t, obs, cad


if __name__ == "__main__":
    prepare()
