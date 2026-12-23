"""Check the complete P1 conversion before creating training targets.

Run with the preprocessing interpreter. Only load raw MANO records from a trusted
ARCTIC installation, as the official records contain pickled dictionaries.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import multiprocessing as mp

import numpy as np
from scipy.spatial.transform import Rotation
from hot3d_preprocess.clips import modes
from .cli import DEFAULT, ROOT, protocol, summarize
from .geometry import PARTS, object_id
from .mano import hands, model, SIDES


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def audit(job):
    root, out, cfg, split, sequence = job
    path = out / "train_arctic" / ("clip-" + sequence.replace("/", "--") + ".npz")
    raw = root / "arctic_data/data/raw_seqs"
    try:
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        digest = sha256(json.dumps(cfg, sort_keys=True).encode())
        for suffix in (".mano.npy", ".object.npy"):
            digest.update((raw / (sequence + suffix)).read_bytes())
        check(d["signature"] == digest.hexdigest(), "stale raw records")
        check(
            d["split"] == split
            and d["sequence_id"] == sequence
            and d["participant_id"] == sequence.split("/")[0],
            "split/identity",
        )
        obj = np.load(raw / (sequence + ".object.npy"), allow_pickle=False)
        n = len(obj)
        name = sequence.split("/")[1].split("_")[0]
        check(np.array_equal(d["frame_id"], np.arange(n)), "frame order")
        check(
            np.array_equal(d["frame_index"], np.repeat(np.arange(n), 2))
            and np.array_equal(d["link_id"], np.tile([0, 1], n)),
            "row pairing",
        )
        check(np.array_equal(d["joint_angle_rad"], obj[:, 0]), "joint angle")
        # Use the relative transform, not the forward assembly routine.
        base = d["T_world_from_hinge"]
        check(
            np.allclose(base[:, :3, :3], Rotation.from_rotvec(obj[:, 1:4]).as_matrix(), atol=1e-7)
            and np.allclose(base[:, :3, 3], obj[:, 4:] * 0.001, atol=1e-7),
            "base pose",
        )
        T = d["T_world_from_object"]
        relative = np.linalg.inv(base)[:, None] @ T.reshape(n, 2, 4, 4)
        for j, part in enumerate(PARTS):
            tag = name + "." + part
            check(
                (d["object_id"][j::2] == object_id(name, j)).all()
                and (d["object_uid"][j::2] == tag).all(),
                "object identity",
            )
            R = relative[:, j, :3, :3]
            expected = Rotation.from_euler("z", -j * obj[:, 0].astype(float)).as_matrix()
            check(np.allclose(R, expected, rtol=0.0, atol=1e-7), "wrong hinge axis")
            center = np.array(cfg["links"][tag]["surface_center_m"])
            check(np.allclose(relative[:, j, :3, 3], R @ center, rtol=0.0, atol=1e-7), "hinge pivot")
        counts = np.diff(d["offsets"])
        check(
            len(counts) == 2 * n
            and np.all(counts >= 0)
            and d["offsets"][0] == 0
            and d["offsets"][-1] == len(d["contact_xyz"]),
            "contact offsets",
        )
        row = np.repeat(np.arange(2 * n), counts)
        side, vid = d["hand_id"], d["vertex_id"]
        check(np.all(side <= 1) and np.all((vid >= 0) & (vid < 778)), "hand/vertex index")
        key = (row // 2 * 2 + side) * 778 + vid
        check(len(np.unique(key)) == len(key), "hand vertex assigned to both links")
        by_hand = np.bincount(row * 2 + side)
        check(np.all((by_hand == 0) | (by_hand >= cfg["min_vertices"])), "tiny patches")
        directory = root / "body_models/mano"
        unit = np.stack([model(directory / f"MANO_{s.upper()}.pkl")["unit_ids"] for s in SIDES])
        check(
            np.array_equal(unit[side, vid], d["unit_id"])
            and np.array_equal(d["slot_id"], 6 * side + d["unit_id"]),
            "anatomical unit",
        )
        active = np.zeros((2 * n, 12), bool)
        active[row, d["slot_id"]] = True
        check(
            np.array_equal(active, d["active_mask"])
            and np.array_equal(modes(d["frame_index"], active, n), d["frame_mode"]),
            "active mask",
        )
        distance = np.linalg.norm(d["hand_xyz"] - d["contact_xyz"], axis=-1)
        dot = (d["contact_normal"] * d["hand_normal"]).sum(axis=-1)
        check(
            np.allclose(distance, d["distance_m"], rtol=0.0, atol=1.0e-7)
            and (distance <= cfg["distance_mm"] * 0.001 + 1.0e-7).all(),
            "contact distance",
        )
        check(
            np.allclose(dot, d["normal_dot"], rtol=0.0, atol=5.0e-7)
            and (dot <= cfg["max_dot"] + 5.0e-7).all(),
            "contact orientation",
        )
        for k in ("hand_normal", "contact_normal"):
            check(
                np.allclose(np.linalg.norm(d[k], axis=-1), 1.0, rtol=0.0, atol=1.0e-5), "normal length"
            )
        # Round trip a sample of frames from each clip to the original MANO pose.
        occupied = np.unique(row // 2)
        err = 0.0
        if len(occupied):
            frames = occupied[np.linspace(0, len(occupied) - 1, min(len(occupied), 5), dtype=int)]
            params = np.load(raw / (sequence + ".mano.npy"), allow_pickle=True).item()
            xyz, normals, _ = hands(params, directory, frames)
            take = np.isin(row // 2, frames)
            pose = T[row[take]]
            selected = (np.searchsorted(frames, row[take] // 2), side[take], vid[take])
            world = np.einsum("bij,bj->bi", pose[:, :3, :3], d["hand_xyz"][take]) + pose[:, :3, 3]
            world_n = np.einsum("bij,bj->bi", pose[:, :3, :3], d["hand_normal"][take])
            err = float(np.linalg.norm(world - xyz[selected], axis=1).max())
            check(
                err < 1.0e-6 and np.allclose(world_n, normals[selected], rtol=0, atol=1.0e-6),
                "world coordinates",
            )
        return sequence, split, summarize(d), min(5, len(occupied)), err
    except Exception as exc:
        raise ValueError(f"{sequence}: {exc}") from exc


def verify(root, out, workers):
    splits = protocol(root)
    cfg = json.loads((out / "config.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    names = {(k, s) for k in ("train", "val") for s in splits[k]}
    paths = {"clip-" + s.replace("/", "--") + ".npz" for _, s in names}
    check({p.name for p in (out / "train_arctic").glob("clip-*.npz")} == paths, "P1 file list")
    check(set(summary["sequences"]) == {s for _, s in names}, "summary sequences")
    totals = {k: Counter() for k in ("train", "val")}
    checked = 0
    error = 0.0
    with mp.get_context("spawn").Pool(workers) as pool:
        jobs = [(root, out, cfg, key, seq) for key, seq in sorted(names)]
        for sequence, split, stats, num, err in pool.imap_unordered(audit, jobs):
            check(dict(split=split, **stats) == summary["sequences"][sequence], sequence)
            totals[split].update(stats)
            checked += num
            error = max(error, err)
    check(totals == summary["totals"], "summary totals")
    return dict(p1=totals, world_check_frames=checked, max_world_error_m=error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=ROOT / "processed/arctic")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    print(json.dumps(verify(args.root, args.out, args.workers), indent=2))
