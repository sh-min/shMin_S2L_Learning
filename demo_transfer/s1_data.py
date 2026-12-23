"""Session-disjoint S1 adaptation. Deduplicate before expanding the 3/4-tip tasks.

The physical part models are the same in all sessions. This measures transfer
to another recording of the same assembly, not geometry generalization.
The only source of training targets is the contact geometry of the two train
sequences and their LP solutions. No model predictions or evaluation responses
are used. Keep both the per-observation and original 108-event denominators.
"""

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter
from functools import lru_cache
from hashlib import sha256

import numpy as np

from contactnet.data import observation
from contactnet.teacher import (
    LABEL_VERSION,
    condition,
    label,
    proposals,
    score,
    validate,
)

from .common import DATA, PARTS, ROOT, RUN, digest, save_json

OUT = RUN / "s1_finetune"
SPLITS = {
    "train": ("261127_S1A2", "261127_S1B2"),
    "val": ("261127_S1C2",),
    "held": ("261209_S1A2",),
}
PROFILES = ("PPP", "PPPP")
SURFACES = ("fixed", "clear")
TASK = json.loads((ROOT / "contactnet/pilot.json").read_text())
SEED = 3
TRIALS = 12
RADII = (10, 30)
VERSION = "s1-round-1"
EXPECTED = {"train": (108, 88), "val": (50, 45), "held": (54, 52)}


def compact(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(rec):
    # Ignore arbitrary contact order, global pose and event IDs.
    # Compare the mesh-local contact set (including finger membership) at 1 μm.
    pairs = sorted(
        (int(s), *np.rint(np.array(x) * 1.0e6).astype(np.int64).tolist())
        for s, x in zip(rec["slot_ids"], rec["surface_mesh_m"], strict=True)
    )
    return sha256(compact([rec["shape"], pairs]).encode()).hexdigest()


@lru_cache(maxsize=8)
def surface_path(kind, surface):
    if kind not in ("top", "leg") or surface not in SURFACES:
        raise ValueError("Invalid S1 surface")
    p = DATA / ("objects" if surface == "fixed" else "tip_clear") / f"obj_{PARTS[kind]:06d}.npz"
    sig = json.loads((DATA / "tip_clear/index.json").read_text())["objects"][kind]
    if digest(p) != sig["original" if surface == "fixed" else "surface"]:
        raise ValueError("Changed object geometry")
    return p


def inventory(split):
    seen = {}
    result = []
    for session in SPLITS[split]:
        meta = json.loads((DATA / (session + ".json")).read_text())
        if (
            session != meta["info"]["name"]
            or sha256(json.dumps(meta["frames"], sort_keys=True).encode()).hexdigest()
            != meta["info"]["signature"]
        ):
            raise ValueError("Invalid demonstration metadata")
        for event in meta["frames"]:
            if event["session"] != session or not event["scenario"].startswith("S1"):
                raise ValueError("Wrong sequence")
            for t in event["targets"]:
                active = t["active"]
                if len(active) < 3:
                    continue
                if t["shape"] not in ("leg", "top") or sorted(set(t["slot_ids"])) != active:
                    raise ValueError("Unexpected hand contacts")
                uid = fingerprint(t)
                tag = event["id"] + "_" + t["name"]
                first = seen.setdefault(uid, tag)
                if not first.startswith(session + "_"):
                    raise ValueError("Duplicated contacts across sessions")
                for p in PROFILES:
                    if len(active) < len(p):
                        continue
                    result.append(
                        {
                            "id": tag,
                            "first": first,
                            "unique": tag == first,
                            "fingerprint": uid,
                            "session": session,
                            "row": t["row"],
                            "keyframe": event["keyframe"],
                            "part": t["name"],
                            "kind": t["shape"],
                            "profile": p,
                            "slots": t["slot_ids"],
                            "active": active,
                            "source": meta["info"]["signature"],
                            "split": split,
                        }
                    )
    if len({(a["id"], a["profile"]) for a in result}) != len(result):
        raise ValueError("Repeated record")
    return result


def rows(split, unique=True):
    return [r for r in inventory(split) if r["unique"] or not unique]


def split_audit():
    sets = {}
    groups = {}
    for split in SPLITS:
        data = inventory(split)
        unique = [r for r in data if r["unique"]]
        counts = Counter(r["profile"] for r in unique)
        if tuple(counts[k] for k in PROFILES) != EXPECTED[split]:
            raise ValueError(f"Unexpected {split} size {counts}")
        sets[split] = {r["fingerprint"] for r in data}
        groups[split] = {
            "records": len(data),
            "distinct": len(unique),
            "by_profile": counts,
            "by_part": Counter(r["kind"] for r in unique),
            "sessions": Counter(r["session"] for r in unique),
            "duplicates": [(r["id"], r["profile"], r["first"]) for r in data if not r["unique"]],
            "manifest": sha256(compact(data).encode()).hexdigest(),
        }
    if sum(map(len, sets.values())) != len(set.union(*sets.values())):
        raise ValueError("A geometry fingerprint occurs in more than one split")
    return {
        "version": VERSION,
        "splits": SPLITS,
        "groups": groups,
        "contact_overlap": 0,
        "resolution_m": 1.0e-6,
        "surfaces": {s: {k: digest(surface_path(k, s)) for k in ("leg", "top")} for s in SURFACES},
        "holdout": "S1 session previously reported for unadapted models. Same part CADs.",
        "excludes": "S2 hinge",
        "train_task": TASK,
    }


def inputs(r, surface):
    if r["session"] not in SPLITS[r["split"]]:
        raise ValueError("Invalid split membership")
    key = r["session"] + ".npz", r["row"]
    obs = observation(DATA, key, surface_path=surface_path(r["kind"], surface))
    m = obs["meta"]
    if (
        m["object_uid"] != r["part"]
        or m["frame"] != r["keyframe"]
        or m["object_id"] != PARTS[r["kind"]]
        or m["signature"] != r["source"]
        or obs["slot"].tolist() != r["slots"]
    ):
        raise ValueError("Packed demonstration mismatch")
    return obs


def query(r, surface):
    return condition(inputs(r, surface), TASK, r["profile"])


def train_key(r):
    return r["id"], r["profile"]


def training_index():
    return {train_key(r): r for r in rows("train")}


def training_config():
    idx = training_index()
    return {
        "version": VERSION,
        "teacher": LABEL_VERSION,
        "task": TASK,
        "train_sha": sha256(compact(list(idx.values())).encode()).hexdigest(),
        "sessions": list(SPLITS["train"]),
        "seed": SEED,
        "partitions": 8,
        "trials": TRIALS,
        "radii_mm": list(RADII),
        "surfaces": {s: {k: digest(surface_path(k, s)) for k in ("leg", "top")} for s in SURFACES},
    }


def training_job(job):
    # Fail closed even if a caller relabels a held record as a training example.
    r, surface = job
    if (
        r["split"] != "train"
        or r["session"] not in SPLITS["train"]
        or not r["unique"]
        or not r["id"].startswith(r["session"] + "_")
    ):
        raise ValueError("Only unique training observations can receive targets")
    from contactnet.region_teacher import distances, euclidean, explore

    q = query(r, surface)
    base = label(q, TASK, 8, TRIALS, SEED)
    mm = euclidean(q)
    memo = {}
    extra = Counter()
    feasible = 0
    for g in base["candidates"]:
        d = distances(mm, g["part"], r["profile"])
        feasible += any(t["feasible"] for t in g["tuples"])
        # Two independent local searches. Keep useful positives from both,
        # never deleting the original candidates or duplicating a tuple.
        extra_labels = []
        for radius in RADII:
            item, _why = explore(q, TASK, g, d, radius, memo)
            if item and not any(t["anchors"] == item["anchors"] for t in extra_labels):
                extra_labels.append(
                    {
                        "anchors": item["anchors"],
                        "rho": item["rho"],
                        "feasible": True,
                        "local_mm": radius,
                    }
                )
                extra[str(radius)] += 1
        g["tuples"].extend(extra_labels)
    return {
        "id": r["id"],
        "profile": r["profile"],
        "surface": surface,
        "meta": base["meta"],
        "candidates": base["candidates"],
        "extra": extra,
        "feasible_groups": feasible,
    }


def check_target(r, rec, replay=False):
    if r["split"] != "train" or r["session"] not in SPLITS["train"] or not r["unique"]:
        raise ValueError("Unexpected label outside training")
    if (rec["id"], rec["profile"]) != train_key(r):
        raise ValueError("Profile changed")
    q = query(r, rec["surface"])
    cand = rec["candidates"]
    if q["meta"] != rec["meta"] or proposals(q, 8, SEED) != [g["part"] for g in cand]:
        raise ValueError("Stale labels or leaking partition")
    for g in cand:
        seen = set()
        for t in g["tuples"]:
            key = tuple(t["anchors"])
            if (
                len(key) != len(r["profile"])
                or len(set(key)) != len(key)
                or not key
                or min(key) < 0
                or max(key) >= len(q["surf"]["xyz"])
                or key in seen
            ):
                raise ValueError("Invalid anchors")
            seen.add(key)
            if (t["rho"] is not None) != t["feasible"] or (
                t["feasible"] and (not np.isfinite(t["rho"]) or t["rho"] < 0)
            ):
                raise ValueError("Invalid physical score")
            if replay:
                value = score(q, key, TASK, g["part"])
                if (value is None) != (not t["feasible"]) or (
                    t["feasible"] and abs(value - t["rho"]) > 1.0e-7
                ):
                    raise ValueError("Incorrect LP")
                if "local_mm" in t:
                    slots = np.asarray(g["part"])[q["slot"]]
                    for i, idx in enumerate(key):
                        near = np.linalg.norm(
                            q["x"][slots == i] - q["surf"]["points"][idx, :3], axis=1
                        )
                        if near.min() * float(q["surf"]["radius"]) * 1000 > t["local_mm"] + 1.0e-4:
                            raise ValueError("Outside target region")
    return q, cand


def checked_training(path):
    idx = training_index()
    expected = {(s, *k) for s in SURFACES for k in idx}
    hdr = training_config()
    with path.open() as f:
        if json.loads(next(f)) != hdr:
            raise ValueError("Teacher version changed")
        for a in map(json.loads, f):
            k = a["id"], a["profile"]
            expected.remove((a["surface"], *k))
            yield idx[k], a
    if expected:
        raise ValueError("Missing training queries")


def replay_one(job):
    r, a = job
    _, groups = check_target(r, a, True)
    return sum(len(g["tuples"]) for g in groups)


def ordered_map(fn, items, workers, chunksize=1):
    """Use the calling process directly when one worker is requested."""
    if workers < 1:
        raise ValueError("At least one worker is required")
    if workers == 1:
        yield from map(fn, items)
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            yield from pool.imap(fn, items, chunksize=chunksize)


def generate(workers, verify):
    validate(TASK)
    OUT.mkdir(exist_ok=True, parents=True)
    save_json(OUT / "sessions.json", split_audit())
    path = OUT / "targets.jsonl"
    start = time.monotonic()
    if not path.exists():
        jobs = [(r, s) for r in rows("train") for s in SURFACES]
        tmp = path.with_suffix(".partial")
        hdr = training_config()
        if tmp.is_file():
            records = tmp.read_bytes()
            if not records.endswith(b"\n"):
                records = records[: records.rfind(b"\n") + 1]
                tmp.write_bytes(records)
            with tmp.open() as f:
                if json.loads(next(f)) != hdr:
                    raise ValueError("Mismatched partial labels")
                for a in map(json.loads, f):
                    r, s = jobs.pop(0)
                    if a["surface"] != s:
                        raise ValueError("Wrong surface in partial labels")
                    check_target(r, a)
        else:
            tmp.write_text(compact(hdr) + "\n")
        print("remaining", len(jobs), flush=True)
        with tmp.open("a") as f:
            for i, a in enumerate(ordered_map(training_job, jobs, workers), 1):
                f.write(compact(a) + "\n")
                f.flush()
                if i == 1 or i % 25 == 0:
                    print("target", i, len(jobs), round(time.monotonic() - start, 2), flush=True)
        tmp.replace(path)
    counts = {s: Counter() for s in SURFACES}
    for r, a in checked_training(path):
        c = counts[a["surface"]]
        c.update(
            n=1,
            groups=len(a["candidates"]),
            n_supported=int(a["feasible_groups"] > 0),
            feasible_groups=a["feasible_groups"],
            **a["extra"],
        )
        c["labels"] += sum(len(g["tuples"]) for g in a["candidates"])
    total = 0
    if verify:
        for j, n in enumerate(ordered_map(replay_one, checked_training(path), workers), 1):
            total += n
            if j % 75 == 0:
                print("replay", j, total, flush=True)
        if total != sum(d["labels"] for d in counts.values()):
            raise ValueError("Incomplete replay")
    summary = {
        "source": training_config(),
        "sha256": digest(path),
        "surfaces": counts,
        "replayed": total,
    }
    if verify or not (OUT / "targets.json").exists():
        save_json(OUT / "targets.json", summary)
    print(counts, "LP replay", total, "seconds", round(time.monotonic() - start, 1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    if a.audit:
        m = split_audit()
        save_json(OUT / "sessions.json", m)
        print(m["groups"])
        for split in SPLITS:
            for r in rows(split):
                for s in SURFACES:
                    inputs(r, s)
        print("ok")
    else:
        generate(a.workers, a.verify)


if __name__ == "__main__":
    main()
