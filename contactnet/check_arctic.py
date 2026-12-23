"""Check every ARCTIC training label's split and link masks, and rescore an LP sample."""

import argparse
from collections import defaultdict, Counter
from pathlib import Path
import json
import numpy as np

from .data import observation, key, clip
from .teacher import score, condition, validate, proposals, rho

ROOT = Path(__file__).resolve().parents[1]


def audit(data, labels, stride=47):
    totals = defaultdict(Counter)
    sets = {}
    for split in ("train", "val"):
        identities = set()
        seq = set()
        with (labels / (split + ".jsonl")).open() as stream:
            cfg = json.loads(next(stream))
            validate(cfg["task"])
            if cfg.get("dataset") != "arctic_p1" or cfg["split"] != dict(
                val_people=["s05"], val_objects=[]
            ):
                raise ValueError("ARCTIC P1 required")
            for idx, line in enumerate(stream):
                record = json.loads(line)
                meta = record["meta"]
                mode = meta["scene"]
                pr = record["profile"]
                n = totals[(split, mode, pr)]
                identifier = meta["sequence"], meta["frame"], pr
                if identifier in identities:
                    raise ValueError("Duplicate scene/profile")
                identities.add(identifier)
                seq.add(meta["sequence"])
                if (
                    (meta["participant"] == "s05") != (split == "val")
                    or meta["participant"] == "s03"
                    or meta["split"] != split
                ):
                    raise ValueError("Participant leakage")
                d = clip(data / meta["clip"])
                r = meta["row"]
                mask = (
                    d["active_mask"][r : r + 2].reshape(-1) if mode == "hinge" else d["active_mask"][r]
                )
                if mode == "hinge" and (r % 2 or not mask.reshape(2, 12).any(1).all()):
                    raise ValueError("Missing or incorrectly ordered link")
                if mode == "single_link" and d["active_mask"][r ^ 1].any():
                    raise ValueError("Other link contacted")
                bound = 4096 if mode == "hinge" else 2048
                best = -1.0
                n["queries"] += 1
                groups = record["candidates"]
                for g in groups:
                    p = np.array(g["part"])
                    if not np.array_equal(p >= 0, mask) or set(p[mask]) != set(range(len(pr))):
                        raise ValueError("Invalid slot partition")
                    link = [set(np.flatnonzero(p == j) // 12) for j in range(len(pr))]
                    if any(len(l) != 1 for l in link):
                        raise ValueError("Group spans links")
                    n["partitions"] += 1
                    for t in g["tuples"]:
                        ids = t["anchors"]
                        if (
                            len(set(ids)) != len(pr)
                            or len(ids) != len(pr)
                            or min(ids) < 0
                            or max(ids) >= bound
                            or any(a // 2048 not in link[j] for j, a in enumerate(ids))
                        ):
                            raise ValueError("Anchor crossed a link")
                        val = t["rho"]
                        if (
                            (val is not None) != t["feasible"]
                            or val is not None
                            and not (np.isfinite(val) and val >= 0)
                        ):
                            raise ValueError("Invalid feasibility label")
                        n["tuples"] += 1
                        if val is not None:
                            n["feasible"] += 1
                            n["zero"] += int(val == 0)
                            best = max(val, best)
                n["supported"] += int(best >= 0)
                n["sum_best"] += max(0.0, best)
                if idx % stride == 0:
                    obs = observation(data, key(meta))
                    if obs["meta"] != meta:
                        raise ValueError("Source signature mismatch")
                    q = condition(obs, cfg["task"], pr)
                    if proposals(q, cfg["partitions"], cfg["seed"]) != [g["part"] for g in groups]:
                        raise ValueError("Non-reproducible proposals")
                    for g in groups:
                        t = g["tuples"][-1]
                        value = score(q, t["anchors"], cfg["task"], g["part"])
                        if value != t["rho"]:
                            raise ValueError("Non-reproducible margin")
                        n["rechecked"] += 1
                        if mode == "hinge":
                            ids = t["anchors"]
                            naive = rho(
                                q["surf"]["xyz"][ids],
                                q["surf"]["normal"][ids],
                                pr,
                                [None] * len(ids),
                                cfg["task"],
                            )
                            if value is not None and (naive is None or value > naive + 1.0e-5):
                                raise ValueError("Joint should not expand the feasible set")
                            n["rigid_only"] += int(naive is not None and value is None)
        sets[split] = seq
    if sets["train"] & sets["val"]:
        raise ValueError("Sequence leakage")
    return {
        "sequences": {s: len(v) for s, v in sets.items()},
        "stats": {
            "/".join(k): dict(v, mean_best=v["sum_best"] / v["queries"])
            for k, v in sorted(totals.items())
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "processed/arctic")
    p.add_argument("--labels", type=Path, default=ROOT / "runs/arctic_study/labels")
    args = p.parse_args()
    print(json.dumps(audit(args.data, args.labels), indent=2))
