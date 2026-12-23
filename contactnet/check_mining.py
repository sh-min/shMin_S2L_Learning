"""Check row identity, quota, labels and search coverage after offline enrichment."""

import argparse
from collections import defaultdict, Counter
from itertools import zip_longest
from pathlib import Path
import json
import math

from .data import observation, key as scene_key
from .teacher import condition, score

ROOT = Path(__file__).resolve().parents[1]


def check(source, target, root, stride):
    result = defaultdict(Counter)
    with (target / "val.jsonl").open("rb") as after, (source / "val.jsonl").open("rb") as before:
        new_header = json.loads(next(after))
        header = json.loads(next(before))
        if any(a != b for a, b in zip_longest(before, after)):
            raise ValueError("Validation rows changed")
    with (target / "train.jsonl").open() as tf, (source / "train.jsonl").open() as sf:
        if json.loads(next(tf)) != new_header or json.loads(next(sf)) != header:
            raise ValueError("Header mismatch")
        policy = new_header.pop("train_enrichment")
        quota = policy["per_partition"]
        expected = "local_force" if policy.get("kind") == "local_force_v1" else "policy"
        if new_header != header:
            raise ValueError("Unexpected configuration changes")
        for i, (s, t) in enumerate(zip_longest(sf, tf)):
            a, b = json.loads(s), json.loads(t)
            baseline, augmented = a.pop("candidates"), b.pop("candidates")
            if a != b:
                raise ValueError("Observation changed")
            c = result[a["profile"]]
            c["queries"] += 1
            if i % stride == 0:
                q = condition(observation(root, scene_key(a["meta"])), header["task"], a["profile"])
                if q["meta"] != a["meta"]:
                    raise ValueError("Source observation changed")
            for kind, groups in [("original", baseline), ("augmented", augmented)]:
                valid = [u["rho"] for g in groups for u in g["tuples"] if u["feasible"]]
                c[kind + "_support"] += bool(valid)
                c[kind + "_best_sum"] += max(valid, default=0.0)
                c[kind + "_feasible"] += len(valid)
                c[kind + "_count"] += sum(len(g["tuples"]) for g in groups)
            for old, new in zip(baseline, augmented, strict=True):
                n = len(old["tuples"])
                if old["part"] != new["part"] or old["tuples"] != new["tuples"][:n]:
                    raise ValueError("Original labels not preserved")
                seen = {tuple(sorted(t["anchors"])) for t in old["tuples"]}
                extra = new["tuples"][n:]
                if len(extra) > quota:
                    raise ValueError("Addition quota exceeded")
                for item in extra:
                    key = tuple(sorted(item["anchors"]))
                    v = item["rho"]
                    if (
                        item["source"] != expected
                        or key in seen
                        or len(set(key)) != len(a["profile"])
                        or item["feasible"] != (v is not None)
                        or v is not None
                        and not (math.isfinite(v) and v >= 0)
                    ):
                        raise ValueError("Invalid policy tuple")
                    seen.add(key)
                if i % stride == 0 and extra:
                    for label in extra:
                        if score(q, label["anchors"], header["task"], new["part"]) != label["rho"]:
                            raise ValueError("Stored margin mismatch")
                    c["rechecked"] += len(extra)
    for c in result.values():
        for prefix in ("original", "augmented"):
            c[prefix + "_mean_best"] = c.pop(prefix + "_best_sum") / c["queries"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "processed/hot3d")
    p.add_argument("--stride", type=int, default=281)
    args = p.parse_args()
    print(json.dumps(check(args.source, args.target, args.data, args.stride), indent=2))
