"""Compare moment-based necessary conditions with independent training LP outcomes."""

import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch

from .data import observation
from .pinch import ROOT, registry, attach, query, task_for
from .pinch_axis import AxisSupport
from .pinch_quality import file_info
from .pinch_teacher import RUN, check_split


@torch.no_grad()
def check(data, folder):
    path = folder / f"{data}_train.jsonl"
    info = file_info(data, "train", path)
    task = task_for(data)
    if "joint" in task and task["joint"]["friction_nm"] != 0:
        raise ValueError("This check assumes a passive, frictionless hinge")
    hd, records = registry(data, "train")
    stats = Counter()
    worst = 0.0
    with path.open() as f:
        next(f)
        for i, (k, record) in enumerate(records.items()):
            obs = observation(ROOT / "processed" / data, k)
            check_split(obs["meta"], hd)
            pair = attach(obs, hd, record)
            items = []
            for profile in task["mixed_profiles"]:
                row = json.loads(next(f))
                if row["meta"] != obs["meta"] or row["profile"] != profile:
                    raise ValueError("Unexpected query")
                items.append((profile, [t for g in row["candidates"] for t in g["tuples"]]))
            if pair is None:
                if any(v for _, v in items):
                    raise ValueError("Invalid pose")
                continue
            surf = obs["surf"]
            q = query(obs, task, items[0][0], pair)
            first = torch.as_tensor(pair["anchor"], dtype=torch.long)
            x, n = torch.as_tensor(surf["points"], dtype=torch.float32).split(3, dim=-1)
            buddy = x.new_tensor((pair["xyz"][:, 1] - surf["origin"]) / surf["radius"])
            axes = AxisSupport(q, x, n, first, buddy)
            for profile, candidates in items:
                rows = torch.tensor([q["sites"][v["anchors"][0]] for v in candidates])
                tips = torch.tensor([v["anchors"][1:] for v in candidates])
                bounds = axes.upper(rows, tips).numpy().astype(float)
                if np.isnan(bounds).any():
                    raise ValueError("Undefined bound")
                stats["tuples"] += len(candidates)
                stats["zero_bound"] += int((bounds < 1.0e-6).sum())
                for field in ("rho", "matched_rho"):
                    y = np.array([v[field] if v[field] is not None else -1.0 for v in candidates])
                    diff = y - bounds
                    if (diff > 5.0e-4).any():
                        raise ValueError((data, k, profile, field, float(diff.max())))
                    worst = max(worst, float(diff.max()))
                    stats[field + "_positive"] += int((y > 1.0e-6).sum())
                    stats[field + "_tight10"] += int(((y > 1.0e-6) & (bounds <= 1.1 * y)).sum())
            if i % 500 == 0:
                print(data, i, stats["tuples"], flush=True)
        if next(f, None) is not None:
            raise ValueError("Extra rows")
    print(data, stats, worst, flush=True)
    return dict(source=info["sha256"], counts=dict(stats), max_excess=worst, tolerance=5.0e-4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, default=RUN / "enriched")
    p.add_argument("--out", type=Path, default=RUN / "enriched/axis_check.json")
    a = p.parse_args()
    result = {d: check(d, a.labels) for d in ("hot3d", "arctic")}
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
