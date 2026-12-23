"""Join candidate records by observation and independently verify 2F-85 result files."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .data import observation, key
from .pinch import PROFILE, ROOT, registry, attach, query, task_for, export_grasp
from .pinch_teacher import check_split
from .teacher import score


def check(folder, split, stride):
    summary = json.loads((folder / "summary.json").read_text())
    if summary.get("catalog", "standard") != PROFILE:
        raise ValueError("Use the generation catalog to verify poses")
    expected = {}
    counts = Counter()
    totals = Counter()
    for d in ("hot3d", "arctic"):
        if d + "/all" not in summary["stats"]:
            continue
        hd, records = registry(d, split)
        for k, r in records.items():
            for p in ("GPP", "GPPP"):
                expected[d, k, p] = (hd, r)
    names = {}
    with (folder / "metrics.jsonl").open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            d, p, m = row["dataset"], row["profile"], row["meta"]
            idx = (d, key(m), p)
            hd, r = expected.pop(idx)
            check_split(m, hd)
            available = any(r["poses"])
            counts[d + "_queries"] += 1
            counts[d + "_available"] += int(available)
            if i % stride == 0:
                obs = observation(ROOT / "processed" / d, key(m))
                if obs["meta"] != m or not np.allclose(obs["pose"], row["T_world_from_object"]):
                    raise ValueError("Scene mismatch")
                pair = attach(obs, hd, r)
                if available:
                    q = query(obs, task_for(d), p, pair)
            if names.setdefault(d, set(row["out"])) != set(row["out"]):
                raise ValueError("Inconsistent methods")
            checked = set()
            for method, out in row["out"].items():
                if not 0 <= out["cost"] <= 8 or bool(out["cost"]) != available:
                    raise ValueError("Incorrect budget")
                for metric in (
                    "top1",
                    "beam",
                    "positive",
                    "support",
                    "unit_box",
                    "within10",
                    "rho10",
                    "cost",
                ):
                    totals[d, method, metric] += out[metric]
                if not available:
                    if any(out[k] for k in ("beam", "support", "within10", "rho10", "selected")):
                        raise ValueError("Missing site scored")
                    continue
                if "selected" not in out:
                    continue
                plans = out["selected"]
                if len(plans) != out["cost"]:
                    raise ValueError("Wrong plan count")
                y = [c["rho"] for c in plans]
                near = [
                    c["rho"] for c in plans if c["rho"] is not None and c["max_distance_mm"] <= 10.0
                ]
                best = max(
                    (j for j, v in enumerate(y) if v is not None), default=None, key=lambda j: y[j]
                )
                if (
                    best != out["best"]
                    or (y[0] or 0.0) != out["top1"]
                    or (y[0] is not None) != out["support1"]
                    or (best is not None) != out["support"]
                    or max((v or 0.0) for v in y) != out["beam"]
                    or max(near, default=0.0) != out["rho10"]
                    or bool(near) != out["within10"]
                    or (out["beam"] >= 1.0) != out["unit_box"]
                    or (out["beam"] > 0.0) != out["positive"]
                ):
                    raise ValueError("Scores differ")
                win = plans[best or 0]
                if out["dbest"] != win["distance_mm"] or out["maxmm"] != win["max_distance_mm"]:
                    raise ValueError("Distance summary changed")
                counts["shortlists"] += 1
                if i % stride:
                    continue
                if export_grasp(q, win["anchors"][0]) != out["gripper"]:
                    raise ValueError("Native pose mismatch")
                if not np.allclose(q["surf"]["xyz"][win["anchors"][1:]], out["tips_xyz_m"]):
                    raise ValueError("Tip mismatch")
                low = method.startswith("low_") or method in ("matched", "adapted_10")
                task = task_for(d, low)
                for c in plans:
                    token = low, tuple(c["part"]), tuple(c["anchors"]), c["rho"]
                    if token in checked:
                        continue
                    checked.add(token)
                    v = score(q, c["anchors"], task, c["part"])
                    if v != c["rho"]:
                        raise ValueError("Different LP value")
                    counts["verified"] += 1
    if expected:
        raise ValueError("References left over")
    for (d, m, k), v in totals.items():
        value = summary["stats"][d + "/all"][m]["combined"][k]
        if not np.isclose(v / counts[d + "_queries"], value, atol=1.0e-9, rtol=0.0):
            raise ValueError("Different aggregate")
    print(folder, dict(counts), flush=True)
    (folder / "checks.json").write_text(json.dumps(dict(stride=stride, checks=counts), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--stride", type=int, default=131)
    a = p.parse_args()
    for folder in a.folders:
        check(folder, a.split, a.stride)
