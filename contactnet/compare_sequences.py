"""Paired comparisons, resampling complete capture sequences, not individual rows."""

import argparse
import json
from pathlib import Path
import numpy as np

MEASURES = (
    "top1",
    "beam",
    "support1",
    "support",
    "positive",
    "unit_box",
    "within10",
    "rho10",
    "dbest",
    "gdist",
    "maxmm",
    "cost",
)


def read(folder, method, data, exact_profile=True):
    by_id = {}
    with (folder / "metrics.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            m = r["meta"]
            domain = r.get(
                "dataset", "arctic" if m.get("scene") in {"hinge", "single_link"} else "hot3d"
            )
            if domain != data:
                continue
            item = r["out"][method]
            # Older runs did not store positive and unit_box.
            item.setdefault("positive", int(item["beam"] > 0))
            item.setdefault("unit_box", int(item["beam"] >= 1))
            if "rho10" not in item and "selected" in item:
                v = [
                    c["rho"]
                    for c in item["selected"]
                    if c.get("rho") is not None and c["max_distance_mm"] <= 10.0
                ]
                item.update(within10=int(bool(v)), rho10=max(v, default=0.0))
            k = (
                m["clip"],
                m["row"],
                m["object_id"],
                r["profile"] if exact_profile else len(r["profile"]),
            )
            if k in by_id:
                raise ValueError("Duplicate observation")
            by_id[k] = (m, len(r["profile"]), {name: item.get(name) for name in MEASURES})
    if not by_id:
        raise ValueError(f"No {data} observations in {folder}")
    return by_id


def summarize(pairs, repeats, seed):
    # Each draw samples sequences uniformly with replacement and retains
    # all frames and both contact counts. Means are over queries in that draw.
    names, ids = np.unique([r[0]["sequence"] for r in pairs], return_inverse=True)
    rng = np.random.default_rng(seed)
    n = len(names)
    w = rng.multinomial(n, [1 / n] * n, size=repeats).astype(float)
    out = dict(
        n=len(pairs), sequences=n, participants=sorted({r[0]["participant"] for r in pairs}), metrics={}
    )
    for k in MEASURES:
        vals = np.asarray([[r[2][k], r[3][k]] for r in pairs], float)
        both = np.isfinite(vals).all(1)
        if not both.any():
            continue
        v = vals[both]
        delta = v[:, 1] - v[:, 0]
        total = np.bincount(ids[both], weights=delta, minlength=n)
        count = np.bincount(ids[both], minlength=n)
        denom = w @ count
        good = denom > 0
        samples = (w[good] @ total) / denom[good]
        out["metrics"][k] = dict(
            pairs=int(len(v)),
            before=float(v[:, 0].mean()),
            after=float(v[:, 1].mean()),
            delta=float(delta.mean()),
            ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
            wins=int((delta > 1.0e-6).sum()),
            losses=int((delta < -1.0e-6).sum()),
            sequence_mean_delta=float((total[count > 0] / count[count > 0]).mean()),
        )
    return out


def compare(a, b, repeats=10000, seed=2026):
    if a.keys() != b.keys():
        raise ValueError("Frame/profile sets differ")
    pairs = []
    for k, (m, p, u) in a.items():
        m2, p2, v = b[k]
        if m != m2 or p != p2:
            raise ValueError("Mismatched underlying observations")
        pairs.append((m, p, u, v))
    out = {}
    for name in ("all", "hinge", "single_link"):
        relevant = [r for r in pairs if name == "all" or r[0].get("scene") == name]
        for size in (None, 3, 4):
            subset = [r for r in relevant if size is None or r[1] == size]
            if subset:
                out[name + (f"_{size}" if size else "")] = summarize(subset, repeats, seed)
    return out


def run(a):
    left = read(a.before, a.method1, a.data, not a.cross_hardware)
    right = read(a.after, a.method2, a.data, not a.cross_hardware)
    result = compare(left, right, a.repeats, a.seed)
    if a.out:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(
            json.dumps(dict(settings=vars(a), results=result), allow_nan=False, indent=2, default=str)
            + "\n"
        )
    for group, v in result.items():
        d = v["metrics"]["beam"]
        print(
            group,
            v["n"],
            v["sequences"],
            "beam %.4f -> %.4f, delta %.4f [%.4f, %.4f]"
            % (d["before"], d["after"], d["delta"], *d["ci95"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", choices=("hot3d", "arctic"))
    p.add_argument("before", type=Path)
    p.add_argument("method1")
    p.add_argument("after", type=Path)
    p.add_argument("method2")
    p.add_argument(
        "--cross-hardware",
        action="store_true",
        help="Match different hardware by number of representative groups",
    )
    p.add_argument("--repeats", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", type=Path)
    run(p.parse_args())
