"""Compare the starting model and S1 adaptations on validation only, per HOT3D radius."""

import csv
import json
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parents[1] / "runs/demo_middle/s1_finetune"
DEST = BASE / "revised"
SEEDS = (3, 17, 37)
CELL = ("fixed_PPP", "fixed_PPPP", "clear_PPP", "clear_PPPP")
METHODS = ("before", "rho", "mined", "margin")
PENALTIES = {"rho": 2.0, "mined": 2.0, "margin": 0.4}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_score(record):
    v = record["validation"]
    if set(v["cells"]) != set(CELL):
        raise ValueError("Wrong validation cells")
    values = [v["cells"][field]["rho"] for field in CELL]
    if not all(isfinite(x) and x >= 0 for x in values):
        raise ValueError("Invalid validation scores")
    if not all(isclose(fmean(values), x, abs_tol=1e-10) for x in (record["score"], v["mean"]["rho"])):
        raise ValueError("Validation score changed")
    return dict(epoch=record["epoch"], score=record["score"], **dict(zip(CELL, values, strict=True)))


def decision(entries):
    result = {}
    for radius in (10, 30):
        by = {}
        for m in METHODS:
            group = [r for r in entries if r["radius"] == radius and r["method"] == m]
            if sorted(r["seed"] for r in group) != list(SEEDS):
                raise ValueError("Unpaired seeds")
            by[m] = {k: fmean(v[k] for v in group) for k in ("score", *CELL)}
        result[str(radius)] = {
            "selected": max(METHODS, key=lambda name: by[name]["score"]),
            "means": by,
        }
    if len(entries) != 2 * len(METHODS) * len(SEEDS):
        raise ValueError("Unexpected extra rows")
    return result


def scores():
    rows = []
    sha = {}
    for radius in (10, 30):
        for seed in SEEDS:
            source = f"one_region{radius}" + ("" if seed == 3 else f"_s{seed}")
            first = None
            init = None
            for kind, penalty in PENALTIES.items():
                root = BASE if kind == "rho" else DEST
                name = f"{kind}{radius}_s{seed}"
                directory = root / name
                meta = read(directory / "complete.json")
                opt = meta["protocol"]
                if (
                    opt["source"] != source
                    or opt["model"] != name
                    or opt["tuple_penalty"] != penalty
                    or opt["seed"] != seed
                    or opt["epochs"] != 6
                    or opt["validation_conditions"] != 95
                    or opt["training_sessions"] != ["261127_S1A2", "261127_S1B2"]
                    or opt["selection_sessions"] != ["261127_S1C2"]
                    or opt["labels"] != digest(root / "targets.jsonl")
                    or meta["weights"] != digest(directory / "fit.best.pt")
                    or meta["history"] != digest(directory / "history.json")
                ):
                    raise ValueError("Unexpected weights, training data or settings")
                sha[name] = meta["history"]
                comparable = {
                    k: val for k, val in opt.items() if k not in ("labels", "tuple_penalty", "model")
                }
                if first is not None and first != comparable:
                    raise ValueError("Unequal training settings")
                first = comparable
                history = [verify_score(r) for r in read(directory / "history.json")]
                if [r["epoch"] for r in history] != list(range(1, 7)):
                    raise ValueError("Incomplete training")
                best = max(history, key=lambda x: x["score"])
                if (best["epoch"], best["score"]) != (meta["best_epoch"], meta["best"]):
                    raise ValueError("Incorrect epoch selection")
                if kind != "rho":
                    epoch0 = read(directory / "initial.json")
                    entry = verify_score(epoch0)
                    if (
                        epoch0["protocol"] != opt
                        or entry["epoch"]
                        or init is not None
                        and init != entry
                    ):
                        raise ValueError("Inconsistent before scores")
                    if init is None:
                        rows.append(dict(radius=radius, seed=seed, method="before", **entry))
                    init = entry
                    sha[name + "_initial"] = digest(directory / "initial.json")
                rows.append(dict(radius=radius, seed=seed, method=kind, **best))
    return rows, sha


def main():
    rows, sha = scores()
    report = {
        "selection_sessions": ["261127_S1C2"],
        "models": decision(rows),
        "evidence": sha,
        "seeds": list(SEEDS),
    }
    path = DEST / "choice.json"
    if path.exists() and read(path) != report:
        raise ValueError("A decision already exists based on other validation data")
    if not path.exists():
        path.with_suffix(".tmp").write_text(json.dumps(report, indent=2) + "\n")
        path.with_suffix(".tmp").replace(path)
    with (DEST / "validation.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for k, group in report["models"].items():
        print(k, group["selected"], {key: round(v["score"], 5) for key, v in group["means"].items()})


if __name__ == "__main__":
    main()
