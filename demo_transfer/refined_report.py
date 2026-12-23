"""Pair the two supervised target sets with identical decoder and seed budgets."""

import argparse
from collections import defaultdict
from .common import save_json, digest
from .conditional_report import inspect, read_predictions, group_stats, pairs, physics, FOLDER
from .mechanics_report import SEEDS, check_settings
from .tables import write_csv

MODELS = ("original", "ahead", "axis")


def sources():
    history, ref = check_settings()
    runs = {}
    for seed in SEEDS:
        for suffix in ("e24", "mechanics", "refined"):
            name = f"seed{seed}_{suffix}"
            cfg = inspect(name) if suffix == "refined" else history[name]
            opts = cfg["settings"]
            if suffix == "refined":
                if (
                    opts["family"] != "matched"
                    or not opts["refined"]
                    or list(opts["params"]) != list(MODELS)
                    or opts["seed"] != seed
                    or any(opts[k] != v for k, v in ref.items())
                ):
                    raise ValueError("Different setup")
                for m, n in opts["params"].items():
                    control = history[f"seed{seed}_" + ("mechanics" if m == "axis" else "e24")]
                    if control["settings"]["params"][m] != n:
                        raise ValueError("Parameters changed")
            runs[name] = cfg
    return runs


def summarize(dynamic):
    out = FOLDER / "refined/results"
    out.mkdir(parents=True, exist_ok=True)
    configs = sources()
    audit = dict(
        targets=digest(FOLDER / "refined/targets.jsonl"),
        checkpoints={k: v["selected"] for k, v in configs.items()},
        data={},
    )
    summary = []
    effects = []
    for ds in ["val", "fixed", "clear"] + (["dynamic"] if dynamic else []):
        tables = defaultdict(dict)
        groups = {}
        srcs = audit["data"][ds] = {}
        for run, cfg in configs.items():
            if ds == "dynamic":
                src = audit["data"]["clear"][run]
                rows = physics(run, src)
                for values in rows.values():
                    for key, r in values.items():
                        group = (None, key[0], r.pop("kind"))
                        if groups.setdefault(key, group) != group:
                            raise ValueError("Different scene")
            else:
                rows, src = read_predictions(run, ds, cfg, groups)
            srcs[run] = src
            for (name, policy), block in rows.items():
                if name not in MODELS:
                    continue
                label = name + ("_refined" if run.endswith("_refined") else "")
                seed = "seed" + str(cfg["settings"]["seed"])
                if seed in tables[label, policy]:
                    raise ValueError("Repeated model")
                tables[label, policy][seed] = block
        expected = {
            (m + s, p) for m in MODELS for s in ("", "_refined") for p in ("greedy", "beam")
        }
        if set(tables) != expected or any(
            list(t) != ["seed" + str(s) for s in SEEDS] for t in tables.values()
        ):
            raise ValueError("Incomplete paired analysis")
        stats = group_stats(ds, tables, groups)
        for a in stats:
            if a["profile"] == a["kind"] == "all" and a["run"] == "mean" and a["policy"] == "beam":
                measures = (
                    ("rho", "strict", "near_strict")
                    if ds == "dynamic"
                    else ("rho", "feasible", "near", "max_mm")
                )
                print(ds, a["method"], *(round(a[k], 4) for k in measures), flush=True)
        diffs = []
        for m in MODELS:
            diffs += pairs(ds, tables, groups, m + "_refined", [m])
        diffs += pairs(
            ds, tables, groups, "axis_refined", ["original_refined", "ahead_refined", "original"]
        )
        diffs += pairs(ds, tables, groups, "ahead_refined", ["original_refined"])
        if ds == "dynamic":
            write_csv(out / "dynamic.csv", stats)
            write_csv(out / "dynamic-deltas.csv", diffs)
        else:
            summary += stats
            effects += diffs
    write_csv(out / "summary.csv", summary)
    write_csv(out / "deltas.csv", effects)
    audit["outputs"] = {
        p.name: digest(p) for p in out.glob("*.csv") if dynamic or not p.name.startswith("dynamic")
    }
    save_json(out / "audit.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dynamic", action="store_true")
    summarize(p.parse_args().dynamic)
