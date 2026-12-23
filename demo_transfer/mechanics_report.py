"""Combine supplemental variants with the original 24-epoch matched runs."""

import argparse
from collections import defaultdict
from .conditional_report import inspect, read_predictions, group_stats, pairs, physics, FOLDER
from .common import save_json
from .tables import write_csv

NAMES = ("original", "focused", "ahead", "closure", "preview", "axis")
SEEDS = (3, 17, 37)


def check_settings():
    source = {}
    settings = []
    for seed in SEEDS:
        for suffix in ("e24", "mechanics"):
            run = f"seed{seed}_{suffix}"
            cfg = inspect(run)
            opts = cfg["settings"]
            if (
                opts["seed"] != seed
                or opts["epochs"] != 24
                or set(opts["params"]) != set(NAMES[:3] if suffix == "e24" else NAMES[3:])
            ):
                raise ValueError("Missing models or inconsistent budget")
            settings.append(
                {k: v for k, v in opts.items() if k not in ("params", "seed", "run", "family")}
            )
            source[run] = cfg
    if any(z != settings[0] for z in settings):
        raise ValueError("Not a matched comparison")
    return source, settings[0]


def summarize(dynamic):
    sources, cfg = check_settings()
    out = FOLDER / "mechanics"
    out.mkdir(exist_ok=True)
    summary = []
    changes = []
    provenance = dict(
        settings=cfg, checkpoints={k: v["selected"] for k, v in sources.items()}, data={}
    )
    for ds in ("val", "fixed", "clear") + (("dynamic",) if dynamic else ()):
        tables = defaultdict(dict)
        groups = {}
        provenance["data"][ds] = {}
        for run, z in sources.items():
            if ds == "dynamic":
                src = provenance["data"]["clear"][run]
                rows = physics(run, src)
                for values in rows.values():
                    for key, r in values.items():
                        group = (None, key[0], r.pop("kind"))
                        if groups.setdefault(key, group) != group:
                            raise ValueError("Dynamic input change")
            else:
                rows, src = read_predictions(run, ds, z, groups)
            provenance["data"][ds][run] = src
            for pair, values in rows.items():
                seed = z["settings"]["seed"]
                if seed in tables[pair]:
                    raise ValueError("Duplicate checkpoint")
                tables[pair][seed] = values
        if set(tables) != {(m, p) for m in NAMES for p in ("greedy", "beam")} or any(
            set(v) != set(SEEDS) for v in tables.values()
        ):
            raise ValueError("Incomplete paired results")
        methods = {pair: {f"seed{s}": values[s] for s in SEEDS} for pair, values in tables.items()}
        for a in group_stats(ds, methods, groups):
            if a["profile"] == a["kind"] == "all" and a["run"] == "mean" and a["policy"] == "beam":
                keys = (
                    ("rho", "strict", "near_strict")
                    if ds == "dynamic"
                    else ("rho", "feasible", "near", "max_mm")
                )
                print(ds, a["method"], *(round(a[k], 4) for k in keys), flush=True)
            if ds == "dynamic":
                continue
            summary.append(a)
        effects = []
        for m, other in (
            ("closure", ("focused",)),
            ("preview", ("focused", "closure")),
            ("ahead", ("original", "focused", "closure", "preview")),
            ("axis", ("original", "focused", "ahead")),
        ):
            effects.extend(pairs(ds, methods, groups, m, other))
        if ds == "dynamic":
            write_csv(out / "dynamic.csv", group_stats(ds, methods, groups))
            write_csv(out / "dynamic-deltas.csv", effects)
        else:
            changes.extend(effects)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "deltas.csv", changes)
    save_json(out / "audit.json", provenance)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dynamic", action="store_true")
    summarize(p.parse_args().dynamic)
