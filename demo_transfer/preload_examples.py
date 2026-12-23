"""Rerun the three chosen comparisons and verify exact trajectories."""

import json
from .common import RUN, digest, save_json
from .condex_tables import read
from .preload_testbed import ROOT, integrate, load_inputs
from .preload_report import load
from .mj_replay import replay

NAME = "paired_frozen"
LOC = ROOT / NAME
MOV = RUN / "mujoco/preload"
METHODS = ("original_lp", "prn_stats_lp")
STAGES = ("base", "five", "balanced")
EXAMPLES = (
    ("261209_S1A2_K12_leg3", "PPPP"),
    ("261209_S1A2_K04_leg4", "PPP"),
    ("261209_S1A2_K04_leg4", "PPPP"),
)


def path(key, m, p):
    return MOV / (key[0].split("_")[-2] + "_" + key[1]) / m / p


def capture():
    sig, rows = load_inputs(NAME)
    results, checksum = load(NAME, "px_5N_500us")
    info = json.loads((LOC / "bias.json").read_text())
    plans = {(r["id"], r["profile"], r["method"]): r for r in read(LOC / "bias.jsonl", info)}
    proof = []
    for key in EXAMPLES:
        for m in METHODS:
            for p in STAGES:
                k = (*key, m)
                where = path(key, m, p)
                z = integrate(rows[key], m, plans[k], p, 5.0, "px", 0.0005, where)
                if any(results[k][p][v] != z[v] for v in z):
                    raise ValueError("Unexpected reproduction")
                validation = replay(where)
                if not validation["close"]:
                    raise ValueError("Solver replay changed")
                save_json(where / "recheck.json", validation)
                proof.append(
                    dict(
                        path=str(where.relative_to(MOV)),
                        sha256=digest(where / "trace.npz"),
                        strict=z["strict"],
                        error=validation["max_qpos_difference"],
                        distance_mm=z["max_distance_mm"],
                    )
                )
                print(proof[-1]["path"], z["strict"], proof[-1]["error"], flush=True)
    save_json(ROOT / "examples.json", dict(inputs=sig, master=checksum, records=proof))


if __name__ == "__main__":
    capture()
