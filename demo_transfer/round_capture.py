"""Exact replay and provenance for a four-way, +Y, 5 N force comparison."""

import json

import numpy as np

from .common import RUN, digest, save_json
from .condex_tables import read
from .mj_replay import replay
from .preload_report import load
from .preload_testbed import ROOT as PRE
from .preload_testbed import integrate, load_inputs

PROFILES = (
    ("free", "original_lp"),
    ("axes", "one_axis_metric_lp"),
    ("regional", "one_region10_lp"),
    ("regional", "one_region30_lp"),
)
TITLES = ("ConDexScale 원본", "기존 파이프라인", "개선 파이프라인 (10 mm)", "개선 파이프라인 (30 mm)")
# Two improvements, a partial loss, and a counterexample are purposely shown.
CLIPS = (
    ("K04_leg4", "PPPP", "0111"),
    ("K05_leg4", "PPPP", "0010"),
    ("K07_leg4", "PPP", "0110"),
    ("K11_leg3", "PPPP", "1000"),
)
OUT = RUN / "mujoco/round_models"
KEY = "py_5N_500us"


def capture():
    proof = []
    for i, (src, method) in enumerate(PROFILES):
        source, records = load_inputs(src)
        trials, base = load(src, KEY)
        info = json.loads((PRE / src / "bias.json").read_text())
        plans = {(r["id"], r["profile"], r["method"]): r for r in read(PRE / src / "bias.jsonl", info)}
        for case, profile, pattern in CLIPS:
            tag = "261209_S1A2_" + case
            key = (tag, profile, method)
            folder = OUT / case / method
            v = integrate(records[tag, profile], method, plans[key], "five", 5.0, "py", 0.0005, folder)
            origin = trials[key]["five"]
            if any(origin[k] != v[k] for k in v) or bool(v["strict"]) != (pattern[i] == "1"):
                raise ValueError("Replayed trajectory differs from evaluated trial")
            check = replay(folder)
            if not check["close"]:
                raise ValueError("Independent control replay failed")
            save_json(folder / "recheck.json", check)
            report = json.loads((folder / "result.json").read_text())
            if report["axis"] != [0, 1, 0] or report["object_driven"] or report["robot_arms"]:
                raise ValueError("Unexpected controller")
            with np.load(folder / "trace.npz") as t:
                pose = t["qpos"][0, :7].tolist()
            b = dict(
                case=case,
                profile=profile,
                name=TITLES[i],
                id=method,
                source=source,
                trial=base,
                verdict=v,
                pose=pose,
                trace=digest(folder / "trace.npz"),
                control=digest(folder / "scene.xml"),
                replay_error_mm=check["max_com_difference_mm"],
            )
            proof.append(b)
            print(case, method, v["strict"], v["max_distance_mm"], b["replay_error_mm"], flush=True)
    for case, _, _ in CLIPS:
        poses = [r["pose"] for r in proof if r["case"] == case]
        if len(poses) != 4:
            raise ValueError("Incomplete comparison")
        for p in poses[1:]:
            np.testing.assert_allclose(poses[0], p, rtol=0, atol=1.0e-11)
    save_json(
        OUT / "manifest.json",
        dict(
            cases=proof,
            axis="py",
            force=5.0,
            controller="five",
            seed=3,
            selection="Selected both gains and losses, not a frequency sample.",
        ),
    )


if __name__ == "__main__":
    capture()
