"""Predict one registered observation without opening training or validation target labels."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from .data import observation
from .pinch import PROFILE, ROOT, registry, attach, query, task_for, digest, canonical_profile
from .pinch_teacher import RUN, check_split
from .pinch_metrics import summarize_candidates
from .pinch_model import load_mixed
from .pinch_quality import load_scorer
from .pinch_rerank import generate, shortlist
from .pinch_refine import refine
from .teacher import proposals
from .decoding import geometry


def selected_pose(q, metrics):
    if metrics["best"] is None:
        return None
    win = metrics["selected"][metrics["best"]]
    g = metrics["gripper"]
    T = np.asarray(q["pose"])
    tips = np.array(metrics["tips_xyz_m"])
    n = np.array(metrics["tips_normal"])
    slots = np.array(win["part"])
    pair = np.asarray(g["pair_xyz_m"])
    return dict(
        rho=win["rho"],
        anchor_ids=win["anchors"],
        part=win["part"],
        assignment_in_slot_order=canonical_profile(win["part"]),
        slot_ids_by_decoding_group=[
            np.flatnonzero(slots == j).tolist() for j in range(len(tips) + 1)
        ],
        link_ids_by_decoding_group=[x // 2048 for x in win["anchors"]],
        max_distance_mm=win["max_distance_mm"],
        mean_distance_mm=win["distance_mm"],
        within_10mm=win["max_distance_mm"] <= 10.0,
        gripper=dict(
            **g,
            T_world_from_tcp=(T @ np.array(g["T_object_from_tcp"])).tolist(),
            T_world_from_native=(T @ np.array(g["T_object_from_native"])).tolist(),
            world_pair_xyz_m=(pair @ T[:3, :3].T + T[:3, 3]).tolist(),
            world_pair_normal=(np.array(g["pair_normal"]) @ T[:3, :3].T).tolist(),
        ),
        tips=dict(
            xyz_m=tips.tolist(),
            outward_normal=n.tolist(),
            world_xyz_m=(tips @ T[:3, :3].T + T[:3, 3]).tolist(),
            world_outward_normal=(n @ T[:3, :3].T).tolist(),
        ),
    )


@torch.no_grad()
def predict(a):
    torch.manual_seed(3)
    header, registry_rows = registry(a.data, a.split)
    matches = [(k, r) for k, r in registry_rows.items() if k[:2] == (a.clip, a.row)]
    if len(matches) != 1:
        raise ValueError("Supply a registered clip and object-row index")
    key, record = matches[0]
    obs = observation(ROOT / "processed" / a.data, key)
    check_split(obs["meta"], header)
    pair = attach(obs, header, record)
    full = task_for(a.data)
    task = task_for(a.data, a.budget == 10)
    limit = "full" if a.budget == 80 else "low"
    model = None
    if a.generator == "network":
        model, ckpt = load_mixed(a.model, a.device)
        if ckpt["splits"][a.data] != header["people_objects"] or ckpt["tasks"][a.data] != full:
            raise ValueError("Checkpoint trained on a different split or task")
    if a.redecode and (a.budget != 10 or model is None or not model.conditional):
        raise ValueError("Re-decode requires a load-conditional model at the low budget")
    scorer = load_scorer(a.quality, a.device) if a.method != "beam" else None
    if a.generator == "regions" and scorer is None:
        raise ValueError("Beam mode needs a network")
    steps = a.method.startswith("step_")
    if not steps and (a.refine != 64 or a.rounds != 1):
        raise ValueError("Neighborhood options require a step method")
    if not 0 <= a.refine <= 128 or not 1 <= a.rounds <= max(1, a.refine):
        raise ValueError("Invalid neighborhood search budget")
    params = SimpleNamespace(
        beam=4, top=2, seed=3, draws=128, sample_top=4, temperature=1.15, extra_prior=20.0, batch=32
    )
    output = dict(
        meta=obs["meta"],
        catalog=PROFILE,
        T_world_from_object=obs["pose"].tolist(),
        task=task,
        generator=a.generator,
        method=a.method,
        redecode=a.redecode,
        checks_max=a.checks,
        neighbor_budget=a.refine if steps else 0,
        rounds=a.rounds if steps else 0,
        model_sha256=digest(a.model) if model is not None else None,
        scorer_sha256=digest(a.quality) if scorer is not None else None,
        profiles={},
    )
    for p in a.profiles:
        if pair is None:
            output["profiles"][p] = dict(status="no_eligible_site", pose=None, checked=[])
            continue
        q = query(obs, task if a.redecode else full, p, pair)
        parts = proposals(q, 8, 3)
        if a.method == "beam":
            selected = model.predict(q, parts)
            geometry(q, selected)
        else:
            keep = params.draws - a.refine if steps else None
            raw, samples, near = generate(model, scorer, q, parts, params, keep=keep)
            if steps:
                selected = refine(
                    scorer, q, raw + samples + near, limit, a.refine, rounds=a.rounds
                )[a.method[5:]]
            else:
                selected = shortlist(raw, samples, near, limit)[a.method]
        metrics = summarize_candidates(q, selected[: a.checks], task)
        pose = selected_pose(q, metrics)
        output["profiles"][p] = dict(
            status=("supported" if pose else "no_equilibrium"),
            pose=pose,
            checked=metrics["selected"],
            winner=metrics["best"],
        )
        obs = q
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=("hot3d", "arctic"), required=True)
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--clip", required=True)
    p.add_argument("--row", type=int, required=True)
    p.add_argument("--profiles", nargs="+", choices=("GPP", "GPPP"), default=["GPP", "GPPP"])
    p.add_argument("--generator", choices=("network", "regions"), default="network")
    p.add_argument("--model", type=Path, default=RUN / "mixed/mixed.best.pt")
    p.add_argument("--quality", type=Path, default=RUN / "quality/score.best.pt")
    p.add_argument("--budget", type=int, choices=(10, 80), default=80)
    p.add_argument("--checks", type=int, choices=range(1, 9), default=8)
    p.add_argument(
        "--method",
        choices=(
            "beam",
            "rank",
            "local",
            "balanced",
            "combined",
            "step_local",
            "step_combined",
            "step_compact",
        ),
        default="local",
    )
    p.add_argument("--redecode", action="store_true")
    p.add_argument("--refine", type=int, default=64)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    y = predict(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    tmp.write_text(json.dumps(y, allow_nan=False, indent=2) + "\n")
    tmp.replace(a.out)
    for name, d in y["profiles"].items():
        print(name, d["status"], len(d["checked"]), d["pose"]["rho"] if d["pose"] else None)
