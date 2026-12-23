"""Fine-tune the HOT3D round-tip decoder on session-disjoint S1 assemblies.

No labels are generated for validation or held sessions. The two meshes of a
recording are views, never counted as new observations. Only one model and
optimizer are resident at a time. Completed cases are checked independently.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from contactnet.axis_decoder import AxisDecoder
from contactnet.decoding import geometry
from contactnet.fit_restart import write_atomic
from contactnet.model import MODEL_VERSION
from contactnet.paired_fit import alternate
from contactnet.teacher import proposals, score

from .common import ROOT, digest, save_json
from .s1_data import (
    OUT,
    PROFILES,
    RADII,
    SEED,
    SPLITS,
    SURFACES,
    TASK,
    check_target,
    checked_training,
    compact,
    query,
    rows,
    training_config,
)

BASE = ROOT / "runs/hot3d_study"
FORMAT = "s1-transfer-1"
PENALTY = {"rho": 2.0, "local": 12.0, "mined": 2.0, "margin": 0.4}
REVISED = frozenset(("mined", "margin"))
ENCODER = {
    "local",
    "patch",
    "hand",
    "anatomy",
    "unit",
    "cap",
    "context",
    "relation",
    "blocks",
    "final",
}
BATCH = 8
LR = 3.0e-5


@dataclass(frozen=True)
class Case:
    radius: int
    seed: int
    objective: str

    @property
    def name(self):
        if self.radius not in RADII or self.objective not in PENALTY or self.seed not in (3, 17, 37):
            raise ValueError("Unknown experiment")
        return f"{self.objective}{self.radius}_s{self.seed}"

    @property
    def label_dir(self):
        return OUT / "revised" if self.objective in REVISED else OUT

    @property
    def directory(self):
        return self.label_dir / self.name

    @property
    def source(self):
        return "one_region" + str(self.radius) + ("" if self.seed == 3 else "_s" + str(self.seed))

    @property
    def path(self):
        return BASE / self.source / "fit.best.pt"


def source_model(case, device):
    from .architecture import load

    net, meta = load(case.source, device)
    opts = meta["options"]
    if (
        not isinstance(net, AxisDecoder)
        or not opts.get("round_axes")
        or not opts.get("metric_targets")
        or not opts["labels"].endswith("/region" + str(case.radius))
        or opts["seed"] != case.seed
        or not opts["init"].endswith("prn_stats/fit.best.pt")
        or meta["params"] != 3715088
    ):
        raise ValueError("Unexpected source weights")
    return net, meta


def before_or_after(case, device, adapt=True):
    if not adapt:
        return source_model(case, device)
    d = case.directory
    meta = json.loads((d / "complete.json").read_text())
    cfg = meta["protocol"]
    path = d / "fit.best.pt"
    if (
        cfg["model"] != case.name
        or cfg["source"] != case.source
        or cfg["format"] != FORMAT
        or cfg["task"] != TASK
        or cfg["weights"] != digest(case.path)
        or cfg["training_sessions"] != list(SPLITS["train"])
        or cfg["selection_sessions"] != list(SPLITS["val"])
        or meta["weights"] != digest(path)
        or cfg["labels"] != digest(case.label_dir / "targets.jsonl")
        or cfg["tuple_penalty"] != PENALTY[case.objective]
    ):
        raise ValueError("Checkpoint, partition or label mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload["protocol"] != cfg
        or payload["epoch"] != meta["best_epoch"]
        or payload["model_version"] != MODEL_VERSION
    ):
        raise ValueError("Inconsistent stored selection")
    net = AxisDecoder(partition_mechanics=True)
    net.load_state_dict(payload["model"], strict=True)
    return net.to(device).eval(), {
        "name": case.name,
        "epoch": payload["epoch"],
        "checkpoint": str(path.relative_to(ROOT)),
        "checkpoint_sha256": meta["weights"],
        "source": cfg["weights"],
        "params": sum(p.numel() for p in net.parameters()),
    }


def supervised_groups(q, groups):
    """Reserve up to half of six positive slots for high-rho nearby tuples.

    The largest possible set is 48 positive tuples. This bounds the number
    of parallel decoder prefixes while preserving the best validated label in
    every group and the best one in its local region, whenever it exists.
    """
    result = []
    for g in groups:
        good = [t for t in g["tuples"] if t["feasible"]]
        if len(good) <= 6:
            result.append(g)
            continue
        options = [dict(part=g["part"], **t) for t in good]
        geometry(q, options)
        priority = sorted(range(len(options)), key=lambda i: -options[i]["rho"])
        within = [i for i in priority if options[i]["max_distance_mm"] <= 10.0]
        keep = set((within[:3] + [i for i in priority if i not in within[:3]])[:6])
        out = [t for t in g["tuples"] if not t["feasible"]] + [good[i] for i in sorted(keep)]
        result.append({"part": g["part"], "tuples": out})
    return result


def get_data(directory=OUT):
    summary = json.loads((directory / "targets.json").read_text())
    path = directory / "targets.jsonl"
    if directory != OUT:
        from .s1_mine import version

        if directory != OUT / "revised" or summary.get("generated") != version(
            summary["generated"]["device"]
        ):
            raise ValueError("Unexpected label source")
    verified = sum(a["labels"] for a in summary["surfaces"].values())
    if (
        verified <= 0
        or summary["replayed"] != verified
        or summary["sha256"] != digest(path)
        or summary["source"] != training_config()
    ):
        raise ValueError("Unverified training targets")
    train = []
    for r, ex in checked_training(path):
        q, cand = check_target(r, ex)
        train.append((q, supervised_groups(q, cand)))
    valid = [(s, r["profile"], query(r, s)) for r in rows("val") for s in SURFACES]
    if (
        len(train) != 392
        or len(valid) != 190
        or {q["meta"]["clip"] for q, _ in train} != {n + ".npz" for n in SPLITS["train"]}
        or {q["meta"]["clip"] for _, _, q in valid} != {n + ".npz" for n in SPLITS["val"]}
    ):
        raise ValueError("S1 split mismatch")
    return train, valid, summary["sha256"]


def optimizer(net):
    body = []
    head = []
    for k, p in net.named_parameters():
        (body if k.split(".")[0] in ENCODER else head).append(p)
    if not body or not head:
        raise ValueError("Parameter freeze mismatch")
    return torch.optim.AdamW(
        [{"params": body, "lr": LR / 5}, {"params": head, "lr": LR}], weight_decay=0.01
    )


def select(candidates, near=False):
    ids = [
        i
        for i, c in enumerate(candidates)
        if c["rho"] is not None and (not near or c["max_distance_mm"] <= 10.0)
    ]
    if not ids:
        return select(candidates) if near else 0
    return max(ids, key=lambda j: candidates[j]["rho"])


@torch.inference_mode()
def predict(net, q, task=TASK, include_greedy=False):
    parts = proposals(q, 8, SEED)
    beam = net.predict(q, parts, beam=4, top=2)
    greedy = net.predict(q, parts, beam=1, top=1) if include_greedy else []
    paths = beam + greedy
    if not parts or len(beam) != min(2, len(parts)) * 4 or len(greedy) != int(include_greedy):
        raise ValueError("Incomplete beam")
    geometry(q, paths)
    cache = {}
    for c in paths:
        k = tuple(c["anchors"])
        if (
            "rho" in c
            or not np.isfinite(c["log_probability"])
            or len(set(k)) != len(k)
            or c["part"] not in parts
        ):
            raise ValueError("Invalid or pre-selected prediction")
        if k not in cache:
            cache[k] = score(q, c["anchors"], task, c["part"])
        c["rho"] = cache[k]
    return {"beam": beam, "greedy": greedy}


def metrics(c):
    support = c["rho"] is not None
    near = support and c["max_distance_mm"] <= 10.0
    return {
        "rho": c["rho"] or 0.0,
        "support": int(support),
        "near": int(near),
        "joint_rho": c["rho"] if near else 0.0,
        "max_mm": c["max_distance_mm"],
    }


def averages(ms):
    if not ms:
        raise ValueError("Empty comparison")
    return {k: fmean(a[k] for a in ms) for k in ms[0]}


def require_headroom(min_mib):
    """Yield the machine to other jobs before swap pressure becomes severe."""
    if min_mib <= 0:
        return
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mib = int(line.split()[1]) // 1024
            if mib < min_mib:
                raise MemoryError(f"{mib} MiB available, below {min_mib} MiB. Restart with --resume.")
            return
    raise RuntimeError("Missing MemAvailable")


def require_cuda_reserve(device, mib):
    """Keep free space for other users of the GPU, even below our own allocator cap."""
    if mib <= 0 or device.type != "cuda":
        return
    free = torch.cuda.mem_get_info(device)[0] // 2**20
    if free < mib:
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(device)[0] // 2**20
        if free < mib:
            raise MemoryError(
                f"Only {free} MiB free on {device}. Resume from the last saved epoch with --resume."
            )


def evaluate(net, valid, min_mib=0):
    net.eval()
    by = {s + "_" + p: [] for s in SURFACES for p in PROFILES}
    for s, p, q in valid:
        require_headroom(min_mib)
        if q["meta"]["clip"] not in [j + ".npz" for j in SPLITS["val"]]:
            raise ValueError("Invalid validation input")
        beam = predict(net, q)["beam"]
        hit = metrics(beam[select(beam)])
        alt = metrics(beam[select(beam, near=True)])
        hit.update(near_available=alt["near"], local_rho=alt["joint_rho"])
        by[s + "_" + p].append(hit)
    summary = {k: averages(val) for k, val in by.items()}
    return {"mean": averages(list(summary.values())), "cells": summary}


def recipe(case, epochs, sig):
    return {
        "format": FORMAT,
        "model": case.name,
        "source": case.source,
        "weights": digest(case.path),
        "command": "s1_fit",
        "source_radius_mm": case.radius,
        "labels": sig,
        "task": TASK,
        "surfaces": list(SURFACES),
        "seed": case.seed,
        "partition_seed": SEED,
        "epochs": epochs,
        "training_sessions": list(SPLITS["train"]),
        "selection_sessions": list(SPLITS["val"]),
        "train_conditions": 196,
        "validation_conditions": 95,
        "views_each": 2,
        "max_positive_tuples": 6,
        "reserved_local": 3,
        "learning_rate": LR,
        "encoder_learning_rate": LR / 5,
        "batch": BATCH,
        "tuple_power": 8.0,
        "tuple_penalty": PENALTY[case.objective],
        "metric_targets": True,
        "beam": 4,
        "top": 2,
        "criterion": "equal mean of best LP rho (failures zero) across surface and profile",
    }


def save_state(path, payload):
    write_atomic(path, lambda f: torch.save(payload, f))


def transfer(case, train, valid, sig, epochs, device, resume, min_mib=0, min_cuda=0):
    require_headroom(min_mib)
    start = time.monotonic()
    cfg = recipe(case, epochs, sig)
    dest = case.directory
    dest.mkdir(exist_ok=True, parents=True)
    active = dest / "resume.pt"
    bestfile = dest / "fit.best.pt"
    summary = dest / "complete.json"
    if summary.exists():
        if resume and json.loads(summary.read_text())["protocol"] == cfg:
            before_or_after(case, "cpu")
            print("already finished", case.name, flush=True)
            return
        raise ValueError("Existing experiment " + case.name)
    if not resume and any(f.exists() for f in (active, bestfile, dest / "protocol.json")):
        raise ValueError("Use --resume for incomplete output")
    if (dest / "protocol.json").exists() and json.loads((dest / "protocol.json").read_text()) != cfg:
        raise ValueError("Resumption parameters changed")
    save_json(dest / "protocol.json", cfg)
    torch.manual_seed(case.seed)
    net, source = source_model(case, device)
    if source["checkpoint_sha256"] != cfg["weights"]:
        raise ValueError("Starting checkpoint changed")
    if case.objective in REVISED:
        # Score the unchanged network on the identical validation set. Only the
        # training epochs compete for fit.best.pt. Keep the original separately.
        source_path = dest / "initial.json"
        if source_path.exists():
            epoch0 = json.loads(source_path.read_text())
            if epoch0["protocol"] != cfg:
                raise ValueError("Changed validation protocol")
        else:
            start_metrics = evaluate(net, valid, min_mib)
            epoch0 = {
                "protocol": cfg,
                "epoch": 0,
                "score": start_metrics["mean"]["rho"],
                "validation": start_metrics,
            }
            save_json(source_path, epoch0)
        print("initial", case.name, epoch0["score"], flush=True)
    opt = optimizer(net)
    history = []
    best = -1.0
    best_epoch = 0
    if active.is_file():
        state = torch.load(active, weights_only=True, map_location="cpu")
        if state["protocol"] != cfg:
            raise ValueError("Changed state")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        best = state["best"]
        best_epoch = state["best_epoch"]
        # Resume only at complete-epoch boundaries. Put back the last committed best,
        # even if the previous process stopped between the two atomic writes.
        save_state(bestfile, state["retained"])
        del state
    retained = torch.load(bestfile, map_location="cpu", weights_only=True) if history else None
    for epoch in range(len(history) + 1, epochs + 1):
        net.train()
        rng = np.random.default_rng([case.seed, epoch, 61227])
        permutation = rng.permutation(len(train))
        total = 0.0
        sample_count = 0
        valid_count = 0
        start_epoch = time.monotonic()
        for step, i in enumerate(range(0, len(train), BATCH), 1):
            require_headroom(min_mib)
            require_cuda_reserve(device, min_cuda)
            ids = permutation[i : i + BATCH]
            opt.zero_grad(set_to_none=True)
            for ix in ids:
                q, g = train[ix]
                loss, info = net.supervised(
                    q,
                    g,
                    tuple_mix=1.0,
                    tuple_power=8.0,
                    tuple_penalty=cfg["tuple_penalty"],
                    metric_targets=True,
                )
                (loss / len(ids)).backward()
                total += loss.item()
                sample_count += 1
                valid_count += int(info["valid"])
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step == 1 or step % 10 == 0:
                print(
                    "train",
                    epoch,
                    "step",
                    step,
                    "n",
                    sample_count,
                    "loss",
                    round(total / sample_count, 5),
                    "norm",
                    round(norm.item(), 4),
                    "seconds",
                    round(time.monotonic() - start_epoch, 1),
                    flush=True,
                )
            yield epoch, step
        require_cuda_reserve(device, min_cuda)
        result = evaluate(net, valid, min_mib)
        score_now = result["mean"]["rho"]
        if not np.isfinite(score_now) or sample_count != len(train):
            raise ValueError("Invalid epoch")
        record = {
            "epoch": epoch,
            "validation": result,
            "loss": total / sample_count,
            "trained": sample_count,
            "with_positive": valid_count,
            "score": score_now,
        }
        history.append(record)
        print("val", epoch, compact(result["mean"]), flush=True)
        if score_now > best:
            best = score_now
            best_epoch = epoch
            retained = {
                "protocol": cfg,
                "epoch": epoch,
                "model_version": MODEL_VERSION,
                "validation": result,
                "model": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            }
        save_state(
            active,
            {
                "protocol": cfg,
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "history": history,
                "best": best,
                "best_epoch": best_epoch,
                "retained": retained,
            },
        )
        save_state(bestfile, retained)
        save_json(dest / "history.json", history)
        yield epoch, 0
    if not history or retained["epoch"] != best_epoch:
        raise ValueError("Unexpected selection")
    save_json(dest / "history.json", history)
    save_json(
        summary,
        {
            "protocol": cfg,
            "weights": digest(bestfile),
            "best": best,
            "best_epoch": best_epoch,
            "elapsed": round(time.monotonic() - start, 1),
            "history": digest(dest / "history.json"),
        },
    )
    active.unlink(missing_ok=True)
    print("done", case.name, best_epoch, best, flush=True)


def arguments(p):
    p.add_argument("--seeds", nargs="+", type=int, default=[3, 17, 37])
    p.add_argument(
        "--models",
        nargs="+",
        default=["rho10", "rho30"],
        choices=[f"{k}{r}" for k in PENALTY for r in RADII],
    )
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")


def case_list(a):
    cases = [Case(int(m[-2:]), seed, m[:-2]) for seed in a.seeds for m in a.models]
    if not cases or len({c.name for c in cases}) != len(cases):
        raise ValueError("Need distinct cases")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-free-ram-mib", type=int, default=0, help="Linux system RAM reserve")
    parser.add_argument("--cuda-limit-mib", type=int, default=0, help="PyTorch GPU allocation budget")
    parser.add_argument(
        "--min-free-cuda-mib", type=int, default=0, help="Available GPU memory reserve between steps"
    )
    parser.add_argument(
        "--check", action="store_true", help="Read-only CPU forward pass, no gradient or update"
    )
    a = parser.parse_args()
    if a.epochs <= 0:
        raise ValueError("No epochs")
    if min(a.min_free_ram_mib, a.cuda_limit_mib, a.min_free_cuda_mib) < 0:
        parser.error("Memory limits must be nonnegative")
    require_headroom(a.min_free_ram_mib)
    if a.check:
        a.device = "cpu"
    torch.set_num_threads(1)
    cases = case_list(a)
    for c in cases:
        if not c.path.is_file():
            raise FileNotFoundError(c.path)
    if len({c.label_dir for c in cases}) != 1:
        parser.error("Use one verified set of training labels per run")
    train, valid, sig = get_data(cases[0].label_dir)
    print("verified training views", len(train), "validation views", len(valid), flush=True)
    if a.check:
        q, g = max(train, key=lambda item: sum(t["feasible"] for e in item[1] for t in e["tuples"]))
        with torch.inference_mode():
            for c in cases:
                net, _meta = source_model(c, "cpu")
                y, _ = net.supervised(q, g, 1.0, 8.0, PENALTY[c.objective], metric_targets=True)
                if not np.isfinite(y.item()):
                    raise ValueError("Invalid forward loss")
                beam = predict(net, valid[0][2])["beam"]
                del net
                print("forward", c.name, round(y.item(), 4), "validation beam", len(beam), flush=True)
        return
    device = torch.device(a.device)
    if device.type == "cuda" and a.cuda_limit_mib:
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = min(1.0, a.cuda_limit_mib * 2**20 / total)
        torch.cuda.set_per_process_memory_fraction(fraction, torch.cuda.current_device())
    for c in cases:
        require_cuda_reserve(device, a.min_free_cuda_mib)
        c.directory.mkdir(exist_ok=True, parents=True)
        with (c.directory / "progress.log").open("a", buffering=1) as log:
            steps = transfer(
                c,
                train,
                valid,
                sig,
                a.epochs,
                device,
                a.resume,
                a.min_free_ram_mib,
                a.min_free_cuda_mib,
            )
            for name, (epoch, step) in alternate({c.name: (steps, log)}, device):
                if step in (0, 1) or step % 25 == 0:
                    peak = (
                        round(torch.cuda.max_memory_reserved(device) / 2**20)
                        if device.type == "cuda"
                        else 0
                    )
                    print(
                        name,
                        "epoch",
                        epoch,
                        "step" if step else "validated",
                        step,
                        "peak MiB",
                        peak,
                        flush=True,
                    )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        before_or_after(c, "cpu")
    print("completed", len(cases), flush=True)


if __name__ == "__main__":
    main()
