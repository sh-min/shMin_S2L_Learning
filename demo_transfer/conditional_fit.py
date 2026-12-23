"""Side-by-side conditional decoder training.

One common permutation, frozen grouping, point mask, score-weighted tuples
and number of updates. The three encoders and decoders are independent. No
mixed precision or transfer weights. Only validation scores select epochs.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import torch
from contactnet.fit_restart import write_atomic, current_memory
from .common import digest
from .conditional_model import Models, Population, FAMILIES, summary
from .conditional_teacher import OUT, VERSION


def fingerprints(name):
    return digest(OUT / name / "manifest.json")


def make_state(models, opts, settings, epoch, start, step, total, elapsed, history, best):
    return dict(
        settings=settings,
        epoch=epoch,
        offset=start,
        step=step,
        counts=dict(total),
        elapsed=elapsed,
        models={n: m.state_dict() for n, m in models.models.items()},
        opt={n: v.state_dict() for n, v in opts.items()},
        history=history,
        best=best,
        cpu_rng=torch.get_rng_state(),
        device_rng=(
            torch.cuda.get_rng_state(models.device) if models.device.startswith("cuda") else None
        ),
    )


def save(path, state):
    write_atomic(path, lambda f: torch.save(state, f))


def read_state(path, models, opts, settings, length):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["settings"] != settings:
        raise ValueError("Restart configuration changed")
    epoch = state["epoch"]
    offset = state["offset"]
    step = state["step"]
    history = state["history"]
    if not (
        0 <= offset <= length
        and 1 <= epoch <= settings["epochs"] + 1
        and [a["epoch"] for a in history] == list(range(1, epoch))
        and state["counts"].get("n", 0) == offset
        and step == (offset + settings["batch"] - 1) // settings["batch"]
    ):
        raise ValueError("Invalid saved progress")
    for n, m in models.models.items():
        m.load_state_dict(state["models"][n], strict=True)
        opts[n].load_state_dict(state["opt"][n])
    torch.set_rng_state(state["cpu_rng"])
    if state["device_rng"] is not None:
        torch.cuda.set_rng_state(state["device_rng"], models.device)
    return epoch, offset, step, Counter(state["counts"]), state["elapsed"], history, state["best"]


def best_record(seed, val, models, history, prev):
    """Keep one CPU-only copy of each model at its own best validation epoch."""
    epochs = {}
    weights = {}
    scores = {}
    for name, net in models.models.items():
        win = max(history, key=lambda r: r["score"][name])
        epochs[name] = win["epoch"]
        scores[name] = win["score"][name]
        if win is history[-1]:
            weights[name] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            if (
                not prev
                or prev["epochs"][name] != win["epoch"]
                or prev["scores"][name] != scores[name]
            ):
                raise ValueError("Stale best checkpoint")
            weights[name] = prev["models"][name]
    return dict(version=VERSION, seed=seed, val=val, epochs=epochs, scores=scores, models=weights)


def commit(folder, history, chosen, settings):
    if not history:
        return
    write_atomic(
        folder / "history.jsonl",
        lambda fp: fp.write(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in history).encode()
        ),
    )
    save(folder / "selected.pt", chosen)
    provenance = dict(
        settings=settings,
        epochs=chosen["epochs"],
        scores=chosen["scores"],
        complete=len(history) == settings["epochs"],
        selected=digest(folder / "selected.pt"),
        history=digest(folder / "history.jsonl"),
    )
    write_atomic(
        folder / "result.json",
        lambda fp: fp.write((json.dumps(provenance, allow_nan=False, indent=2) + "\n").encode()),
    )


def train(a):
    if a.refined:
        from .refine_teacher import RefinedPopulation

        data = RefinedPopulation()
    else:
        data = Population("train")
    val = Population("val")
    if {r["id"] for r in data.rows} & {r["id"] for r in val.rows}:
        raise ValueError("Overlap between train and val")
    names = FAMILIES[a.family]
    models = Models(a.device, a.seed, names=names)
    if len({p.data_ptr() for net in models.models.values() for p in net.parameters()}) != sum(
        1 for net in models.models.values() for _ in net.parameters()
    ):
        raise ValueError("Unexpected shared parameter")
    opts = {k: torch.optim.AdamW(m.parameters(), lr=a.lr) for k, m in models.models.items()}
    settings = {k: v for k, v in vars(a).items() if k not in ("resume", "dry", "save_every")}
    if a.refined:
        settings["targets_sha256"] = data.target_hash
    else:
        settings.pop("refined")
    if a.family == "standard":
        settings.pop("family")
    settings.update(
        train=fingerprints("train"),
        val=fingerprints("val"),
        revision=models.original.meta["revision"],
        source=models.original.meta["source"],
        params=models.params,
        n=len(data.index),
        version=VERSION,
        policy="top6 log1p(rho) weighted CE, fixed partition, shared mask, unique sites, no temporal inputs",
    )
    torch.manual_seed(a.seed)
    epoch, offset, step, total, elapsed, history, best = 1, 0, 0, Counter(), 0.0, [], None
    print(
        "Paired decoder experiment",
        a.run,
        models.params,
        len(data.index),
        "labeled training queries",
        len(val.index),
        "validation queries",
        flush=True,
    )
    if a.dry:
        for profile in ("PPP", "PPPP"):
            i = next(i for i, (_, p) in enumerate(data.index) if p == profile)
            case, item, targets = data.item(i)
            x = models.to_device(item)
            for name, net in models.models.items():
                net.train()
                net.zero_grad(set_to_none=True)
                v = models.loss(name, x, targets, a.power)
                v.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                if not 0 < float(norm) < float("inf"):
                    raise ValueError("Gradient check failed")
                print(
                    profile,
                    name,
                    float(v.detach()),
                    float(norm),
                    len(targets),
                    *current_memory(),
                    flush=True,
                )
                net.zero_grad(set_to_none=True)
        # Read and score a few held-out cases strictly without gradient tracking.
        print(
            "dry validation",
            [
                (s["method"], s["n"])
                for s in summary(models.evaluate(val, limit=3))
                if s["profile"] == s["kind"] == "all"
            ],
            flush=True,
        )
        return
    folder = OUT / a.run
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "restart.pt"
    if a.resume:
        epoch, offset, step, total, elapsed, history, best = read_state(
            path, models, opts, settings, len(data.index)
        )
        commit(folder, history, best, settings)
        print("resuming", epoch, offset, step, flush=True)
    elif path.exists() or (folder / "result.json").exists():
        raise ValueError("Use --resume or a fresh run")
    for ep in range(epoch, a.epochs + 1):
        begin = time.monotonic()
        order = np.random.default_rng(a.seed + ep).permutation(len(data.index))
        for net in models.models.values():
            net.train()
        start_step = step
        for left in range(offset, len(order), a.batch):
            indices = order[left : left + a.batch]
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            for idx in indices:
                case, item, targets = data.item(int(idx))
                x = models.to_device(item)
                for name in names:
                    value = models.loss(name, x, targets, a.power)
                    (value / len(indices)).backward()
                    total[name] += float(value.detach())
                total["n"] += 1
            for name, net in models.models.items():
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opts[name].step()
            step += 1
            duration = elapsed + time.monotonic() - begin
            if step == start_step + 1 or step % 50 == 0:
                print(
                    "train",
                    ep,
                    "step",
                    step,
                    "queries",
                    total["n"],
                    {n: round(total[n] / total["n"], 5) for n in names},
                    "seconds",
                    round(duration, 1),
                    *current_memory(),
                    flush=True,
                )
            if step == start_step + 1 or step % a.save_every == 0 or total["n"] == len(order):
                save(
                    path,
                    make_state(
                        models, opts, settings, ep, total["n"], step, total, duration, history, best
                    ),
                )
        if total["n"] != len(order):
            raise ValueError("Training cursor mismatch")
        values = models.evaluate(val)
        stats = summary(values)
        scores = {z["method"]: z["avg_rho"] for z in stats if z["kind"] == z["profile"] == "all"}
        if set(scores) != set(names) or len(values) != len(names) * len(val.index):
            raise ValueError("Missing validation examples")
        history.append(
            dict(
                epoch=ep,
                n=total["n"],
                loss={n: total[n] / total["n"] for n in names},
                seconds=round(elapsed + time.monotonic() - begin, 2),
                score=scores,
                validation=stats,
            )
        )
        best = best_record(a.seed, settings["val"], models, history, best)
        offset, step, total, elapsed = 0, 0, Counter(), 0.0
        save(path, make_state(models, opts, settings, ep + 1, 0, 0, total, 0.0, history, best))
        commit(folder, history, best, settings)
        print(
            "epoch",
            ep,
            "score",
            scores,
            "s",
            history[-1]["seconds"],
            "selected",
            best["epochs"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--family", choices=list(FAMILIES), default="standard")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--power", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument(
        "--refined",
        action="store_true",
        help="Use the audited coordinate-search targets for the training split only",
    )
    p.add_argument("--dry", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (
        not args.run.startswith("seed")
        or not args.run.replace("_", "").isalnum()
        or args.seed < 0
        or not 0 < min(args.epochs, args.save_every, args.batch, args.lr, args.power)
        or not np.isfinite(args.lr + args.power)
    ):
        p.error("Invalid run")
    train(args)
