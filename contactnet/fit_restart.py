"""Restart support for deterministic, single-process training over a seeded permutation.

A durable progress snapshot includes model and optimizer state at an update boundary.
The public prediction checkpoints contain model weights only, as before.
"""

import json
import os
from collections import Counter
from pathlib import Path

import torch


def write_atomic(path, write):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def append_epoch(path, row):
    prior = path.read_bytes() if path.exists() else b""
    data = prior + (json.dumps(row, allow_nan=False) + "\n").encode()
    write_atomic(path, lambda stream: stream.write(data))


def current_memory():
    status = Path("/proc/self/status")
    if not status.exists():
        return []
    rss = [x for x in status.read_text().splitlines() if x.startswith("VmRSS:")]
    if not rss:
        return []
    return ["rss_mib", int(rss[0].split()[1]) // 1024]


def save_restart(path, options, net, opt, epoch, offset, counts, step, elapsed, at_end):
    dev = next(net.parameters()).device
    state = dict(
        schema=1,
        options=options,
        model=net.state_dict(),
        optimizer=opt.state_dict(),
        epoch=epoch,
        offset=offset,
        step=step,
        counts=dict(counts),
        elapsed=elapsed,
        at_end=at_end,
        torch_rng=torch.get_rng_state(),
        device_rng=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
    )
    write_atomic(path, lambda stream: torch.save(state, stream))


def restart(path, options, net, opt, kind="mixed"):
    if not path.is_file():
        raise ValueError(f"Missing training snapshot {path}")
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data.get("schema") != 1 or data["options"] != options:
        raise ValueError("Snapshot does not match model, source, labels or training settings")
    if kind not in ("mixed", "fit"):
        raise ValueError("Unknown fit type")
    log = path.with_name(kind + ".jsonl")
    history = list(map(json.loads, log.read_text().splitlines())) if log.exists() else []
    if kind == "fit":
        if any(r["options"] != options["run"] for r in history):
            raise ValueError("Training configuration changed")
        history = [dict(r["metrics"], epoch=r["epoch"]) for r in history]
    e = data["epoch"]
    if (
        not 1 <= e <= options["run"]["epochs"]
        or len(history) not in (e - 1, e)
        or [r["epoch"] for r in history] != list(range(1, len(history) + 1))
        or not 0 <= data["offset"] <= options["size"]
        or data["step"] < 1
        or data["counts"]["samples"] > data["offset"]
    ):
        raise ValueError("Snapshot disagrees with recorded training progress")
    if history:
        for suffix, row in (
            (kind + ".pt", history[-1]),
            (kind + ".best.pt", max(history, key=lambda x: x["score"])),
        ):
            checkpoint = path.with_name(suffix)
            if not checkpoint.exists():
                raise ValueError(f"Missing {checkpoint}")
            obj = torch.load(checkpoint, weights_only=True, map_location="cpu")
            recorded = (
                obj["metrics"] if kind == "mixed" else dict(obj["metrics"], epoch=obj["epoch"])
            )
            if recorded != row:
                # The last validation saved the model but not the log. Validate
                # the same weights once more before committing its history.
                if not (len(history) == e - 1 and data["at_end"] and recorded["epoch"] == e):
                    raise ValueError("Unexpected checkpoint or best score")
            if obj["options"] != options["run"] or obj["source"] != options["source"]:
                raise ValueError("Mismatched checkpoint options")
    if len(history) == e and not data["at_end"]:
        raise ValueError("Log advanced past an unfinished epoch")
    dev = next(net.parameters()).device
    if (dev.type == "cuda") != (data["device_rng"] is not None):
        raise ValueError("Training device changed")
    net.load_state_dict(data["model"])
    opt.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["torch_rng"])
    if dev.type == "cuda":
        torch.cuda.set_rng_state(data["device_rng"], dev)
    previous = max((r["score"] for r in history), default=float("-inf"))
    if len(history) == e:
        return e + 1, 0, Counter(), 0, 0.0, previous
    return e, data["offset"], Counter(data["counts"]), data["step"], data["elapsed"], previous
