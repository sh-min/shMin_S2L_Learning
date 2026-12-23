"""Fork a fully completed decoder experiment at its final optimizer state.

Each source is retained unmodified. Only the output name and epoch horizon
change. Running the existing fit entry point with --resume continues from
the last optimizer step, including Adam moments, validation history and RNG.
"""

import argparse, json
from pathlib import Path
import torch
from .common import digest, save_json
from .conditional_fit import OUT, save, commit, VERSION
from .conditional_report import inspect


def fork(src, tgt, n):
    path = OUT / src / "restart.pt"
    folder = OUT / tgt
    result = inspect(src)
    if src == tgt or (folder.is_dir() and any(folder.iterdir())):
        raise ValueError("Choose an unused output folder")
    original = digest(path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    prev = state["settings"]
    if not (
        prev == result["settings"]
        and prev["version"] == VERSION
        and n > prev["epochs"]
        and state["epoch"] == prev["epochs"] + 1
        and state["offset"] == state["step"] == 0
        and not state["counts"]
        and state["history"]
        == list(map(json.loads, (path.parent / "history.jsonl").read_text().splitlines()))
    ):
        raise ValueError("Need a completed matching run")
    settings = dict(prev, run=tgt, epochs=n)
    folder.mkdir(exist_ok=True)
    state["settings"] = settings
    save(folder / "restart.pt", state)
    commit(folder, state["history"], state["best"], settings)
    if digest(folder / "history.jsonl") != result["history"] or digest(path) != original:
        raise ValueError("Changed history or input snapshot")
    parent = dict(
        source=src,
        run=tgt,
        epoch=prev["epochs"],
        epochs=n,
        sha256=original,
        history=result["history"],
        first_snapshot=digest(folder / "restart.pt"),
        method="continue last weights, optimizer, RNG and selection history",
    )
    save_json(folder / "parent.json", parent)
    print(src, tgt, "next epoch", state["epoch"], "of", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[3, 17, 37])
    p.add_argument("--epochs", type=int, default=24)
    a = p.parse_args()
    for seed in a.seeds:
        fork(f"seed{seed}", f"seed{seed}_e{a.epochs}", a.epochs)
