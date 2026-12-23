"""Train matched target sets in one process, alternating independent updates.

Each case has its own model, optimizer, input order, RNG stream, log and restart.
Use to limit the number of CUDA contexts when GPU memory is shared. This runs
the regular fit_batches implementation and changes no model computations.
"""

import argparse
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
import random
import sys
import numpy as np
import torch
from .__main__ import parse_args
from .experiment import fit_batches


def snapshot_state(device):
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        None if device.type == "cpu" else torch.cuda.get_rng_state(device),
    )


def load_state(state, device):
    py, arr, cpu, gpu = state
    random.setstate(py)
    np.random.set_state(arr)
    torch.set_rng_state(cpu)
    if gpu is not None:
        torch.cuda.set_rng_state(gpu, device)


def alternate(cases, device):
    """Each iterator receives its own copy of the same initial RNG state."""
    initial = snapshot_state(device)
    states = {k: initial for k in cases}
    live = dict(cases)
    try:
        while live:
            for name, (it, stream) in list(live.items()):
                load_state(states[name], device)
                with redirect_stdout(stream):
                    try:
                        progress = next(it)
                    except StopIteration:
                        del live[name]
                        continue
                states[name] = snapshot_state(device)
                yield name, progress
    finally:
        load_state(initial, device)


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--case", action="append", nargs=2, required=True, type=Path, metavar=("LABELS", "OUTPUT")
    )
    if "--" not in argv:
        p.error("Separate shared fit options using --")
    split = argv.index("--")
    args = p.parse_args(argv[:split])
    flags = argv[split + 1 :]
    if any(x.split("=")[0] in ("--labels", "--out") for x in flags):
        p.error("Each case supplies --labels and --out")
    out = {r.resolve() for _, r in args.case}
    if len(out) != len(args.case) or len(out) < 2:
        p.error("Use distinct outputs")
    if out.intersection(k.resolve() for k, _ in args.case):
        p.error("Separate output and label directories")
    return [
        parse_args(["fit", "--labels", str(labels), "--out", str(path), *flags])
        for labels, path in args.case
    ]


def main(argv=None):
    arms = options(sys.argv[1:] if argv is None else argv)
    for a in arms:
        if (
            a.command != "fit"
            or a.seed != arms[0].seed
            or a.device != arms[0].device
            or a.cache_inputs
        ):
            raise ValueError("Expect common seed and device without caching")
        if not a.save_every:
            raise ValueError("Paired training requires resumable runs")
        if any(not (a.labels / (s + ".jsonl")).is_file() for s in ("train", "val")):
            raise ValueError("Missing training files")
        if (a.out / "restart.pt").exists() != a.resume or (
            (a.out / "fit.jsonl").exists() and not a.resume
        ):
            raise ValueError("Start with empty outputs or use --resume for a complete set")
    device = torch.device(arms[0].device)
    random.seed(arms[0].seed)
    np.random.seed(arms[0].seed % (2**32))
    torch.manual_seed(arms[0].seed)
    with ExitStack() as stack:
        steps = {}
        for a in arms:
            a.out.mkdir(parents=True, exist_ok=True)
            log = stack.enter_context(
                (a.out / "progress.log").open("a" if a.resume else "w", buffering=1)
            )
            steps[str(a.out)] = (fit_batches(a), log)
        started = set()
        for name, (split, epoch, batch) in alternate(steps, device):
            if name not in started or batch == 1 or batch % 100 == 0:
                print(
                    name,
                    split,
                    epoch,
                    "step",
                    batch,
                    "peak reserved MiB",
                    (
                        round(torch.cuda.max_memory_reserved(device) / 2**20)
                        if device.type == "cuda"
                        else 0
                    ),
                    flush=True,
                )
                started.add(name)
    print("All cases completed", len(arms), flush=True)


if __name__ == "__main__":
    main()
