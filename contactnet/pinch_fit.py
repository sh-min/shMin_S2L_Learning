"""Train a mixed PRN/CAN on HOT3D and ARCTIC. Evaluation does not read validation labels."""

import argparse
from itertools import islice
from collections import Counter
from pathlib import Path
import json
import time
import numpy as np
import torch
from .model import MODEL_VERSION
from .data import observation, key
from .teacher import proposals
from .pinch import VERSION, ROOT, registry, attach, query, digest, task_for
from .pinch_model import initialize
from .pinch_teacher import header, check_split, RUN, enrichment
from .pinch_metrics import frames, queries, summarize_candidates, summarize
from .decoding import geometry
from .fit_restart import append_epoch, current_memory, restart, save_restart, write_atomic


class TrainRows:
    def __init__(self, folder, datasets, splits, cache=True, conditional=False):
        self.sources = {}
        self.index = []
        self.datasets = datasets
        self.splits = splits
        self.conditional = conditional
        self.cache = {} if cache else None
        self.info = {}
        for data in datasets:
            src = folder / f"{data}_train.jsonl"
            hd, records = registry(data, "train")
            if hd["people_objects"] != splits[data]:
                raise ValueError("Train split mismatch")
            with src.open("rb") as f:
                cfg = json.loads(next(f))
                expected = header(data, "train", cfg["partitions"], cfg["trials"], cfg["seed"])
                if conditional:
                    expected.update(
                        matched_task=task_for(data, True),
                        source_sha=digest(RUN / "labels" / src.name),
                    )
                    expected.update(enrichment(cfg, src, "train"))
                if cfg != expected:
                    raise ValueError("Stale mixed labels")
                for _ in range(len(records) * 2):
                    self.index.append((data, f.tell()))
                    if not f.readline():
                        raise ValueError("Truncated training data")
                if f.readline():
                    raise ValueError("Unexpected extra training records")
            self.info[data] = dict(header=cfg, sha256=digest(src))
            self.sources[data] = (src, cfg, hd, records)

    def items(self, seed, offset=0):
        if not 0 <= offset <= len(self.index):
            raise ValueError("Invalid training offset")
        self.offset = offset
        files = {k: v[0].open("rb") for k, v in self.sources.items()}
        try:
            for idx in np.random.default_rng(seed).permutation(len(self.index))[offset:]:
                self.offset += 1
                data, offset = self.index[idx]
                _, cfg, hd, records = self.sources[data]
                f = files[data]
                f.seek(offset)
                row = json.loads(f.readline())
                meta = row["meta"]
                k = key(meta)
                record = records[k]
                check_split(meta, hd)
                groups = row["candidates"]
                if not groups:
                    if any(record["poses"]):
                        raise ValueError("Missing labels on an available frame")
                    continue
                pair = None
                obs = self.cache.get((data, k)) if self.cache is not None else None
                if obs is None:
                    obs = observation(ROOT / "processed" / data, k)
                    pair = attach(obs, hd, record)
                else:
                    pair = obs["pinch"]
                if obs["meta"] != meta or pair is None:
                    raise ValueError("Scene changed")
                # Each scene is exposed to both budgets over two epochs.
                # The 3- and 4-contact queries alternate which one goes first.
                matched = self.conditional and ((idx % 2 + idx // 2 + seed) % 2 == 0)
                if matched:
                    for g in groups:
                        for t in g["tuples"]:
                            t["rho"] = t["matched_rho"]
                            t["feasible"] = t["rho"] is not None
                q = query(obs, cfg["matched_task" if matched else "task"], row["profile"], pair)
                if self.cache is not None:
                    if "pinch" in obs:
                        q["site_features"] = obs["site_features"]
                    self.cache.setdefault((data, k), q)
                yield q, groups
        finally:
            for f in files.values():
                f.close()


@torch.no_grad()
def validate_net(net, tasks, splits, a):
    net.eval()
    results = []
    for data, obs, pair in frames(a.data, "val", splits):
        task = tasks[data]
        for profile, q in queries(obs, task, pair):
            candidates = []
            if q is not None:
                parts = proposals(q, a.partitions, a.search_seed)
                candidates = net.predict(q, parts, beam=a.beam, top=a.top)
                if not candidates:
                    raise ValueError("Unable to predict despite a valid site")
                geometry(q, candidates)
            metrics = summarize_candidates(q, candidates, task, keep=False)
            results.append(
                dict(dataset=data, meta=obs["meta"], profile=profile, out=dict(mixed=metrics))
            )
    return {k: v["mixed"] for k, v in summarize(results).items()}


def train(a):
    snapshot = a.out / "restart.pt"
    if not a.resume and ((a.out / "mixed.jsonl").exists() or snapshot.exists()):
        raise ValueError("Use a new experiment folder")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    net, splits = initialize(a.init, a.device, not a.geometry_only, a.conditional, a.axis_support)
    rows = TrainRows(a.labels, a.data, splits, not a.no_cache, a.conditional)
    tasks = {k: task_for(k) for k in a.data}
    for v in rows.info.values():
        if v["header"]["partitions"] != a.partitions or v["header"]["seed"] != a.search_seed:
            raise ValueError("Proposal convention changed")
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(a).items()
        if k not in ("resume", "save_every")
    }
    print(
        "mixed model", options, "train queries before site filtering", len(rows.index), flush=True
    )
    source = digest(a.init)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    restart_options = dict(
        run=options,
        labels=rows.info,
        source=source,
        size=len(rows.index),
        version=MODEL_VERSION,
        interface=VERSION,
    )
    start_epoch, offset, count, step, elapsed, best = 1, 0, Counter(), 0, 0.0, -float("inf")
    if a.resume:
        start_epoch, offset, count, step, elapsed, best = restart(
            snapshot, restart_options, net, opt
        )
        print("restored epoch", start_epoch, "step", step, "next offset", offset, flush=True)
    for epoch in range(start_epoch, a.epochs + 1):
        net.train()
        start = time.monotonic()
        gen = rows.items(a.seed + epoch, offset)
        first_step = step + 1
        while batch := list(islice(gen, a.accumulate)):
            opt.zero_grad(set_to_none=True)
            for q, groups in batch:
                value, info = net.supervised(
                    q, groups, tuple_mix=1.0, tuple_power=a.power, tuple_penalty=a.penalty
                )
                (value / len(batch)).backward()
                count["samples"] += 1
                count["loss"] += float(value.detach())
                count["valid"] += info["valid"]
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            if step == first_step or step % 100 == 0:
                print(
                    "train",
                    epoch,
                    "step",
                    step,
                    "queries",
                    count["samples"],
                    "loss",
                    round(count["loss"] / count["samples"], 5),
                    "norm",
                    round(float(norm), 4),
                    "seconds",
                    round(elapsed + time.monotonic() - start, 1),
                    *current_memory(),
                    flush=True,
                )
            if a.save_every and (step == first_step or step % a.save_every == 0):
                save_restart(
                    snapshot,
                    restart_options,
                    net,
                    opt,
                    epoch,
                    rows.offset,
                    count,
                    step,
                    elapsed + time.monotonic() - start,
                    False,
                )
        if not count["valid"]:
            raise ValueError("No feasible training examples")
        train_time = elapsed + time.monotonic() - start
        if a.save_every:
            save_restart(
                snapshot,
                restart_options,
                net,
                opt,
                epoch,
                rows.offset,
                count,
                step,
                train_time,
                True,
            )
        val = validate_net(net, tasks, splits, a)
        score = float(np.mean([val[d + "/all"]["combined"]["beam"] for d in a.data]))
        matched = None
        if a.conditional:
            matched = validate_net(net, {k: task_for(k, True) for k in a.data}, splits, a)
            # Weight the two datasets and force regimes equally after taking
            # log(1+rho), since nominal 80 N scores can be several times higher.
            score = float(
                np.mean(
                    [
                        np.log1p(t[d + "/all"]["combined"]["beam"])
                        for t in (val, matched)
                        for d in a.data
                    ]
                )
            )
        count["loss"] /= count["samples"]
        row = dict(
            epoch=epoch,
            train=count,
            validation=val,
            matched=matched,
            score=score,
            seconds=round(elapsed + time.monotonic() - start, 1),
            train_s=round(train_time, 1),
        )
        state = dict(
            schema=VERSION,
            model_version=MODEL_VERSION,
            model=net.state_dict(),
            metrics=row,
            splits=splits,
            tasks=tasks,
            mechanics=net.mechanics,
            conditional=net.conditional,
            axis_support=net.axis_support,
            source=source,
            labels=rows.info,
            options=options,
        )
        for name in (["mixed.pt", "mixed.best.pt"] if score > best else ["mixed.pt"]):
            write_atomic(a.out / name, lambda stream: torch.save(state, stream))
        append_epoch(a.out / "mixed.jsonl", row)
        print("epoch", epoch, "score", score, "seconds", row["seconds"], flush=True)
        for k, v in val.items():
            print(k, v["combined"], flush=True)
        best = max(best, score)
        offset, count, step, elapsed = 0, Counter(), 0, 0.0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, default=RUN / "labels")
    p.add_argument("--data", nargs="+", choices=["hot3d", "arctic"], default=["hot3d", "arctic"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, default=ROOT / "runs/arctic_study/transfer/fit.best.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.00005)
    p.add_argument("--accumulate", type=int, default=8)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--search-seed", type=int, default=3)
    p.add_argument("--partitions", type=int, default=8)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--geometry-only", action="store_true")
    p.add_argument(
        "--axis-support", action="store_true", help="Include pad and hinge moment constraints"
    )
    p.add_argument(
        "--conditional",
        action="store_true",
        help="Alternate full and low closing budgets and train on metric proximity",
    )
    p.add_argument("--no-cache", action="store_true")
    p.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Keep a restart snapshot every N optimizer updates",
    )
    p.add_argument(
        "--resume", action="store_true", help="Resume from restart.pt in the same output directory"
    )
    p.add_argument("--power", type=float, default=4.0)
    p.add_argument("--penalty", type=float, default=8.0)
    args = p.parse_args()
    if (
        min(args.accumulate, args.epochs, args.lr, args.partitions, args.beam, args.top, args.power)
        <= 0
        or args.penalty < 0
        or args.save_every < 0
        or (args.resume and not args.save_every)
        or (args.axis_support and args.geometry_only)
        or len(set(args.data)) != len(args.data)
    ):
        p.error("Invalid mixed model parameters")
    train(args)
