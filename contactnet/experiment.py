"""Training, offline label generation and independent candidate evaluation."""

import json
from hashlib import sha256
import time
from contextlib import nullcontext
from multiprocessing import get_context
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .data import key, observation, examples, example_keys, split_paths, shuffled, NORMAL_WEIGHT
from .model import ContactNet, batch_inputs, MODEL_VERSION
from .teacher import condition, proposals, label_job, score, validate, LABEL_VERSION
from .fit_restart import write_atomic, append_epoch, save_restart, restart, current_memory


def create_model(args):
    relational = getattr(args, "relational", False)
    closure = getattr(args, "closure", False)
    lookahead = getattr(args, "lookahead", False)
    partition_mechanics = getattr(args, "partition_mechanics", False)
    articulated = getattr(args, "articulated", False)
    round_axes = getattr(args, "round_axes", False)
    checkpoint = None
    if args.init:
        checkpoint = torch.load(args.init, map_location=args.device, weights_only=True)
        if args.command == "predict" and checkpoint.get("options", {}).get("command") != "fit":
            raise ValueError("Prediction requires fit.pt with supervised PRN/CAN weights")
        if checkpoint.get("model_version") != MODEL_VERSION:
            raise ValueError("Old contact features or architecture. Use a v2 checkpoint.")
        if checkpoint["split"] != split_spec(args):
            if not (
                getattr(args, "from_hot3d", False)
                and args.command == "fit"
                and articulated
                and split_spec(args) == dict(val_people=["s05"], val_objects=[])
                and all(name.startswith("P") for name in checkpoint["split"]["val_people"])
                and not checkpoint.get("articulated", False)
            ):
                raise ValueError("Use the same participant/object split as the checkpoint")
        relational = relational or checkpoint.get("relational", False)
        closure = closure or checkpoint.get("closure", False)
        lookahead = lookahead or checkpoint.get("lookahead", False)
        partition_mechanics = partition_mechanics or checkpoint.get("partition_mechanics", False)
        articulated = articulated or checkpoint.get("articulated", False)
        round_axes = round_axes or checkpoint.get("round_axes", False)
    if round_axes:
        from .axis_decoder import AxisDecoder

        if articulated:
            raise ValueError("Round-tip axes require a rigid task")
        if checkpoint and args.command == "predict" and not checkpoint.get("round_axes", False):
            raise ValueError("Use a trained axis checkpoint for prediction")
        net = AxisDecoder(partition_mechanics=partition_mechanics).to(args.device)
        relational = closure = lookahead = True
    else:
        net = ContactNet(
            relational=relational,
            closure=closure,
            lookahead=lookahead,
            partition_mechanics=partition_mechanics,
            articulated=articulated,
        ).to(args.device)
    if checkpoint is not None:
        if (
            (relational and not checkpoint.get("relational", False))
            or (closure and not checkpoint.get("closure", False))
            or (lookahead and not checkpoint.get("lookahead", False))
            or (partition_mechanics and not checkpoint.get("partition_mechanics", False))
            or (articulated and not checkpoint.get("articulated", False))
            or (round_axes and not checkpoint.get("round_axes", False))
        ):
            weights = net.state_dict()
            old = checkpoint["model"]
            if round_axes and not checkpoint.get("round_axes", False):
                # Move the existing completion and preview weights inside
                # their base paths. The two new paths start at exactly zero.
                old = {
                    k.replace("complete.", "complete.base.", 1).replace(
                        "preview.", "preview.base.", 1
                    ): v
                    for k, v in old.items()
                }
            weights.update(old)
            net.load_state_dict(weights)
        else:
            net.load_state_dict(checkpoint["model"])
    return net


def split_spec(args):
    spec = dict(val_people=sorted(args.val_people), val_objects=sorted(args.val_objects))
    if args.test_people:
        spec.update(test_people=sorted(args.test_people), test_objects=sorted(args.test_objects))
    return spec


def dev_paths(args):
    paths = split_paths(args.data, args.val_people, args.test_people)
    print("클립 수", {k: len(v) for k, v in paths.items()})
    paths.pop("test", None)
    return paths


def selection_objects(args, split):
    if split == "test":
        return args.test_objects
    return args.val_objects if split == "val" else args.val_objects + args.test_objects


def option_record(args):
    return {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("resume", "save_every")
        and not (k in ("round_axes", "metric_targets") and not v)
    }


def snapshot(args, net, epoch, metrics, details, best=False, source=None):
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / f"{args.command}.pt"
    options = option_record(args)
    state = dict(
        model_version=MODEL_VERSION,
        relational=net.relational,
        closure=net.closure,
        lookahead=net.lookahead,
        partition_mechanics=net.partition_mechanics,
        round_axes=getattr(net, "round_axes", False),
        articulated=net.articulated,
        model=net.state_dict(),
        epoch=epoch,
        metrics=metrics,
        options=options,
        split=split_spec(args),
        details=details,
    )
    if source is not None:
        state["source"] = source
    write_atomic(path, lambda stream: torch.save(state, stream))
    if best:
        write_atomic(args.out / f"{args.command}.best.pt", lambda stream: torch.save(state, stream))
    append_epoch(
        args.out / f"{args.command}.jsonl", dict(epoch=epoch, metrics=metrics, options=options)
    )
    print(f"epoch {epoch} | {metrics} | {path}", flush=True)


def update(opt, net, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()


def ensure_nonempty(count, split):
    if not count:
        raise ValueError(f"No {split} observations. Check split, hand mode and stride.")


def shape_batches(items, batch):
    """Keep the two scene sizes separate without padding link-specific patch targets."""
    queues = {}
    for ex in items:
        n = len(ex["inputs"]["active"])
        group = queues.setdefault(n, [])
        group.append(ex)
        if len(group) == batch:
            yield group
            queues[n] = []
    yield from (v for v in queues.values() if v)


def pretrain(args):
    args.articulated = args.mode in {"arctic-mixed", "arctic-hinge"}
    net = create_model(args)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    paths = dev_paths(args)
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        metrics = {}
        for split, files in paths.items():
            training = split == "train"
            net.train(training)
            seed = args.seed + epoch if training else args.seed
            rng = np.random.default_rng(seed)
            items = examples(
                args.data,
                files,
                not training,
                selection_objects(args, split),
                args.mode,
                args.stride,
                seed,
                min_units=args.min_units,
            )
            items = shuffled(items, args.shuffle_buffer, seed)
            batches = shape_batches(items, args.batch)
            count, total, hits = 0, 0.0, 0.0
            steps = args.steps if training else args.val_steps
            step = 0
            while not steps or step < steps:
                chunk = next(batches, None)
                if not chunk:
                    break
                b = batch_inputs(chunk, args.device)
                targets = [rng.choice(np.flatnonzero(o["inputs"]["active"])) for o in chunk]
                with torch.set_grad_enabled(training):
                    loss, hit = net.masked_loss(b, torch.tensor(targets, device=args.device))
                    if training:
                        update(opt, net, loss)
                count += len(chunk)
                total += loss.item() * len(chunk)
                hits += hit.item() * len(chunk)
                step += 1
                if step == 1 or step % 100 == 0:
                    print(f"{split} step {step} | loss {total/count:.4f} | hit@5 {hits/count:.3f}")
            ensure_nonempty(count, split)
            metrics[split] = dict(samples=count, loss=total / count, hit5=hits / count)
        val_loss = metrics["val"]["loss"]
        snapshot(
            args,
            net,
            epoch,
            metrics,
            dict(objective="masked_slot_to_patch", paths=paths),
            best=val_loss < best_loss,
        )
        best_loss = min(val_loss, best_loss)


def load_task(path):
    task = json.loads(path.read_text())
    validate(task)
    return task


def generate(args):
    task = load_task(args.task)
    paths = dev_paths(args)
    args.out.mkdir(exist_ok=True, parents=True)
    config = dict(
        version=LABEL_VERSION,
        normal_weight=NORMAL_WEIGHT,
        task=task,
        split=split_spec(args),
        seed=args.seed,
        partitions=args.partitions,
        trials=args.trials,
        stride=args.stride,
        mode=args.mode,
        min_units=args.min_units,
        per_clip=args.per_clip,
    )
    if args.mode.startswith("arctic-"):
        config.update(
            dataset="arctic_p1", per_clip_per_scene=args.mode == "arctic-mixed", scene_version=1
        )
        if args.mode != "arctic-single" and "joint" not in task:
            raise ValueError("Use the articulated task for the two-link observations")
    print("교사 설정", config)
    for split, files in paths.items():
        val = split == "val"
        goal = args.val_samples if val else args.samples
        gen = example_keys(
            args.data,
            files,
            val,
            selection_objects(args, split),
            args.mode,
            args.stride,
            args.seed,
            args.min_units,
            args.per_clip,
        )
        output = args.out / f"{split}.jsonl"
        tmp = output.with_suffix(".tmp")
        counter = Counter()
        jobs = ((args.data, item, config) for item in gen)
        scope = get_context("spawn").Pool(args.workers) if args.workers > 1 else nullcontext()
        with tmp.open("w") as stream, scope as pool:
            stream.write(json.dumps(config) + "\n")
            results = pool.imap(label_job, jobs) if pool else map(label_job, jobs)
            for records in results:
                for record in records:
                    profile = record["profile"]
                    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                    counter[profile] += 1
                    if any(t["feasible"] for c in record["candidates"] for t in c["tuples"]):
                        counter[profile + "_feasible"] += 1
                if records:
                    counter["examples"] += 1
                    if counter["examples"] % 20 == 0:
                        print(split, dict(counter))
                    if goal and counter["examples"] >= goal:
                        break
        ensure_nonempty(counter["examples"], split)
        tmp.replace(output)
        print(split, output, dict(counter))


def labeled(args, split, seed, cache=None, offset=0):
    path = args.labels / f"{split}.jsonl"
    with path.open("rb") as f:
        header = json.loads(f.readline())
        if split_spec(args) != header["split"]:
            raise ValueError("Participant/object split differs from teacher labels")
        positions = []
        while True:
            pos = f.tell()
            if not f.readline():
                break
            positions.append(pos)
        if seed is not None:
            np.random.default_rng(seed).shuffle(positions)
        if not 0 <= offset <= len(positions):
            raise ValueError("Invalid row offset")
        for pos in positions[offset:]:
            if cache is not None and (split, pos) in cache:
                yield cache[split, pos]
                continue
            f.seek(pos)
            row = json.loads(f.readline())
            scene_key = ("scene", split, key(row["meta"]))
            obs = cache.get(scene_key) if cache is not None else None
            if obs is None:
                obs = observation(args.data, key(row["meta"]))
            if obs["meta"] != row["meta"]:
                raise ValueError("Source clip or surface has changed. Regenerate labels.")
            if (obs["meta"]["participant"] in args.val_people) != (split == "val"):
                raise ValueError("Participant leakage")
            if (
                obs["meta"]["participant"] in args.test_people
                or obs["meta"]["object_id"] in args.test_objects
            ):
                raise ValueError("Test leakage")
            if args.val_objects and (obs["meta"]["object_id"] in args.val_objects) != (
                split == "val"
            ):
                raise ValueError("Object leakage")
            q = condition(obs, header["task"], row["profile"])
            if cache is not None:
                # Profiles share all observed geometry, not the requested
                # capability or its targets. Most site tensors are identically zero.
                if not q["sites"]:
                    k = ("zero_sites", q["site_features"].shape)
                    q["site_features"] = cache.setdefault(k, q["site_features"])
                cache.setdefault(scene_key, q)
                cache[split, pos] = (q, row["candidates"])
            yield q, row["candidates"]


@torch.no_grad()
def evaluate_query(net, q, config, top, beam):
    """Rebuild candidates from observables. Every query counts, even if its teacher failed."""
    parts = proposals(q, config["partitions"], config["seed"])
    candidates = net.predict(q, parts, beam=beam, top=top)
    memo = {}
    for c in candidates:
        anchor = tuple(c["anchors"])
        if anchor not in memo:
            memo[anchor] = score(q, anchor, config["task"], c.get("part"))
    first = memo[tuple(candidates[0]["anchors"])] if candidates else None
    best = max((v for v in memo.values() if v is not None), default=None)
    return dict(
        queries=1,
        top_feasible=int(first is not None),
        top_rho_sum=first or 0.0,
        unique_sets=len({tuple(sorted(k)) for k in memo}) if "G" not in q["profile"] else len(memo),
        beam_feasible=int(best is not None),
        beam_positive=int(best is not None and best > 0),
        best_rho_sum=best or 0.0,
    )


def summarize_decoded(count):
    n = count["queries"]
    feasible = count["beam_feasible"]
    return dict(
        queries=n,
        top1_feasible_rate=count["top_feasible"] / n,
        top1_rho_all=count["top_rho_sum"] / n,
        beam_rho_all=count["best_rho_sum"] / n,
        mean_unique_sets=count["unique_sets"] / n,
        beam_feasible_rate=feasible / n,
        beam_positive_rate=count["beam_positive"] / n,
        mean_best_rho_if_feasible=count["best_rho_sum"] / feasible if feasible else None,
    )


def fit(args):
    for _ in fit_batches(args):
        pass


def fit_batches(args):
    """Run the unmodified single-model loop with a pause point after each batch.

    A paired comparison can share one memory allocator and one device context.
    Wall time spent outside this generator is excluded from per-model logging.
    """
    with (args.labels / "train.jsonl").open() as f:
        config = json.loads(f.readline())
    with (args.labels / "val.jsonl").open() as f:
        if config != json.loads(f.readline()):
            raise ValueError("Train and validation label conventions differ")
    if config.get("version") != LABEL_VERSION or config.get("normal_weight") != NORMAL_WEIGHT:
        raise ValueError(
            "Regenerate teacher labels for the current contact geometry and search protocol"
        )
    validate(config["task"])
    args.articulated = config.get("dataset") == "arctic_p1"
    if getattr(args, "from_hot3d", False) and not (args.articulated and args.init):
        raise ValueError("--from-hot3d needs the original HOT3D model and ARCTIC labels")
    if getattr(args, "from_hot3d", False):
        source = torch.load(args.init, map_location="cpu", weights_only=True)
        if (
            source["options"]["command"] != "fit"
            or source["details"].get("dataset")
            or not source["split"].get("val_people")
            or not all(x.startswith("P") for x in source["split"]["val_people"])
        ):
            raise ValueError("Use a supervised HOT3D source with a disjoint split")
        args.source_hot3d = dict(
            config=source["details"],
            epoch=source["epoch"],
            sha256=sha256(args.init.read_bytes()).hexdigest(),
        )
        del source
    net = create_model(args)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    cache = {} if args.cache_inputs else None
    best_score = -np.inf
    frequency = getattr(args, "save_every", 0)
    checkpoint = args.out / "restart.pt"
    start_epoch, offset, seen, previous_step, elapsed = 1, 0, Counter(), 0, 0.0
    source = None
    if frequency:
        args.out.mkdir(exist_ok=True, parents=True)
        if not args.resume and (checkpoint.exists() or (args.out / "fit.jsonl").exists()):
            raise ValueError("Use a fresh output directory or resume the existing fit")

        def fingerprint(path):
            h = sha256()
            with path.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    h.update(chunk)
            return h.hexdigest()

        labels = {s: fingerprint(args.labels / (s + ".jsonl")) for s in ("train", "val")}
        with (args.labels / "train.jsonl").open("rb") as f:
            size = sum(1 for _ in f) - 1
        source = fingerprint(args.init) if args.init else "scratch"
        opts = dict(
            run=option_record(args),
            labels=labels,
            source=source,
            size=min(size, args.steps or size),
            version=MODEL_VERSION,
        )
        if args.resume:
            start_epoch, offset, seen, previous_step, elapsed, best_score = restart(
                checkpoint, opts, net, opt, kind="fit"
            )
            print(
                "restored epoch", start_epoch, "step", previous_step, "offset", offset, flush=True
            )
    for epoch in range(start_epoch, args.epochs + 1):
        start = time.monotonic()
        metrics = {}
        for split in ("train", "val"):
            training = split == "train"
            net.train(training)
            total = seen if training else Counter()
            decoded = {}
            scenes = {}
            gen = labeled(
                args,
                split,
                args.seed + epoch if training else None,
                cache,
                offset if training else 0,
            )
            steps = args.steps if training else args.val_steps
            items = islice(gen, None if not steps else steps - (offset if training else 0))
            batches = previous_step if training else 0
            first_step = batches + 1
            while chunk := list(islice(items, args.accumulate if training else 1)):
                if training:
                    opt.zero_grad(set_to_none=True)
                for q, rows in chunk:
                    with torch.set_grad_enabled(training):
                        loss, info = net.supervised(
                            q,
                            rows,
                            args.tuple_mix,
                            args.tuple_power,
                            args.tuple_penalty,
                            metric_targets=getattr(args, "metric_targets", False),
                        )
                        if training:
                            (loss / len(chunk)).backward()
                        else:
                            counts = decoded.setdefault(q["profile"], Counter())
                            result = evaluate_query(net, q, config, args.top, args.beam)
                            counts.update(result)
                            if "scene" in q["meta"]:
                                by_profile = scenes.setdefault(q["meta"]["scene"], {})
                                by_profile.setdefault(q["profile"], Counter()).update(result)
                    total["samples"] += 1
                    total["loss"] += loss.item()
                    total.update({k: float(v) for k, v in info.items()})
                if training:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                batches += 1
                if batches == first_step or batches % 100 == 0:
                    print(
                        split,
                        epoch,
                        "step",
                        batches,
                        "queries",
                        total["samples"],
                        "loss",
                        total["loss"] / total["samples"],
                        "elapsed",
                        round(elapsed + time.monotonic() - start, 1),
                        *current_memory(),
                        flush=True,
                    )
                if training and frequency and (batches == first_step or batches % frequency == 0):
                    save_restart(
                        checkpoint,
                        opts,
                        net,
                        opt,
                        epoch,
                        total["samples"],
                        total,
                        batches,
                        elapsed + time.monotonic() - start,
                        False,
                    )
                paused = time.monotonic()
                yield split, epoch, batches
                start += time.monotonic() - paused
            ensure_nonempty(total["samples"], split)
            if training and frequency:
                if total["samples"] != opts["size"]:
                    raise ValueError("Label count changed")
                save_restart(
                    checkpoint,
                    opts,
                    net,
                    opt,
                    epoch,
                    total["samples"],
                    total,
                    batches,
                    elapsed + time.monotonic() - start,
                    True,
                )
            if training and not total["valid"]:
                raise ValueError(f"No feasible tuples in {split}. Cannot evaluate PRN/CAN.")
            metrics[split] = {
                k: total[k] / total["valid"] if total["valid"] else None
                for k in (
                    "can",
                    "prn",
                    "teacher_partition_regret",
                    "teacher_partition_top_feasible",
                )
            }
            metrics[split].update(
                loss=total["loss"] / total["samples"],
                samples=total["samples"],
                valid=total["valid"],
            )
            if not training:
                metrics[split]["decoded"] = {k: summarize_decoded(v) for k, v in decoded.items()}
                if scenes:
                    metrics[split]["scenes"] = {
                        s: {k: summarize_decoded(v) for k, v in by_p.items()}
                        for s, by_p in scenes.items()
                    }
        selection = float(np.mean([x["beam_rho_all"] for x in metrics["val"]["decoded"].values()]))
        metrics["score"] = selection
        metrics["seconds"] = round(elapsed + time.monotonic() - start, 1)
        snapshot(args, net, epoch, metrics, config, best=selection > best_score, source=source)
        best_score = max(best_score, selection)
        offset, seen, previous_step, elapsed = 0, Counter(), 0, 0.0
