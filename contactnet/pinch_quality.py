"""Estimate fixed-anchor ρ for the two 2F-85 closing budgets. No labels enter inference."""

from collections import defaultdict
from pathlib import Path
import argparse
import time
import json
import numpy as np
import torch
from torch import nn, Tensor
import torch.nn.functional as F

from .data import observation, key
from .pinch import ROOT, attach, digest, registry, task_for
from .pinch_teacher import RUN, check_split, header, enrichment
from .quality import describe, hinge_input, TupleScorer, loss_fn

SCHEMA = "dual-pinch-scorer-1"
CACHED = RUN / "features"


def components(obs, pair, ids):
    lookup = np.full(len(obs["surf"]["xyz"]), -1, int)
    lookup[pair["anchor"]] = np.arange(len(pair["anchor"]))
    j = lookup[ids[:, 0]]
    if np.any(j < 0):
        raise ValueError("Not a valid grasp")
    # The two finger pads belong to the same link. For the second pad use
    # its actual point, not the first pad's moment arm.
    ix = np.column_stack((ids[:, 0], ids))
    p = obs["surf"]["xyz"][ix]
    n = obs["surf"]["normal"][ix]
    p[:, :2] = pair["xyz"][j]
    n[:, :2] = pair["normal"][j]
    h = hinge_input(obs, ix)
    if "joint" in obs:
        joint = obs["joint"]
        h[:, 1, :3] = np.cross(joint["axis"], p[:, 1] - joint["pivot"]) * h[:, 1, 6:7]
    R = pair["rotation"][j].astype("f")
    return p, n, h, R


def features(p, n, h, R, task):
    x, e = describe(p, n, task, "hinge", h)
    center = p[:, :2].mean(dim=1, keepdim=True)
    # Keep the two tool pads distinct from tips while maintaining
    # permutation equivariance over round tips and over the pad pair.
    local_p = (p - center) @ R
    local_n = n @ R
    pad = torch.zeros_like(n[:, :, :1])
    pad[:, :2] = 1.0
    width = (p[:, :1] - p[:, 1:2]).norm(dim=2, keepdim=True)
    radial = torch.linalg.vector_norm(local_p[:, :, [0, 2]], dim=2, keepdim=True)
    ax = local_p[:, :, 1:2]
    contact = torch.cat(
        (
            pad,
            local_p / 0.1,
            local_n,
            width.expand_as(pad) / 0.085,
            radial / 0.1,
            local_n[:, :, 1:2] * ax.sign(),
        ),
        dim=-1,
    )
    return torch.cat((x, contact), dim=-1), e


class TwoBudgets(TupleScorer):
    def __init__(self, dim):
        super().__init__(dim)
        self.out[-1] = nn.Linear(96, 4)

    def forward(self, x, edge):
        h = self.node(x)
        ne = self.edge(edge)
        send = h[:, None].expand(-1, h.shape[1], -1, -1)
        msg = self.incoming(torch.cat((send, ne), dim=-1))
        h = h + self.update(torch.cat((h, msg.mean(2), msg.amax(2)), dim=-1))
        raw = self.out(torch.cat((h.mean(1), h.amin(1), h.amax(1)), dim=-1))
        return raw[:, :2], F.softplus(raw[:, 2:])

    def objective(self, x, e, y):
        a, b = self(x, e)
        v = self.utility(a, b)
        order = (v[:, 1] - v[:, 0]).clamp_min(0.0).mean()
        return (
            0.5 * (loss_fn(a[:, 0], b[:, 0], y[:, 0]) + loss_fn(a[:, 1], b[:, 1], y[:, 1]))
            + 0.1 * order
        )


def file_info(data, split, src):
    with src.open() as f:
        cfg = json.loads(next(f))
    expected = header(data, split, cfg["partitions"], cfg["trials"], cfg["seed"])
    expected.update(matched_task=task_for(data, True), source_sha=digest(RUN / "labels" / src.name))
    expected.update(enrichment(cfg, src, split))
    if cfg != expected:
        raise ValueError("Incompatible physical model or source split")
    return dict(
        schema=SCHEMA,
        sha256=digest(src),
        dataset=data,
        split=split,
        task=cfg["task"],
        matched=cfg["matched_task"],
    )


def pack(data, split, source, dest):
    src = source / f"{data}_{split}.jsonl"
    meta = file_info(data, split, src)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / (src.stem + ".pt")
    if target.exists():
        old = torch.load(target, weights_only=True, map_location="cpu", mmap=True)
        if old["meta"] != meta:
            raise ValueError("Mismatched packed labels")
        print("cached", target, flush=True)
        return
    hd, records = registry(data, split)
    start = time.monotonic()
    grouped = defaultdict(list)
    with src.open() as f:
        next(f)
        for i, (k, record) in enumerate(records.items()):
            obs = observation(ROOT / "processed" / data, k)
            check_split(obs["meta"], hd)
            pair = attach(obs, hd, record)
            for profile in meta["task"]["mixed_profiles"]:
                row = json.loads(next(f))
                if row["meta"] != obs["meta"] or row["profile"] != profile:
                    raise ValueError("Incorrect scene or profile")
                if pair is None:
                    if row["candidates"]:
                        raise ValueError("Gripper unavailable")
                    continue
                tuples = [t for g in row["candidates"] for t in g["tuples"]]
                ids = np.asarray([t["anchors"] for t in tuples])
                y = np.array(
                    [
                        [t[v] if t[v] is not None else -1.0 for v in ("rho", "matched_rho")]
                        for t in tuples
                    ],
                    np.float32,
                )
                if np.any(y[:, 0] + 1.0e-5 < y[:, 1]):
                    raise ValueError("Non-monotonic capacity")
                grouped[profile].append((*components(obs, pair, ids), y, np.full(len(y), i)))
        if next(f, None) is not None:
            raise ValueError("Extra rows")
    packed = {}
    task = task_for("arctic")
    if any(meta["task"][k] != task[k] for k in ("ED", "w_ext", "normal_cap_n", "mu")):
        raise ValueError("Cannot combine task conventions")
    for p, rows in grouped.items():
        xyz, n, h, R, y, groups = [torch.from_numpy(np.concatenate(a)) for a in zip(*rows)]
        pieces = []
        for j in range(0, len(y), 4096):
            ix = slice(j, j + 4096)
            pieces.append(features(xyz[ix], n[ix], h[ix], R[ix], task))
        x, e = map(torch.cat, zip(*pieces))
        if not x.isfinite().all() or not e.isfinite().all():
            raise ValueError("Nonfinite inputs")
        packed[p] = (x, e, y, groups)
        print(data, split, p, x.shape, round(time.monotonic() - start, 2), flush=True)
    tmp = target.with_suffix(".tmp")
    torch.save(dict(meta=meta, packed=packed), tmp)
    tmp.replace(target)


def load_packed(folder, source, split, device):
    result = {}
    for data in ("hot3d", "arctic"):
        src = source / f"{data}_{split}.jsonl"
        target = folder / (src.stem + ".pt")
        loaded = torch.load(target, weights_only=True, map_location="cpu", mmap=True)
        if loaded["meta"] != file_info(data, split, src):
            raise ValueError("Stale features")
        for p, (x, e, y, groups) in loaded["packed"].items():
            result[data + "/" + p] = (x.to(device), e.to(device), y.to(device), groups.numpy())
    return result


@torch.no_grad()
def evaluate(net, packed):
    net.eval()
    results = {}
    for k, (x, e, y, ids) in packed.items():
        pred = torch.cat(
            [net.utility(*net(x[i : i + 2048], e[i : i + 2048])) for i in range(0, len(y), 2048)]
        )
        y = y.detach().cpu().numpy()
        pred = pred.cpu().numpy()
        bounds = np.flatnonzero(np.r_[True, np.diff(ids) != 0, True])
        results[k] = {}
        for j, limit in enumerate(("full", "matched")):
            target = y[:, j].clip(min=0)
            first = [a + np.argmax(pred[a:b, j]) for a, b in zip(bounds, bounds[1:])]
            results[k][limit] = dict(
                n=len(y),
                available=len(first),
                pearson=float(np.corrcoef(target, pred[:, j])[0, 1]),
                mae=float(abs(target - pred[:, j]).mean()),
                support=float((y[first, j] >= 0).mean()),
                rho=float(target[first].mean()),
            )
    return results


def train(a):
    if (a.out / "score.jsonl").exists():
        raise ValueError("Use a new output")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train = load_packed(a.features, a.labels, "train", a.device)
    val = load_packed(a.features, a.labels, "val", a.device)
    dim = next(iter(train.values()))[0].shape[-1]
    net = TwoBudgets(dim).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.00005)
    a.out.mkdir(exist_ok=True, parents=True)
    best = -1.0
    for epoch in range(1, a.epochs + 1):
        net.train()
        start = time.monotonic()
        batches = [
            (key, ix)
            for key, (x, _, _, _) in train.items()
            for ix in torch.randperm(len(x), device=a.device).split(1024)
        ]
        rng.shuffle(batches)
        losses = []
        for i, (key, idx) in enumerate(batches, 1):
            x, e, y, _ = train[key]
            opt.zero_grad(set_to_none=True)
            loss = net.objective(x[idx], e[idx], y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if epoch == 1 and i == 1:
                print("train step 1 loss", float(loss.detach()), flush=True)
        scheduler.step()
        stats = evaluate(net, val)
        score = float(np.mean([np.log1p(v["rho"]) for r in stats.values() for v in r.values()]))
        rec = dict(
            epoch=epoch,
            seconds=round(time.monotonic() - start, 2),
            train=float(torch.stack(losses).mean()),
            score=score,
            val=stats,
        )
        print(epoch, rec["train"], score, rec["seconds"], flush=True)
        with (a.out / "score.jsonl").open("a") as f:
            f.write(json.dumps(rec, allow_nan=False) + "\n")
        if score > best:
            state = dict(
                schema=SCHEMA,
                dim=dim,
                seed=a.seed,
                model=net.state_dict(),
                metrics=rec,
                tasks=[task_for(d, equal) for d in ("hot3d", "arctic") for equal in (False, True)],
                sources={d: digest(a.labels / f"{d}_train.jsonl") for d in ("hot3d", "arctic")},
            )
            torch.save(state, a.out / "score.tmp")
            (a.out / "score.tmp").replace(a.out / "score.best.pt")
            best = score


def load_scorer(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != SCHEMA or state["tasks"] != [
        task_for(d, e) for d in ("hot3d", "arctic") for e in (False, True)
    ]:
        raise ValueError("Mixed scorer and task differ")
    net = TwoBudgets(state["dim"])
    net.load_state_dict(state["model"])
    return net.to(device).eval()


@torch.no_grad()
def estimate(net, q, candidates):
    if not candidates:
        return
    ix = np.asarray([c["anchors"] for c in candidates])
    device = next(net.parameters()).device
    values = [torch.as_tensor(v, device=device) for v in components(q, q["pinch"], ix)]
    x, e = features(*values, task_for("arctic"))
    utility = net.utility(*net(x, e)).tolist()
    for c, (full, low) in zip(candidates, utility):
        c.update(full=full, low=low)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["pack", "train"])
    p.add_argument("--labels", type=Path, default=RUN / "dual")
    p.add_argument("--features", type=Path, default=CACHED)
    p.add_argument("--data", nargs="+", default=["hot3d", "arctic"], choices=["hot3d", "arctic"])
    p.add_argument("--split", nargs="+", default=["train", "val"], choices=["train", "val"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=RUN / "quality")
    a = p.parse_args()
    if a.mode == "pack":
        for d in a.data:
            for split in a.split:
                pack(d, split, a.labels, a.features)
    else:
        train(a)
