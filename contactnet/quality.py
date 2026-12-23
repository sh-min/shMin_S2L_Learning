"""Learned ranking of complete point-contact tuples. LP scores only enter as labels."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import surface, observation, key
from .teacher import validate, LABEL_VERSION
from .moment import round_tip_axes

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1


def physics(task, mode="mechanics"):
    validate(task)
    if ("joint" in task) != (mode == "hinge"):
        raise ValueError("Use a dedicated hinge scorer with its matching joint task")
    if any(set(p) != {"P"} for p in task["profiles"]):
        raise ValueError("Tuple scorer currently supports point contacts only")
    return {
        k: task[k] for k in ("mu", "normal_cap_n", "w_ext", "ED", "profiles", "joint") if k in task
    }


def hinge_input(q, ids):
    """Coefficients of the axial moment equation in SI, from the observed link assignment."""
    geometry = np.zeros((*ids.shape, 7), np.float32)
    if "joint" not in q:
        # The single-link subset has no other contacted body.
        geometry[:, :, 6] = -1.0
        return geometry
    joint = q["joint"]
    axis, pivot = joint["axis"], joint["pivot"]
    top = q["point_link"][ids]
    geometry[:, :, :3] = np.cross(axis, q["surf"]["xyz"][ids] - pivot) * top[:, :, None]
    geometry[:, :, 3:6] = 0.5 * np.cross(axis, joint["centers"][1] - pivot)
    geometry[:, :, 6] = top
    return geometry


def tuples(root, labels, split):
    """Read only the point contacts and offline solver outcomes. Preserve grouping per query."""
    grouped = {}
    with (labels / f"{split}.jsonl").open() as stream:
        config = json.loads(next(stream))
        spec = config["split"]
        if config["version"] != LABEL_VERSION:
            raise ValueError("Regenerate labels with current search version")
        for i, line in enumerate(stream):
            row = json.loads(line)
            meta = row["meta"]
            oid, pid = meta["object_id"], meta["participant"]
            if (spec["val_objects"] and (oid in spec["val_objects"]) != (split == "val")) or (
                pid in spec["val_people"]
            ) != (split == "val"):
                raise ValueError("Incorrect split in teacher file")
            if oid in spec.get("test_objects", []) or pid in spec.get("test_people", []):
                raise ValueError("Test example in development data")
            hinged = "joint" in config["task"]
            if hinged:
                obs = observation(root, key(meta))
                if obs["meta"] != meta or meta.get("split") != split:
                    raise ValueError("ARCTIC observation no longer matches labels")
                s = obs["surf"]
            else:
                s = surface(root / "objects" / f"obj_{oid:06d}.npz")
            if s["fingerprint"] != meta["surface"]:
                raise ValueError("Surface changed")
            entries = [t for group in row["candidates"] for t in group["tuples"]]
            ids = np.array([t["anchors"] for t in entries])
            margin = np.array([t["rho"] if t["feasible"] else -1.0 for t in entries], np.float32)
            fields = [s["xyz"][ids], s["normal"][ids], margin, np.full(len(ids), i)]
            if hinged:
                fields.append(hinge_input(obs, ids))
            group = grouped.setdefault(row["profile"], [[] for _ in fields])
            for seq, x in zip(group, fields, strict=True):
                seq.append(x)
    return config, {k: [np.concatenate(x) for x in v] for k, v in grouped.items()}


def describe(p, n, task, mode="mechanics", hinge_features=None):
    """Permutation-equivariant node and edge descriptors for fixed-capacity point contacts.

    Use an affine wrench distribution to obtain features. There is no feasibility
    check, iterative solve, or LP label in these inputs. Predictions need LP verification.
    """
    batch, count, _ = p.shape
    center = p.mean(dim=1, keepdim=True)
    r = p - center
    length = r.norm(dim=-1).amax(dim=1).clamp_min(1.0e-4)[:, None, None]
    if mode not in {"mechanics", "geometry", "closure", "hinge", "pair_axes", "closure_box"}:
        raise ValueError(mode)
    if mode not in {"closure", "closure_box"}:
        delta = p[:, None, :, :] - p[:, :, None, :]
        d = delta.norm(dim=-1, keepdim=True)
        u = delta / d.clamp_min(1.0e-6)
        pair = torch.cat(
            (
                d / length[:, None],
                (u * n[:, :, None]).sum(-1, True),
                (-u * n[:, None]).sum(-1, True),
                (n[:, :, None] * n[:, None]).sum(-1, True),
                (u * torch.cross(n[:, :, None], n[:, None], dim=-1)).sum(-1, True),
            ),
            -1,
        )
        per_point = [
            p / 0.15,
            n,
            r / length,
            (length / 0.1).expand(-1, count, -1),
            torch.ones_like(n[:, :, :1]) * (count - 3),
        ]
        if mode == "geometry":
            return torch.cat(per_point, -1), pair
        if mode == "pair_axes":
            pair = torch.cat((pair, round_tip_axes(p, n, task)[0]), dim=-1)
    # Minimum-norm force for the requested wrench is f_i=F/M + omega x r_i.
    # Regularizing the small inertia tensor keeps descriptors finite near collinearity.
    v = r / length
    gram = v.transpose(1, 2) @ v
    eye = torch.eye(3, device=p.device, dtype=p.dtype)[None]
    inertia = (gram.diagonal(dim1=-1, dim2=-2).sum(1)[:, None, None] + 1.0e-4) * eye - gram
    # Closed form cofactor matrix for this positive-definite 3x3 matrix.
    a, b, c = inertia.unbind(1)
    cof = torch.stack(
        (torch.cross(b, c, dim=1), torch.cross(c, a, dim=1), torch.cross(a, b, dim=1)), 1
    )
    inv = cof / (a * cof[:, 0]).sum(-1).clamp_min(1.0e-8)[:, None, None]

    def distribute(tau, force):
        omega = (tau / length) @ inv
        return force[:, :, None, :] / count + torch.cross(
            omega[:, :, None, :], v[:, None, :, :], dim=-1
        )

    def internal(f):
        return f - distribute(torch.cross(r[:, None], f, dim=-1).sum(2), f.sum(2))

    def enforce_joint(row, required, target, preload):
        # A rank-one correction in the null space of the overall wrench map.
        direction = internal(row)
        gain = (row * direction).sum((2, 3), keepdim=True).clamp_min(1.0e-5)

        def correct(f, target):
            achieved = (row * f).sum((2, 3), keepdim=True)
            return f + direction * ((target - achieved) / gain)

        return correct(required, target), correct(preload[:, None], 0.0)[:, 0], direction[:, 0]

    # Unit normal preload projected to the space of self-equilibrated forces.
    preload = internal(n[:, None])[:, 0]

    def components(f):
        normal = (f * n[:, None]).sum(-1, keepdim=True)
        tangent = (f - normal * n[:, None]).norm(dim=-1, keepdim=True)
        slack = task["mu"] * normal - tangent
        return torch.cat((normal, tangent, slack), dim=-1)

    proj = components(preload[:, None])[:, 0]
    if mode in {"closure", "closure_box"}:
        # All candidate completions of a CAN prefix. The caller supplies the
        # normalized wrench and positions in the same centroid frame.
        tau, force = (task["w_ext"] / task["normal_cap_n"]).view(1, 1, 6).chunk(2, dim=-1)
        req = distribute(tau - torch.cross(center, force, dim=-1), force)
        if "hinge_row" in task:
            # Correct the minimum-norm forces in the free space of the six
            # rigid equations to approximate the seventh (hinge) balance.
            row = task["hinge_row"][:, None]
            target = (force * task["top_lever"]).sum()
            req, preload, _ = enforce_joint(row, req, target, preload)
            proj = components(preload[:, None])[:, 0]
        combined = components(req + 0.6 * preload[:, None])[:, 0]
        vi = torch.cat((proj, components(req)[:, 0], combined), dim=-1)
        closure = torch.cat((vi[:, -1], vi.amin(1), vi.mean(1), vi.amax(1)), dim=-1).clamp(-12, 12)
        if mode == "closure":
            return closure
        if "hinge_row" in task or "ED" not in task:
            raise ValueError("Box descriptors need rigid-body disturbance axes")
        from .box_features import summarize

        ed = torch.as_tensor(task["ED"], dtype=p.dtype, device=p.device)
        if ed.ndim != 2 or ed.shape[0] != 6:
            raise ValueError("Invalid disturbance matrix")
        moment, load = ed.T[None].chunk(2, dim=-1)
        response = distribute(moment - torch.cross(center, load, dim=-1), load)
        return closure, summarize(n, req[:, 0], preload, response, task["mu"])
    # Local response at nominal load and every vertex of the unit disturbance box.
    ed = p.new_tensor(task["ED"])
    dirs = p.new_tensor(list(product((-1.0, 1.0), repeat=ed.shape[1]))) @ ed.T
    targets = (p.new_tensor(task["w_ext"])[None] + F.pad(dirs, (0, 0, 1, 0))) / task["normal_cap_n"]
    tau, force = targets.chunk(2, dim=-1)
    req = distribute(tau[None] - torch.cross(center, force[None], dim=-1), force[None])
    if mode == "hinge":
        if (
            hinge_features is None
            or hinge_features.shape != (batch, count, 7)
            or "joint" not in task
        ):
            raise ValueError("Need per-point hinge geometry")
        arm = hinge_features[:, :, :3] / length
        lever = hinge_features[:, :, 3:6] / length
        target = (force[None] * lever[:, :1]).sum(-1)[:, :, None, None]
        req, preload, direction = enforce_joint(arm[:, None], req, target, preload)
        proj = components(preload[:, None])[:, 0]
        residual = ((req * arm[:, None]).sum((2, 3), keepdim=True) - target).abs()
        err = residual.amax(1).expand(-1, count, -1)
        per_point.extend((arm, lever, hinge_features[:, :, 6:], direction, err))
    per_point.extend((preload, proj))
    for candidate in (req, req + 0.6 * preload[:, None]):
        feat = components(candidate)
        per_point.extend(
            (feat[:, 0], feat[:, 1:].amin(1), feat[:, 1:].amax(1), feat[:, 1:].mean(1))
        )
    return torch.cat(per_point, dim=-1).clamp(-12, 12), pair


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class TupleScorer(nn.Module):
    """Message passing with shared point weights and invariant pooling."""

    def __init__(self, dim, width=96, edge_dim=5):
        super().__init__()
        self.dim = dim
        self.node = mlp(dim, width, width)
        self.edge = mlp(edge_dim, 48, 48)
        self.incoming = mlp(48 + width, width, width)
        self.update = mlp(width * 3, width * 2, width)
        self.out = nn.Sequential(
            nn.Linear(width * 3, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 2)
        )

    def forward(self, x, edge):
        h = self.node(x)
        ne = self.edge(edge)
        sender = h[:, None].expand(-1, h.shape[1], -1, -1)
        msg = self.incoming(torch.cat((sender, ne), dim=-1))
        h = h + self.update(torch.cat((h, msg.mean(2), msg.amax(2)), dim=-1))
        logits = self.out(torch.cat((h.mean(1), h.amin(1), h.amax(1)), dim=-1))
        return logits[:, 0], F.softplus(logits[:, 1])

    @staticmethod
    def utility(logit, log_rho):
        return torch.sigmoid(logit) * torch.expm1(log_rho.clamp_max(5))


def loss_fn(logit, log_rho, y):
    feasible = (y >= 0).float()
    q = torch.log1p(y.clamp_min(0.0))
    reg = (feasible * (log_rho - q).square()).sum() / feasible.sum().clamp_min(1.0)
    score = TupleScorer.utility(logit, log_rho)
    joint = F.smooth_l1_loss(score, y.clamp_min(0.0))
    return F.binary_cross_entropy_with_logits(logit, feasible) + reg + 0.25 * joint


def tensorize(groups, task, mode, device):
    packed = {}
    for profile, (p, n, y, query, *extra) in groups.items():
        blocks = []
        for j in range(0, len(p), 4096):
            ix = slice(j, j + 4096)
            h = torch.tensor(extra[0][ix], device=device) if extra else None
            blocks.append(
                describe(
                    torch.tensor(p[ix], device=device),
                    torch.tensor(n[ix], device=device),
                    task,
                    mode,
                    h,
                )
            )
        x, edge = (torch.cat(z) for z in zip(*blocks))
        packed[profile] = (x, edge, torch.tensor(y, device=device), query)
    return packed


@torch.no_grad()
def evaluate(net, packed):
    summary = {}
    net.eval()
    for profile, (x, edge, y, query) in packed.items():
        predicted = [net(x[i : i + 2048], edge[i : i + 2048]) for i in range(0, len(y), 2048)]
        logit, log_rho = (torch.cat(a) for a in zip(*predicted))
        rank = net.utility(logit, log_rho).cpu().numpy()
        truth = y.cpu().numpy()
        # Same candidate budget as the teacher, evaluated separately from CAN decoding.
        boundaries = np.flatnonzero(np.r_[True, np.diff(query) != 0, True])
        best = [float(truth[a + np.argmax(rank[a:b])]) for a, b in zip(boundaries, boundaries[1:])]
        truth_nonneg = truth.clip(min=0)
        summary[profile] = dict(
            count=len(y),
            queries=len(best),
            loss=loss_fn(logit, log_rho, y).item(),
            mae=float(abs(rank - truth_nonneg).mean()),
            correlation=float(np.corrcoef(rank, truth_nonneg)[0, 1]),
            support=float(np.mean(np.array(best) >= 0)),
            selected_rho=float(np.maximum(best, 0).mean()),
        )
    return summary


def train(args):
    if (args.out / "quality.jsonl").exists():
        raise ValueError("Use a new experiment directory")
    torch.manual_seed(args.seed)
    config, train_raw = tuples(args.data, args.labels, "train")
    cfg, val_raw = tuples(args.data, args.labels, "val")
    if cfg != config:
        raise ValueError("Mismatched train and validation labels")
    task = physics(config["task"], args.features)
    train_data = tensorize(train_raw, task, args.features, args.device)
    val = tensorize(val_raw, task, args.features, args.device)
    dim = next(iter(train_data.values()))[0].shape[-1]
    edge_dim = next(iter(train_data.values()))[1].shape[-1]
    net = TupleScorer(dim, edge_dim=edge_dim).to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1.0e-4)
    rng = np.random.default_rng(args.seed)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.05)
    best = -np.inf
    print(args.features, dim, {k: len(v[2]) for k, v in train_data.items()}, flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        net.train()
        losses = []
        batches = []
        for k, (_, _, y, _) in train_data.items():
            perm = torch.randperm(len(y), device=y.device)
            batches.extend((k, b) for b in perm.split(args.batch))
        rng.shuffle(batches)
        for step, (k, idx) in enumerate(batches, 1):
            x, edge, y, _ = train_data[k]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(*net(x[idx], edge[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if epoch == 1 and (step == 1 or step % 100 == 0):
                print("train step", step, "loss", loss.item(), flush=True)
        sched.step()
        summary = evaluate(net, val)
        score = float(np.mean([v["selected_rho"] for v in summary.values()]))
        row = dict(
            epoch=epoch,
            train_loss=torch.stack(losses).mean().item(),
            val=summary,
            score=score,
            seconds=round(time.monotonic() - start, 2),
        )
        print(json.dumps(row), flush=True)
        with (args.out / "quality.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if score > best:
            best = score
            state = dict(
                version=SCHEMA,
                mode=args.features,
                dim=dim,
                edge_dim=edge_dim,
                model=net.state_dict(),
                split=config["split"],
                task=task,
                metrics=row,
                seed=args.seed,
            )
            tmp = args.out / "quality.tmp"
            torch.save(state, tmp)
            tmp.replace(args.out / "quality.best.pt")


def load_scorer(path, task, split, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if (
        state["task"] != physics(task, state["mode"])
        or state["split"] != split
        or state["version"] != SCHEMA
    ):
        raise ValueError("Scorer was trained on another contact model, task, or split")
    model = TupleScorer(state["dim"], edge_dim=state.get("edge_dim", 5)).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state["mode"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "processed/hot3d")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--features", choices=["geometry", "mechanics", "hinge", "pair_axes"], default="mechanics"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.001)
    train(p.parse_args())
