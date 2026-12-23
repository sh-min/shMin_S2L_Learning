"""Shared v6.2 contact encoder, PRN and CAN for rigid and hinged scenes."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import CONTEXT, PATCHES, SLOTS
from .teacher import group_dist
from .articulated import group_links
from .quality import describe

MODEL_VERSION = 2


def tuple_loss(log_probability, rho, mix, power=1.0, distance=None, penalty=0.0):
    """Reward the feasible set and give high-margin complete tuples a larger gradient."""
    if not 0 <= mix <= 1:
        raise ValueError("tuple_mix must be in [0,1]")
    if power <= 0 or penalty < 0 or (penalty and distance is None):
        raise ValueError("Invalid quality weighting")
    if power == 1.0 and penalty == 0.0:
        weights = (1 + rho) / (1 + rho).sum()
    else:
        # A normalized target distribution over *complete* feasible tuples.
        # Group distances have the same dimensionless units as the CAN prior.
        values = power * rho.log1p()
        if penalty:
            values = values - penalty * distance
        weights = torch.softmax(values, dim=0)
    return (
        -(1 - mix) * torch.logsumexp(log_probability, dim=0)
        - mix * (weights * log_probability).sum()
    )


def mlp(d_in, d_hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def batch_inputs(items, device):
    return {
        k: torch.as_tensor(np.stack([o["inputs"][k] for o in items]), device=device)
        for k in items[0]["inputs"]
    }


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 3))
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), mlp(width, width * 4, width))

    def forward(self, x, bias):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class ContactNet(nn.Module):
    def __init__(
        self,
        width=256,
        layers=4,
        heads=8,
        relational=False,
        closure=False,
        lookahead=False,
        partition_mechanics=False,
        articulated=False,
    ):
        super().__init__()
        self.local = mlp(6, 32, 64)
        self.patch = nn.Linear(70, width)
        self.hand = nn.Embedding(2, width)
        self.anatomy = nn.Embedding(6, width)
        self.unit = nn.Linear(8 + 4 + 1, width)
        self.cap = nn.Embedding(3, 32, padding_idx=0)
        self.context = mlp(CONTEXT + 1 + 4 * 32, width, width)
        self.relation = mlp(7, 16, heads)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.final = nn.LayerNorm(width)
        self.query = nn.Linear(width, 128)
        self.key = nn.Linear(width, 128)
        self.unit_pool = mlp(width, 128, 128)
        self.global_proj = nn.Linear(width + 1, 128)
        self.group = mlp(257, 128, 128)
        self.cap_proj = nn.Linear(32, 128)
        self.hold_proj = mlp(6 + 13 + 1, 64, 128)
        self.rank = mlp(128, 128, 3)
        self.point = mlp(width + 6 + 13, 128, 128)
        self.prefix_point = nn.Linear(128, 128)
        self.prefix_rel = nn.Linear(5, 128, bias=False)
        self.prefix_out = nn.Sequential(nn.GELU(), nn.Linear(128, 128))
        self.anchor = mlp(128, 64, 1)
        self.locality = nn.Parameter(torch.tensor(1.0))
        self.relational = relational
        if relational:
            # Extra relations are only used in the autoregressive anchor decoder.
            self.near = mlp(5, 32, 128)
            self.opposition = mlp(6, 32, 128)
            self.wrench = mlp(6, 32, 128)
        self.closure = closure or lookahead
        if self.closure:
            self.complete = mlp(36, 48, 128)
        self.lookahead = lookahead
        if self.lookahead:
            # Estimated future contacts are less reliable than completed tuples.
            self.preview = mlp(36, 48, 128)
        self.partition_mechanics = partition_mechanics
        if self.partition_mechanics:
            self.prototype = mlp(27, 64, 64)
            self.partition_residual = mlp(3 * 64 + 128, 128, 3)
        self.articulated = articulated
        if self.articulated:
            self.link = nn.Embedding(2, width)
            self.joint_context = mlp(14, 128, width)
            # Transferring a rigid checkpoint preserves the initial activations.
            nn.init.zeros_(self.link.weight)
            nn.init.zeros_(self.joint_context[-1].weight)
            nn.init.zeros_(self.joint_context[-1].bias)

    @staticmethod
    def force_stats(points, normals, ids, task):
        if "hinge_map" in task:
            task = dict(task, hinge_row=task["hinge_map"][ids])
        return describe(points[ids], normals[ids], task, "closure")

    def candidate_stats(self, points, normals, ids, task):
        """Keep PRN and CAN features independent for decoder-only ablations."""
        return self.force_stats(points, normals, ids, task)

    def partition_features(self, dists, points, task):
        """Symmetric statistics over nearest contacts and one-group deviations."""
        count, m, n = dists.shape
        order = dists.topk(min(n, 16), dim=-1, largest=False).indices
        # Use the closest assignment and perturb one representative at a time.
        # All of these proxies are derived exclusively from observed contacts.
        k = order.shape[-1] - 1
        base = order[:, :, 0]
        ids = base[:, None].expand(count, 1 + k * m, m).clone()
        group = torch.arange(m, device=dists.device).repeat_interleave(k)
        ids[:, 1:].scatter_(
            2, group[None, :, None].expand(count, -1, 1), order[:, :, 1:].reshape(count, -1, 1)
        )
        feat = self.force_stats(points[:, :3], points[:, 3:], ids.flatten(0, 1), task)
        # Drop the distinguished last point. The remaining mean, min, max
        # do not depend on the order of point-contact groups.
        h = self.prototype(feat[:, 9:]).reshape(count, -1, 64)
        return torch.cat((h[:, 0], h.mean(1), h.amax(1)), dim=-1)

    def encode(self, b, hide=None):
        active = b["active"]
        if hide is None:
            hide = torch.zeros_like(active)
        visible = active & ~hide
        units = b["units"] * visible.unsqueeze(-1)
        incident = b["incidence"] * visible.unsqueeze(-1)
        local = self.local(b["local"]).amax(2)
        patch = self.patch(torch.cat((b["patches"], local), -1))
        slots, patch_count = active.shape[1], patch.shape[1]
        ids = torch.arange(slots, device=active.device)
        unit = self.unit(torch.cat((units, b["history"], hide[..., None].float()), -1))
        unit = unit + self.hand((ids % SLOTS) // 6) + self.anatomy(ids % 6)
        cap = self.cap(b["profile"])
        glob = self.context(torch.cat((b["context"], b["log_radius"], cap.flatten(1)), -1))
        if self.articulated and "joint" in b:
            glob = glob + self.joint_context(b["joint"])
            unit = unit + self.link(ids // SLOTS)
            patch = patch + self.link(torch.arange(patch_count, device=active.device) // PATCHES)
        tokens = torch.cat((unit, patch, glob[:, None]), 1)

        # Relation bias uses visible geometry only, with padding masked as keys.
        geom = torch.cat((units[:, :, :6], b["patches"]), 1)
        xyz, normals = geom.chunk(2, -1)
        delta = xyz[:, :, None] - xyz[:, None, :]
        dot = (normals @ normals.transpose(1, 2)).unsqueeze(-1)
        valid = F.pad(visible, (0, patch_count), value=True)
        pair = (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1)
        inc = F.pad(incident, (slots, 0, 0, patch_count))
        relation = torch.cat(
            (
                delta,
                delta.norm(dim=-1, keepdim=True),
                dot,
                (inc + inc.transpose(1, 2))[..., None],
                pair.float(),
            ),
            -1,
        )
        bias = self.relation(relation * pair).permute(0, 3, 1, 2)
        bias = F.pad(bias, (0, 1, 0, 1))
        padding = F.pad(~active, (0, patch_count + 1), value=False)
        bias = bias.masked_fill(padding[:, None, None], -torch.inf)
        for layer in self.blocks:
            tokens = layer(tokens, bias)
        tokens = self.final(tokens)
        return (
            tokens[:, :slots],
            tokens[:, slots:-1],
            torch.cat((tokens[:, -1], b["log_radius"]), -1),
            cap,
        )

    def masked_loss(self, b, target):
        ids = torch.arange(len(target), device=target.device)
        if not b["active"][ids, target].all():
            raise ValueError("Masked targets must be active")
        hide = F.one_hot(target, b["active"].shape[1]).bool()
        units, patches, _, _ = self.encode(b, hide)
        q = self.query(units[ids, target])
        scores = torch.einsum("bd,bpd->bp", q, self.key(patches)) / math.sqrt(q.shape[-1])
        truth = b["incidence"][ids, target]
        loss = F.cross_entropy(scores, truth)
        # Success if any of the five predictions intersects the hidden region.
        hit = (truth.gather(1, scores.topk(5).indices) > 0).any(1).float().mean()
        return loss, hit

    def prepare(self, q, parts):
        """Compute the shared features once per frame/object/profile."""
        device = self.locality.device
        tensor = lambda a: torch.as_tensor(a, device=device)
        b = batch_inputs([q], device)
        units, patches, glob, cap = self.encode(b)
        m = len(q["profile"])
        assignment = tensor(parts)[:, None] == torch.arange(m, device=device)[None, :, None]
        pooled = assignment.float() @ self.unit_pool(units[0])
        sizes = assignment.sum(-1, keepdim=True).float()
        context = self.global_proj(glob).expand(len(parts), m, -1)
        surf = q["surf"]
        interp = (patches[0, tensor(surf["interp"])] * tensor(surf["weights"])[..., None]).sum(1)
        points = tensor(surf["points"])
        site_features = tensor(q["site_features"])
        embeddings = self.point(torch.cat((points, interp, site_features), -1))
        if self.relational:
            # Moment-first wrench of an outward unit normal, about the same
            # physical origin as the LP, with lengths divided by object radius.
            lever = tensor(surf["xyz"]) / float(surf["radius"])
            fn = points[:, 3:]
            embeddings = embeddings + self.wrench(
                torch.cat((torch.cross(lever, fn, dim=-1), fn), dim=-1)
            )
        dists = tensor(np.stack([group_dist(q, p) for p in parts]))
        is_site = site_features[:, -1] > 0
        # Interaction before pooling is essential. Summing a post-MLP bias alone
        # erases which group is assigned which interface.
        capability = self.cap_proj(cap[0, :m])[None]
        if "G" in q["profile"]:
            site_desc = torch.cat((points[is_site], site_features[is_site]), dim=-1)
            distance = dists[:, :, is_site, None]
            local = site_desc.expand(len(parts), m, -1, -1)
            value = self.hold_proj(torch.cat((local, distance), dim=-1))
            weights = -distance
            if "pinch" in q and "slot_link" in q:
                # Grasp descriptors on the other body cannot serve this group.
                links = tensor(np.stack([group_links(q, p) for p in parts]))
                same = links[:, :, None] == tensor(q["point_link"])[is_site]
                weights = weights.masked_fill(~same[:, :, :, None], -1.0e6)
            summary = (value * torch.softmax(weights, dim=2)).sum(2)
            capability = capability + summary * (b["profile"][0, :m, None] == 2)
        groups = self.group(torch.cat((pooled + capability, context, sizes), -1)) + capability
        task = dict(
            w_ext=b["context"][0, :6], mu=b["context"][0, 42], normal_cap_n=b["context"][0, 43]
        )
        same_link = None
        if "joint" in q:
            ids = tensor(np.stack([group_links(q, p) for p in parts]))
            point_link = tensor(q["point_link"])
            same_link = ids[:, :, None] == point_link
            joint = q["joint"]
            axis = points.new_tensor(joint["axis"])
            pivot = points.new_tensor((joint["pivot"] - surf["origin"]) / surf["radius"])
            top = points.new_tensor((joint["centers"][1] - joint["pivot"]) / surf["radius"])
            task.update(
                hinge_map=torch.cross(axis.expand_as(points[:, :3]), points[:, :3] - pivot, dim=-1)
                * point_link[:, None],
                top_lever=0.5 * torch.cross(axis, top, dim=-1),
            )
        pooled = groups.sum(1)
        output = self.rank(pooled)
        if self.partition_mechanics and "G" not in q["profile"]:
            feature = self.partition_features(dists, points, task)
            output = output + self.partition_residual(torch.cat((feature, pooled), dim=-1))
        rank, quality, feasible = output.unbind(-1)
        return dict(
            groups=groups,
            rank=rank,
            quality=quality,
            feasible=feasible,
            dist=dists,
            same_link=same_link,
            proxies=dists.argmin(-1) if self.lookahead else None,
            point=embeddings,
            xyz=points[:, :3],
            normal=points[:, 3:],
            site=is_site,
            profile=q["profile"],
            task=task,
        )

    def step(self, z, partition, i, prefix, previous=None):
        """Log probabilities and cached sum of previous-anchor messages."""
        x, n, e = z["xyz"], z["normal"], z["point"]
        h = e[None] + z["groups"][partition, i, None]
        dist = z["dist"][partition, i]
        if self.relational:
            # All sites remain eligible. Multi-scale features let CAN learn
            # how sharply each group should stay near its observed region.
            rf = torch.stack(
                (
                    dist,
                    torch.log1p(20 * dist),
                    torch.exp(-5 * dist),
                    torch.exp(-20 * dist),
                    torch.exp(-60 * dist),
                ),
                dim=-1,
            )
            h = h + self.near(rf)
        final = i == len(z["profile"]) - 1
        if "pinch" in z:
            h = self.pinch_update(h, z, partition, i, prefix)
        elif self.closure and (final or self.lookahead) and "G" not in z["profile"]:
            # Only observed geometry, the task and earlier choices are available.
            # Never use the annotated completion or its score in this branch.
            last = torch.arange(len(x), device=x.device)
            context = prefix
            if not final:
                # Complete unchosen groups using the nearest surface sites to
                # their observed contact regions. No annotations are involved.
                future = z["proxies"][:, i + 1 :]
                context = torch.cat((prefix, future[partition]), 1) if i else future
            indices = torch.cat(
                (
                    context[:, None].expand(-1, len(x), -1),
                    last[None, :, None].expand(len(context), -1, -1),
                ),
                dim=-1,
            )
            all_ids = indices.flatten(0, 1)
            stats = self.candidate_stats(x, n, all_ids, z["task"])
            module = self.complete if final else self.preview
            delta = module(stats.view(len(context), len(x), -1))
            h = h + (delta if i else delta[partition])
        if i:
            j = prefix[:, -1]
            delta = x[None] - x[j, None]
            dot = (n[j] @ n.T).unsqueeze(-1)
            rel = torch.cat((delta, delta.norm(dim=-1, keepdim=True), dot), -1)
            update = self.prefix_out(self.prefix_point(e[j])[:, None] + self.prefix_rel(rel))
            if self.relational:
                direction = F.normalize(delta, dim=-1, eps=1.0e-6)
                here = (direction * n[None]).sum(-1, keepdim=True)
                prev = -(direction * n[j, None]).sum(-1, keepdim=True)
                # For an antipodal pair both projections are positive.
                descriptor = torch.cat(
                    (here, prev, torch.minimum(here, prev), dot, rel[..., 3:4], here * prev), dim=-1
                )
                update = update + self.opposition(descriptor)
            previous = update if previous is None else previous + update
            h = h + previous
        logits = self.anchor(h).squeeze(-1) - F.softplus(self.locality) * dist
        if i == 0 and "gripper_prior" in z:
            logits = logits - (z["gripper_prior"] * dist).clamp(max=20.0)
        valid = torch.ones_like(logits, dtype=torch.bool)
        valid.scatter_(1, prefix, False)
        if z["same_link"] is not None:
            valid &= z["same_link"][partition, i]
        if "pinch" in z and i:
            pair = z["pinch"]
            valid &= ~pair["blocked"][pair["lookup"][prefix[:, 0]]]
        if z["profile"][i] == "G":
            valid &= z["site"]
        else:
            need = z["profile"][i + 1 :].count("G")
            available = (valid & z["site"]).sum(1, keepdim=True)
            valid &= ~z["site"] | (available > need)
        return F.log_softmax(logits.masked_fill(~valid, -torch.inf), dim=1), previous

    def supervised(
        self, q, rows, tuple_mix=0.5, tuple_power=1.0, tuple_penalty=0.0, *, metric_targets=False
    ):
        z = self.prepare(q, [r["part"] for r in rows])
        rank = z["rank"]
        good = [[t for t in r["tuples"] if t["feasible"]] for r in rows]
        valid = rank.new_tensor([bool(ts) for ts in good])
        feasibility = F.binary_cross_entropy_with_logits(z["feasible"], valid)
        if not any(good):
            return 0.25 * feasibility, dict(valid=0)
        best = rank.new_tensor([max((t["rho"] for t in ts), default=0.0) for ts in good])
        weights = (1 + best) * valid
        weights = weights / weights.sum()
        prn = -(weights * rank.log_softmax(0)).sum()
        fit = valid.bool()
        quality = F.smooth_l1_loss(z["quality"][fit], best[fit].log1p())
        pairs = [(p, t) for p, ts in enumerate(good) for t in ts]
        pid = torch.tensor([p for p, _ in pairs], device=rank.device)
        anchors = torch.tensor([t["anchors"] for _, t in pairs], device=rank.device)
        margins = rank.new_tensor([t["rho"] for _, t in pairs])
        distance = None
        if tuple_penalty:
            indices = torch.arange(anchors.shape[1], device=rank.device)
            distance = z["dist"][pid[:, None], indices[None], anchors].mean(-1)
        if metric_targets or z.get("metric_targets"):
            # Penalize the worst deviation as well as the mean. Use the same
            # Euclidean distance to the represented region as in evaluation.
            assignments = torch.as_tensor([r["part"] for r in rows], device=rank.device)
            slots = torch.as_tensor(q["slot"], dtype=torch.long, device=rank.device)
            group = assignments[pid][:, slots]
            belonged = (
                group[:, None, :]
                == torch.arange(anchors.shape[1], device=rank.device)[None, :, None]
            )
            delta = z["xyz"][anchors][:, :, None] - z["xyz"].new_tensor(q["x"])[None, None]
            nearest = delta.norm(dim=-1).masked_fill(~belonged, torch.inf).amin(-1)
            # Scaling by 100 mm keeps the exponent comparable across objects.
            distance = (
                (0.55 * nearest.mean(1) + 0.45 * nearest.amax(1))
                * float(q["surf"]["radius"])
                * 10.0
            )
            value = tuple_power * margins.log1p() - tuple_penalty * distance
            strength = rank.new_full(rank.shape, -torch.inf).scatter_reduce(0, pid, value, "amax")
            weights = (strength * 0.5).softmax(0)
            prn = -(weights * rank.log_softmax(0)).sum()
        log_prob = rank.new_zeros(len(pairs))
        cache = None
        for i in range(anchors.shape[1]):
            logp, cache = self.step(z, pid, i, anchors[:, :i], cache)
            log_prob = log_prob + logp.gather(1, anchors[:, i : i + 1]).squeeze(1)
        # Keep every complete tuple intact. A feasible zero still gets positive mass.
        can = (
            sum(
                weights[p]
                * tuple_loss(
                    log_prob[pid == p],
                    margins[pid == p],
                    tuple_mix,
                    tuple_power,
                    distance[pid == p] if tuple_penalty else None,
                    tuple_penalty,
                )
                for p, ts in enumerate(good)
                if ts
            )
            / anchors.shape[1]
        )
        top = rank.argmax()
        stats = dict(
            valid=1,
            prn=prn.detach(),
            can=can.detach(),
            teacher_partition_regret=(best.max() - best[top]).detach(),
            teacher_partition_top_feasible=valid[top],
        )
        return prn + can + 0.25 * quality + 0.25 * feasibility, stats

    @torch.no_grad()
    def predict(self, q, parts, beam=4, top=2):
        if not parts:
            return []
        z = self.prepare(q, parts)
        rank = z["rank"].log_softmax(0)
        out = []
        for idx in rank.topk(min(top, len(parts))).indices.tolist():
            prefixes = torch.empty((1, 0), dtype=torch.long, device=rank.device)
            scores = rank[idx : idx + 1]
            cache = None
            for i in range(len(q["profile"])):
                pid = prefixes.new_full((len(scores),), idx)
                lp, cache = self.step(z, pid, i, prefixes, cache)
                joint = (scores[:, None] + lp).flatten()
                scores, order = joint.topk(min(beam, len(joint)))
                finite = scores.isfinite()
                scores, order = scores[finite], order[finite]
                parent = order // lp.shape[1]
                prefixes = torch.cat((prefixes[parent], (order % lp.shape[1])[:, None]), 1)
                if cache is not None:
                    cache = cache[parent]
            for ids, s in zip(prefixes.tolist(), scores.tolist()):
                out.append(dict(part=parts[idx], anchors=ids, log_probability=s))
        return sorted(out, key=lambda e: -e["log_probability"])
