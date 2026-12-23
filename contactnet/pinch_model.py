"""CAN with two actual jaw contacts and a PRN over (partition, holding group)."""

import numpy as np
import torch
from torch import nn
from .model import ContactNet, mlp, MODEL_VERSION
from .pinch import VERSION
from .pinch_axis import AxisSupport


class MixedNet(ContactNet):
    def __init__(self, mechanics=True, conditional=False, axis_support=False):
        super().__init__(articulated=True, relational=True, lookahead=True)
        self.mechanics = mechanics
        self.conditional = conditional
        self.axis_support = axis_support
        if axis_support and not mechanics:
            raise ValueError("Axis support requires the mechanics branch")
        # The first six values describe both finger contacts. CAN also sees
        # the aperture, orientation, pad alignment and excluded fraction.
        self.pair_encoder = mlp(18, 64, 128)
        self.assignment = mlp(6 + 128 + 128, 128, 3)
        self.pair_rank = mlp(36, 64, 128)
        for layer in (self.pair_encoder, self.assignment, self.pair_rank):
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)
        if conditional:
            # The limit of each jaw and the shared closing budget are
            # conditioning inputs, not quantities the network must infer.
            self.load_context = mlp(4, 64, 256)
            nn.init.zeros_(self.load_context[-1].weight)
            nn.init.zeros_(self.load_context[-1].bias)
            self.load_rank = mlp(128 + 6, 64, 1)
            nn.init.zeros_(self.load_rank[-1].weight)
            nn.init.zeros_(self.load_rank[-1].bias)
        if axis_support:
            self.axis_rank = mlp(2 * AxisSupport.dim, 64, 3)
            self.axis_preview = mlp(AxisSupport.dim, 48, 128)
            self.axis_complete = mlp(AxisSupport.dim, 48, 128)
            for block in (self.axis_rank, self.axis_preview, self.axis_complete):
                nn.init.zeros_(block[-1].weight)
                nn.init.zeros_(block[-1].bias)

    def prepare(self, q, parts):
        if "pinch" not in q or q["profile"] not in ("GPP", "GPPP"):
            raise ValueError("A mixed query must supply a 2F-85 site catalog")
        z = super().prepare(q, parts)
        pair = q["pinch"]
        x = z["xyz"]
        if self.conditional:
            spec = q["gripper"]
            cap = float(q["inputs"]["context"][43])
            ratios = x.new_tensor(
                [
                    spec[k] / cap
                    for k in ("normal_cap_n", "sum_cap_n", "min_normal_n", "force_limit_n")
                ]
            )
            group_delta, condition = self.load_context(ratios.log()).chunk(2)
            z["groups"] = z["groups"] + group_delta
        device = x.device
        ids = torch.as_tensor(pair["anchor"], device=device)
        lookup = torch.full((len(x),), -1, dtype=torch.long, device=device)
        lookup[ids] = torch.arange(len(ids), device=device)
        blocked = torch.as_tensor(
            np.unpackbits(pair["blocked"], axis=1).astype(bool), device=device
        )
        buddy = x.new_tensor((pair["xyz"][:, 1] - q["surf"]["origin"]) / q["surf"]["radius"])
        norm = x.new_tensor(pair["normal"][:, 1])
        features = torch.cat(
            (
                buddy - x[ids],
                norm,
                x.new_tensor(pair["rotation"].reshape(-1, 9)),
                x.new_tensor((pair["width"] / 0.085)[:, None]),
                x.new_tensor(pair["align"][:, None]),
                blocked.float().mean(1, keepdim=True),
            ),
            -1,
        )
        point = z["point"].index_add(0, ids, self.pair_encoder(features))
        z["point"] = point
        task = z["task"]
        if "joint" in q:
            joint = q["joint"]
            axis = x.new_tensor(joint["axis"])
            pivot = x.new_tensor((joint["pivot"] - q["surf"]["origin"]) / q["surf"]["radius"])
            on_lid = torch.as_tensor(q["point_link"], device=device)[ids, None]
            extra = on_lid * torch.cross(axis.expand_as(buddy), buddy - pivot, dim=-1)
            task = dict(task, hinge_map=torch.cat((task["hinge_map"], extra)))
        extended = torch.cat((x, buddy))
        normals = torch.cat((z["normal"], norm))
        partner = torch.arange(len(ids), device=device) + len(x)
        # For each hypothesized gripper site, complete remaining P groups
        # using only the nearest observed proxy outside the closing path.
        d = z["dist"]
        count = len(parts)
        rows = []
        distances = []
        for j in range(1, len(q["profile"])):
            v, index = d[:, j, None].masked_fill(blocked[None], 5.0).min(-1)
            rows.append(index)
            distances.append(v)
        future = torch.stack(rows, -1)
        step_dist = torch.stack(distances, -1)
        legal = (
            z["same_link"][:, 0, ids]
            if z["same_link"] is not None
            else torch.ones_like(d[:, 0, ids], dtype=torch.bool)
        )
        cost = d[:, 0, ids].masked_fill(~legal, torch.inf)
        preference = (-20 * cost).softmax(-1)
        dist_valid = cost.masked_fill(~legal, 0.0)
        stats = torch.stack(
            (
                cost.amin(1),
                (dist_valid * preference).sum(1),
                legal.float().mean(1),
                (preference * step_dist.mean(-1)).sum(1),
                (preference * step_dist.amax(-1)).sum(1),
                (preference * features[None, :, -1]).sum(1),
            ),
            -1,
        )
        # G remains one tool and one output. Its two contacts contribute
        # independent moment arms to the approximate response descriptor.
        initial = None
        if self.mechanics:
            context = torch.cat(
                (
                    partner[None, :, None].expand(count, -1, -1),
                    future,
                    ids[None, :, None].expand(count, -1, -1),
                ),
                -1,
            )
            initial = self.force_stats(extended, normals, context.flatten(0, 1), task).reshape(
                count, len(ids), 36
            )
            descriptor = self.pair_rank(initial)
        else:
            descriptor = point[ids][None].expand(count, -1, -1)
        pooled = (descriptor * preference[:, :, None]).sum(1)
        correction = self.assignment(torch.cat((z["groups"][:, 0], pooled, stats), dim=1))
        if self.axis_support:
            axes = AxisSupport(q, x, z["normal"], ids, buddy)
            proxy = axes.initial(future)
            z["axes"] = axes
            z["axis_proxy"] = proxy
            local = (proxy * preference[..., None]).sum(1)
            maximum = proxy.masked_fill(~legal[..., None], -torch.inf).amax(1)
            correction = correction + self.axis_rank(torch.cat((local, maximum), dim=1))
        for j, key in enumerate(("rank", "quality", "feasible")):
            z[key] = z[key] + correction[:, j]
        if self.conditional:
            physical_mm = float(q["surf"]["radius"]) * 1000.0
            z["rank"] = z["rank"] + self.load_rank(
                torch.cat((pooled + condition, stats), dim=-1)
            ).squeeze(-1)
            # Use the closest site compatible with this assignment. The cost
            # also includes normal mismatch, expressed at the object radius.
            z["rank"] = z["rank"] - 0.08 * (physical_mm * cost.amin(1)).clamp(max=100.0)
            z["gripper_prior"] = 0.10 * physical_mm
            z["metric_targets"] = True
        z["pinch"] = dict(
            lookup=lookup,
            blocked=blocked,
            ids=ids,
            partner=partner,
            extended=extended,
            normals=normals,
            future=future,
            task=task,
            initial=initial,
        )
        return z

    def pinch_update(self, h, z, partition, i, prefix):
        if not self.mechanics:
            return h
        b = z["pinch"]
        if i == 0:
            # The first step only needs the sparse set of grasp-site rows.
            delta = self.preview(b["initial"])[partition]
            if self.axis_support:
                delta = delta + self.axis_preview(z["axis_proxy"])[partition]
            return h.index_add(1, b["ids"], delta)
        grasp = b["lookup"][prefix[:, 0]]
        buddy = b["partner"][grasp, None]
        future = b["future"][partition, grasp, i:]
        rest = torch.cat((prefix, buddy, future), 1)
        n = len(z["xyz"])
        last = torch.arange(n, device=h.device)
        ids = torch.cat(
            (rest[:, None].expand(-1, n, -1), last[None, :, None].expand(len(rest), -1, -1)), dim=-1
        )
        values = self.force_stats(b["extended"], b["normals"], ids.flatten(0, 1), b["task"])
        final = i == len(z["profile"]) - 1
        module = self.complete if final else self.preview
        decoded = h + module(values.reshape(len(rest), n, -1))
        if self.axis_support:
            tips = torch.cat((prefix[:, 1:], future), dim=1)
            axis_module = self.axis_complete if final else self.axis_preview
            decoded = decoded + axis_module(z["axes"].candidates(grasp, tips))
        return decoded


def initialize(source, device, mechanics=True, conditional=False, axis_support=False):
    ckpt = torch.load(source, map_location="cpu", weights_only=True)
    if (
        ckpt["model_version"] != MODEL_VERSION
        or ckpt["options"]["command"] != "fit"
        or not ckpt.get("articulated")
        or not ckpt.get("lookahead")
        or not ckpt.get("relational")
        or not ckpt["options"].get("source_hot3d")
        or ckpt["details"].get("dataset") != "arctic_p1"
    ):
        raise ValueError("Use the HOT3D to ARCTIC transfer checkpoint")
    model = MixedNet(mechanics, conditional, axis_support)
    result = model.load_state_dict(ckpt["model"], strict=False)
    if result.unexpected_keys or any(
        not k.startswith(
            ("pair_encoder.", "assignment.", "pair_rank.", "load_context.", "load_rank.", "axis_")
        )
        for k in result.missing_keys
    ):
        raise ValueError("Incompatible contact backbone")
    return model.to(device), {
        "hot3d": ckpt["options"]["source_hot3d"]["config"]["split"],
        "arctic": ckpt["split"],
    }


def load_mixed(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["schema"] != VERSION or ckpt["model_version"] != MODEL_VERSION:
        raise ValueError("Unexpected mixed model version")
    net = MixedNet(
        ckpt["mechanics"], ckpt.get("conditional", False), ckpt.get("axis_support", False)
    )
    net.load_state_dict(ckpt["model"])
    return net.to(device).eval(), ckpt
