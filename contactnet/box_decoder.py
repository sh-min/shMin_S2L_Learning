"""Opt-in disturbance features in the round-tip conditional decoder."""

import torch
from torch import nn
from .axis_decoder import edge_statistics, JointMessage
from .model import ContactNet, mlp
from .quality import describe


class LoadMessage(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.load = mlp(48, 48, 128)
        nn.init.zeros_(self.load[-1].weight)
        nn.init.zeros_(self.load[-1].bias)

    def forward(self, x):
        return self.base(x[..., :-48]) + self.load(x[..., -48:])


class BoxDecoder(ContactNet):
    """Ablate the extra force response with and without the pair-axis branch."""

    def __init__(self, axes):
        super().__init__(relational=True, closure=True, lookahead=True)
        self.axes = axes
        if axes:
            self.complete = JointMessage(self.complete)
            self.preview = JointMessage(self.preview)
        self.complete = LoadMessage(self.complete)
        self.preview = LoadMessage(self.preview)

    def prepare(self, q, parts):
        if "joint" in q or q["profile"] not in ("PPP", "PPPP"):
            raise ValueError("The box decoder expects a rigid point profile")
        z = super().prepare(q, parts)
        z["task"]["ED"] = torch.as_tensor(
            q["inputs"]["context"][6:42], device=z["xyz"].device
        ).view(6, 6)
        return z

    def candidate_stats(self, points, normals, ids, task):
        p, n = points[ids], normals[ids]
        closure, box = describe(p, n, task, "closure_box")
        if self.axes:
            return torch.cat([closure, edge_statistics(p, n, task), box], -1)
        return torch.cat([closure, box], -1)
