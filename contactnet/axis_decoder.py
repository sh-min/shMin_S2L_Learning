"""Controlled variants of the rigid, round-tip autoregressive decoder.

No linear program is run during decoding. Pair axes are necessary
one-dimensional capacity tests, not a test of simultaneous equilibrium.
"""

import torch
from torch import nn
from .model import ContactNet, mlp
from .moment import round_tip_axes


class ZeroMessage(nn.Module):
    def forward(self, x):
        return x.new_zeros((*x.shape[:-1], 128))


class PreviewOnly(ContactNet):
    """Use the provisional joint contact set until the last sampling step."""

    def __init__(self):
        super().__init__(relational=True, closure=True, lookahead=True)
        self.complete = ZeroMessage()


def edge_statistics(points, normals, task):
    """Summarize all axes and those incident to the current (last) site separately.

    Mask duplicate proxies, which are allowed in intermediate completions.
    The final scalar is the smallest upper bound divided by the normal cap.
    """
    if points.shape[-2] not in (3, 4):
        raise ValueError("Expected 3 or 4 rigid point contacts")
    features, bound = round_tip_axes(points, normals, task)
    i, j = torch.triu_indices(points.shape[-2], points.shape[-2], 1, device=points.device)
    values = features[:, i, j]
    valid = (points[:, i] - points[:, j]).norm(dim=-1) > 1e-6

    def summarize(mask):
        ok = mask[:, :, None]
        mean = values.masked_fill(~ok, 0.0).sum(1) / ok.sum(1).clamp_min(1)
        lo = values.masked_fill(~ok, torch.inf).amin(1)
        hi = values.masked_fill(~ok, -torch.inf).amax(1)
        return torch.cat((mean, lo, hi), dim=1).masked_fill(~mask.any(dim=1, keepdim=True), 0.0)

    normalized = (bound / task["normal_cap_n"]).clamp(0.0, 6.0)
    return torch.cat(
        (
            summarize(valid),
            summarize(valid & (j == points.shape[-2] - 1)),
            normalized[:, None],
            torch.isfinite(bound).float()[:, None],
        ),
        dim=1,
    )


class JointMessage(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.axis = mlp(50, 48, 128)
        nn.init.zeros_(self.axis[-1].weight)
        nn.init.zeros_(self.axis[-1].bias)

    def forward(self, features):
        return self.base(features[..., :36]) + self.axis(features[..., 36:])


class AxisDecoder(ContactNet):
    """Add pair-axis capacity features to the existing force-distribution path."""

    def __init__(self, partition_mechanics=False):
        super().__init__(
            relational=True, closure=True, lookahead=True, partition_mechanics=partition_mechanics
        )
        self.round_axes = True
        self.complete = JointMessage(self.complete)
        self.preview = JointMessage(self.preview)

    def prepare(self, q, parts):
        if "joint" in q or q["profile"] not in ("PPP", "PPPP"):
            raise ValueError("Axis decoder expects three or four round tips on one rigid body")
        z = super().prepare(q, parts)
        # Positions and disturbances must refer to the same normalized frame.
        task = z["task"]
        task["ED"] = torch.as_tensor(q["inputs"]["context"][6:42], device=z["xyz"].device).view(
            6, 6
        )
        return z

    @staticmethod
    def candidate_stats(points, normals, ids, task):
        closure = ContactNet.force_stats(points, normals, ids, task)
        axes = edge_statistics(points[ids], normals[ids], task)
        return torch.cat((closure, axes), dim=-1)
