"""Projected moment capacities for contacts with a Coulomb friction cone."""

import torch
from torch.nn import functional as F


def projected_band(arm, normal, mu):
    """Max positive and negative moments per unit normal force in the circular cone."""
    dot = (arm * normal).sum(-1)
    tangential = (arm - dot[..., None] * normal).norm(dim=-1)
    friction = mu * tangential
    return torch.stack((dot + friction, friction - dot), dim=-1).clamp_min(0.0)


def project(capacity, nominal, radius):
    nominal = nominal.expand_as(capacity[..., 0])
    radius = radius.expand_as(nominal)
    available = capacity - torch.stack((nominal, -nominal), dim=-1)
    worst = available.amin(-1)
    best = available.amax(-1)
    # No variation in this direction means no finite bound for feasible nominal torque.
    active = radius > 1.0e-6
    upper = torch.where(active, worst / radius.clamp_min(1.0e-6), torch.inf)
    upper = torch.where(worst < -1.0e-6, 0.0, upper.clamp_min(0.0))
    return nominal, radius, worst, best, upper, active


def invariant_features(nominal, radius, worst, best, upper, active):
    """Axis direction reversal exchanges the two margins but leaves these fields unchanged."""
    fields = (
        active.to(nominal.dtype),
        nominal.abs(),
        radius,
        worst,
        best,
        upper.clamp_max(6.0) * active,
        (worst < -1.0e-6).to(nominal.dtype),
        (best - worst) / (best.abs() + worst.abs() + 1.0e-4),
    )
    return torch.stack(fields, -1).clamp(-8.0, 8.0)


def round_tip_axes(p, n, task):
    """Per-edge moment limits. Only tips outside the edge can apply torque about its line."""
    if "joint" in task:
        raise ValueError("Round-tip axis features currently assume one rigid body")
    length = (p - p.mean(1, keepdim=True)).norm(dim=-1).amax(1).clamp_min(1.0e-4)
    delta = p[:, None, :] - p[:, :, None]
    axis = F.normalize(delta, dim=-1, eps=1.0e-6)
    offset = torch.cross((p[:, None, :] + p[:, :, None]) * 0.5, axis, dim=-1)
    arm = torch.cross(axis[..., None, :], p[:, None, None, :, :], dim=-1) + offset[..., None, :]
    capacity = projected_band(arm, F.normalize(n, dim=-1)[:, None, None], task["mu"])
    # Exclude the two endpoint terms exactly, including round-off residuals.
    m = torch.arange(p.shape[1], device=p.device)
    other = (m[:, None, None] != m) & (m[None, :, None] != m)
    capacity = (capacity * other[..., None]).sum(-2) / length[:, None, None, None]

    def as_load(key):
        return torch.as_tensor(task[key], device=p.device, dtype=p.dtype)

    loads = torch.cat((as_load("w_ext")[:, None], as_load("ED")), 1)
    load = (torch.cat((axis, offset), -1) @ loads) / length[:, None, None, None]
    vals = project(capacity, load[..., 0] / task["normal_cap_n"], load[..., 1:].abs().sum(-1))
    valid = delta.norm(dim=-1) > 1.0e-6
    features = invariant_features(*vals).masked_fill(~valid[..., None], 0.0)
    bound = vals[4].masked_fill(~valid, torch.inf).amin((1, 2)) * task["normal_cap_n"]
    return features, bound
