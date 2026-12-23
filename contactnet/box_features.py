"""Per-site friction and force-cap margins for an affine disturbance response.

This is an input descriptor. It uses one regularized reaction distribution and
a small set of internal loads. The box LP is still the only feasibility test.
"""

import math
import torch


def slack_features(normals, nominal, internal, response, mu):
    """Return 12 features per site, keeping all force quantities dimensionless.

    Nominal reaction is divided by the normal force cap. The response columns
    correspond to a disturbance of one cap per input axis, in the same units.
    A triangle inequality bounds tangential growth under independent signed
    perturbations. The friction slope fits inside the LP's inscribed octagon.
    """
    if (
        normals.ndim != 3
        or normals.shape != nominal.shape
        or internal.shape != normals.shape
        or response.ndim != 4
        or not 1 <= response.shape[1] <= 6
        or response.shape[:1] + response.shape[2:] != normals.shape
    ):
        raise ValueError("Incorrect rigid disturbance response")
    unit = normals[:, None]
    dn = (response * unit).sum(-1)
    dt = response - dn[..., None] * unit
    dn_worst = dn.abs().sum(1)
    dt_worst = dt.norm(dim=-1).sum(1)
    fractions = normals.new_tensor([0.25, 0.60, 0.95])[None, :, None, None]
    reaction = nominal[:, None] + fractions * internal[:, None]
    normal = (reaction * unit).sum(-1)
    shear = (reaction - normal[..., None] * unit).norm(dim=-1)
    friction = mu * math.cos(math.pi / 8.0)
    gap = friction * normal - shear
    cap = 1.0 - normal
    slip_rate = (friction * dn_worst + dt_worst).clamp_min(1.0e-5)[:, None]
    cap_rate = dn_worst.clamp_min(1.0e-5)[:, None]
    feats = torch.stack((gap, cap, gap / slip_rate, cap / cap_rate), -1)
    return feats.transpose(1, 2).flatten(-2).clamp(-12.0, 12.0)


def summarize(normals, nominal, internal, response, mu):
    a = slack_features(normals, nominal, internal, response, mu)
    return torch.cat([a[:, -1], a.amin(1), a.mean(1), a.amax(1)], dim=-1)
