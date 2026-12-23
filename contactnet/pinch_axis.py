"""Moment limits available from the round tips for one parallel gripper.

In the two point-pad model each pad force has zero moment about the line
joining the pads. With a passive hinge, the other link must also balance
moment about the hinge. These necessary one-dimensional conditions are
features for the network. Only the full LP tests simultaneous equilibrium.
"""

import torch
from torch.nn import functional as F
from .moment import projected_band, project, invariant_features


class AxisSupport:
    dim = 16

    @torch.no_grad()
    def __init__(self, q, points, normals, first, buddy):
        # Positions and moment components use the same centroid and radius as CAN.
        context = points.new_tensor(q["inputs"]["context"])
        loads = torch.cat((context[:6, None], context[6:42].reshape(6, 6)), dim=1)
        mu = context[42]
        self.cap = context[43]
        normals = F.normalize(normals, dim=-1)
        x = points[first]
        axis = F.normalize(buddy - x, dim=-1)
        center = 0.5 * (buddy + x)
        offset = torch.cross(center, axis, dim=-1)
        moment = torch.cat((axis, offset), dim=-1) @ loads
        arm = torch.cross(axis[:, None], points[None], dim=-1) + offset[:, None]
        grasp_band = projected_band(arm, normals[None], mu)
        if "joint" in q:
            joint = q["joint"]
            surf = q["surf"]
            pivot = points.new_tensor((joint["pivot"] - surf["origin"]) / surf["radius"])
            centers = points.new_tensor((joint["centers"] - surf["origin"]) / surf["radius"])
            hinge = points.new_tensor(joint["axis"])
            link = torch.as_tensor(q["point_link"], dtype=torch.long, device=points.device)
            other = 1 - link[first]
            # The force-only hinge task assigns half the force to each center.
            # The gripper belongs entirely to the opposite link.
            lever = 0.5 * torch.cross(hinge[None], centers - pivot, dim=-1)
            hinge_load = (lever @ loads[3:])[other]
            hinge_arm = torch.cross(hinge[None], points - pivot, dim=-1)
            valid = link[None, :] == other[:, None]
            hinge_band = projected_band(hinge_arm, normals, mu)[None] * valid[:, :, None]
        else:
            hinge_load = torch.zeros_like(moment)
            hinge_band = torch.zeros_like(grasp_band)
        self.band = torch.stack((grasp_band, hinge_band), dim=-2)
        projected = torch.stack((moment, hinge_load), dim=1)
        self.nominal = projected[..., 0] / self.cap
        self.extent = projected[..., 1:].abs().sum(-1)

    def _project(self, capacity, site):
        return project(capacity, self.nominal[site], self.extent[site])

    def features(self, capacity, site):
        return invariant_features(*self._project(capacity, site)).flatten(-2)

    def initial(self, future):
        """Score each holding group and pad using provisional locations for the remaining tips."""
        site = torch.arange(len(self.band), device=future.device)
        return self.features(self.band[site[None, :, None], future].sum(-3), site[None, :])

    def candidates(self, site, rest):
        """Each completion includes fixed previous tips and proxies for unchosen tips."""
        other = self.band[site[:, None], rest].sum(-3)
        return self.features(self.band[site] + other[:, None], site[:, None])

    def upper(self, site, tips):
        """Independent upper bound for diagnostics, in the units of the LP margin."""
        capacity = self.band[site[:, None], tips].sum(-3)
        return self._project(capacity, site)[4].amin(-1) * self.cap
