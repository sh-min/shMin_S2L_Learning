"""Gravity-only equilibrium at observed contact sites for the free sliding tips.

No measured outcome, trial direction, force schedule or network score enters
the optimizer. In local coordinates tip z points into the object. Maximize a
common margin from an inscribed octagonal friction cone and normal-force cap.
"""

import numpy as np
from scipy.optimize import linprog

RAMP = 0.15
BASE = 2.0
FIXED = 5.0
LIMIT = 10.0
MU = 0.6
POLICIES = ("base", "five", "mean", "balanced")


def solve(arms, rotations, required):
    arms = np.asarray(arms, float)
    R = np.asarray(rotations, float)
    required = np.asarray(required, float)
    k = len(arms)
    if not (
        arms.shape == (k, 3) and R.shape == (k, 3, 3) and required.shape == (3,) and k in (3, 4)
    ):
        raise ValueError("Wrong geometry")
    if not np.allclose(
        R.transpose(0, 2, 1) @ R, np.broadcast_to(np.eye(3), R.shape), atol=2.0e-7
    ) or not np.allclose(np.linalg.det(R), 1.0):
        raise ValueError("Wrong guide axes")
    A = np.zeros((6, 3 * k + 1))
    B = []
    b = []
    for i, (r, rot) in enumerate(zip(arms, R)):
        part = slice(3 * i, 3 * i + 3)
        A[:3, part] = np.cross(r, rot.T).T
        A[3:, part] = rot
        for angle in np.arange(8) * (np.pi / 4):
            a = np.zeros(3 * k + 1)
            a[part] = [np.cos(angle), np.sin(angle), -MU * np.cos(np.pi / 8)]
            a[-1] = 1.0
            B.append(a)
            b.append(0.0)
        cap = np.zeros(3 * k + 1)
        cap[3 * i + 2] = 1.0
        cap[-1] = 1.0
        B.append(cap)
        b.append(LIMIT)
    c = np.zeros(3 * k + 1)
    c[-1] = -1.0
    z = linprog(
        c,
        A_ub=B,
        b_ub=b,
        A_eq=A,
        b_eq=np.r_[np.zeros(3), required],
        bounds=[(-6, 6), (-6, 6), (0, LIMIT)] * k + [(0, None)],
        method="highs",
    )
    if z.status == 2:
        return None
    if not z.success:
        raise ValueError(z.message)
    f = z.x[:-1].reshape(k, 3)
    w = (R @ f[:, :, None])[:, :, 0]
    err_force = float(np.linalg.norm(w.sum(0) - required))
    err_torque = float(np.linalg.norm(np.cross(arms, w).sum(0)))
    slack = float(z.x[-1])
    if (
        max(err_force, err_torque) > 2e-6
        or np.max(np.linalg.norm(f[:, :2], axis=1) - MU * f[:, 2]) > 1.0e-6
        or np.max(np.dot(B, z.x) - b) > 2e-6
        or not np.isfinite(z.x).all()
    ):
        raise ValueError("Unverified equilibrium")
    return dict(
        guide_n=f.tolist(),
        world_n=w.tolist(),
        margin_n=slack,
        residual_n=err_force,
        residual_nm=err_torque,
    )


def plan(m, d, meta, groups):
    if meta["gripper_part"] or len(meta["bodies"]) != 1 or len(groups) != len(meta["tips"]):
        raise ValueError("Only one free object and round tips")
    obj = meta["bodies"][0]
    mass = meta["mass_kg"][obj]
    com = d.body(obj).xipos.copy() + meta["world_shift_m"]
    rots = np.array([d.body(n).xmat.reshape(3, 3) for n in meta["tips"]])
    if any(g["tool"] != "P" or g["part"] != obj for g in groups):
        raise ValueError("Invalid groups")
    np.testing.assert_allclose(
        rots[:, :, 2], -np.array([g["world_normal"] for g in groups]), atol=2.0e-7
    )
    arms = np.array([g["world_xyz_m"] for g in groups]) - com
    required = -mass * m.opt.gravity
    np.testing.assert_allclose(required, [0.0, 0.0, mass * 9.81], atol=1.0e-8)
    solution = solve(arms, rots, required)
    return dict(
        arms_m=arms.tolist(), R=rots.tolist(), support_n=required.tolist(), solution=solution
    )


def bias(plan, kind):
    if kind not in POLICIES:
        raise ValueError("Unknown force prescription")
    value = plan["solution"]
    if kind == "base" or (kind != "five" and (value is None or value["margin_n"] <= 1.0e-6)):
        return None
    k = len(plan["arms_m"])
    if kind == "balanced":
        return np.asarray(value["guide_n"])
    z = FIXED if kind == "five" else np.mean(np.array(value["guide_n"])[:, 2])
    return np.tile([0.0, 0.0, z], (k, 1))
