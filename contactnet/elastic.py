"""First-order equilibrium for round tips on linear guides, before slip.

The calculation is independent of MuJoCo. Forces act on the object. The wrench
convention is [moment, force] about the COM, positive directions in world axes.
This is a ranking feature. Contact detachment, impacts and damping require simulation.
"""

import numpy as np

K_TANGENT = 6000.0
K_NORMAL = 1800.0


def response(arms, normals, loads, preload=5.0):
    r = np.asarray(arms, dtype=float)
    n = np.asarray(normals, dtype=float)
    w = np.asarray(loads, dtype=float)
    if (
        r.shape not in ((3, 3), (4, 3))
        or n.shape != r.shape
        or w.ndim != 2
        or w.shape[1] != 6
        or not len(w)
        or not np.isfinite(w).all()
        or not np.isfinite(r).all()
        or not np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5, rtol=0)
        or not np.isfinite(preload)
        or preload < 0
    ):
        raise ValueError("Invalid geometry or loading")
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    length = max(1e-4, np.linalg.norm(r, axis=1).max())
    identity = np.eye(3)
    # rigid displacement of each contact = (length * rotation, translation) @ A
    A = np.hstack([np.vstack([np.cross(a / length, identity).T, identity]) for a in r])
    K = np.zeros((3 * len(n),) * 2)
    for j, normal in enumerate(n):
        K[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] = K_TANGENT * identity + (
            K_NORMAL - K_TANGENT
        ) * np.outer(normal, normal)
    stiffness = A @ K @ A.T
    external = w.copy()
    external[:, :3] /= length
    initial = (-preload * n).reshape(-1)
    displacement = (external + A @ initial) @ np.linalg.pinv(stiffness, rcond=1e-10, hermitian=True)
    reactions = initial - displacement @ A @ K
    residual = np.linalg.norm(reactions @ A.T + external, axis=1)
    u = displacement.copy()
    u[:, :3] /= length
    f = reactions.reshape(len(w), len(n), 3)
    normal = -np.einsum("bki,ki->bk", f, n)
    tangent = np.linalg.norm(f + normal[:, :, None] * n[None], axis=2)
    return dict(
        displacement=u,
        reactions=f,
        residual=residual,
        normal=normal,
        tangent=tangent,
        rank=int(np.linalg.matrix_rank(stiffness, tol=np.linalg.norm(stiffness, ord=2) * 1e-10)),
    )


def stability(arms, normals, weight, push=5.0, preload=5.0, cap=10.0, mu=0.6):
    if not np.all(np.isfinite([weight, push, cap, mu])) or min(weight, cap, mu) <= 0 or push < 0:
        raise ValueError("Invalid forces or friction")
    loads = np.zeros((7, 6))
    loads[:, 5] = -weight
    loads[1:4, 3:] += push * np.eye(3)
    loads[4:, 3:] -= push * np.eye(3)
    q = response(arms, normals, loads, preload)
    x = q["displacement"]
    normal = q["normal"]
    # The minimum is dimensionless, normalized by the corresponding admissible bound.
    slack = np.minimum.reduce(
        [
            normal.min(1) / cap,
            1.0 - normal.max(1) / cap,
            (mu * normal - q["tangent"]).min(1) / (mu * cap),
            1.0 - np.linalg.norm(x[:, :3], axis=1) / np.deg2rad(10.0),
            1.0 - np.linalg.norm(x[:, 3:], axis=1) / 0.010,
        ]
    )
    if q["rank"] != 6 or (q["residual"] > 1e-6).any():
        slack[:] = -1e6
    # Worst of gravity-only and directional margins. No realized direction enters selection.
    both = np.minimum(slack[0], slack[1:])
    return dict(
        held=bool(slack[0] >= -1e-8),
        directions=int(sum(both >= -1e-8)),
        mean=float(np.clip(both, -1.0, 1.0).mean()),
        minimum=float(both.min()),
        gravity=float(slack[0]),
        rank=q["rank"],
        signed=slack.tolist(),
    )
