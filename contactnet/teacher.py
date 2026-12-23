"""Fixed-anchor teacher, v6.2 Sec. III-B. Object frame, SI, moment-first."""

from itertools import product
import zlib
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, hstack, csr_matrix, kron
from scipy.spatial import cKDTree
from .articulated import group_links

LABEL_VERSION = "boxLP-v2"


def validate(task):
    e = np.asarray(task["ED"], float)
    if (
        e.ndim != 2
        or e.shape[0] != 6
        or not 1 <= e.shape[1] <= 6
        or not np.isfinite(e).all()
        or np.linalg.matrix_rank(e) != e.shape[1]
    ):
        raise ValueError("ED must have 1..6 independent wrench columns")
    w = np.asarray(task["w_ext"], float)
    if w.shape != (6,) or not np.isfinite(w).all():
        raise ValueError("w_ext must be a finite 6-vector")
    twist = np.asarray(task.get("desired_twist", [0.0] * 6), float)
    phase = task.get("phase", 0.0)
    if (
        twist.shape != (6,)
        or not np.isfinite(twist).all()
        or not np.isscalar(phase)
        or not np.isfinite(phase)
    ):
        raise ValueError("Expected a finite six-dimensional twist and a scalar phase")
    if not 0 <= task["mu"] < np.inf or not 0 < task["normal_cap_n"] < np.inf:
        raise ValueError("Invalid friction or force cap")
    if (
        not isinstance(task["profiles"], list)
        or not task["profiles"]
        or any(
            not isinstance(p, str) or len(p) not in (3, 4) or set(p) - set("PG")
            for p in task["profiles"]
        )
    ):
        raise ValueError("Profiles must contain three or four P/G entries")
    if len(task["profiles"]) != len(set(task["profiles"])):
        raise ValueError("Repeated capability profile")
    if any("G" in p for p in task["profiles"]) and not task.get("sites"):
        raise ValueError("G requires explicit, calibrated holding sites")
    if "joint" in task:
        joint = task["joint"]
        if (
            joint.get("type") != "passive_revolute"
            or joint.get("load") != "equal_at_surface_centers"
            or not 0 <= joint.get("friction_nm", -1) < np.inf
            or np.any(w[:3])
            or np.any(e[:3])
            or any("G" in p for p in task["profiles"])
        ):
            raise ValueError("Hinge pilot requires force-only loads at both centers and P contacts")
    for entries in task.get("sites", {}).values():
        for site in entries:
            rot = np.asarray(site["rotation"], float)
            lim = np.asarray(site["force_limits_n"], float)
            if (
                type(site.get("point")) is not int
                or site["point"] < 0
                or not site.get("surface")
                or rot.shape != (3, 3)
                or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
                or np.linalg.det(rot) < 0.999
                or lim.shape != (3,)
                or not np.isfinite(lim).all()
                or min(lim) <= 0
                or not 0 < site["aperture_m"] < np.inf
            ):
                raise ValueError("Invalid G site frame, aperture, or force bound")


def generalized(load, joint):
    """Equal forces through the two link centers in their midpoint frame.

    The last generalized load is the moving link moment about the free axis.
    """
    load = np.asarray(load, float)
    arm = joint["centers"][1] - joint["pivot"]
    torque_map = 0.5 * np.cross(joint["axis"], arm)
    return np.concatenate([load, np.expand_dims(torque_map @ load[3:], axis=0)], axis=0)


def rho(points, normals, profile, sites, task, *, joint=None, links=None, pinch=None):
    """Maximize one common margin with independent reactions per box vertex.

    For P, nonnegative coefficients weight eight inscribed friction rays.
    G by itself uses the supplied local force box of Eq. (12). In the separate
    2F-85 model of Eq. (11), pinch identifies the first two P columns as jaws.
    """
    if not (len(points) == len(normals) == len(profile) == len(sites)):
        raise ValueError("Anchor count mismatch")
    if pinch is not None and (
        not profile.startswith("PP")
        or set(profile) != {"P"}
        or (links is not None and links[0] != links[1])
    ):
        raise ValueError("2F-85 requires two point contacts on one link")
    blocks, bounds, caps = [], [], []
    if joint is not None:
        if "joint" not in task or links is None or len(links) != len(points) or set(links) != {0, 1}:
            raise ValueError("Hinge balance needs contacts on both links and a declared load model")
        if not np.isclose(np.linalg.norm(joint["axis"]), 1.0, atol=1.0e-6):
            raise ValueError("Expected a unit hinge axis")
        if not np.allclose(joint["centers"].sum(0), 0.0, atol=1.0e-6):
            raise ValueError("Task origin must be the midpoint of link centers")
    for index, (p, n, typ, site) in enumerate(zip(points, normals, profile, sites)):
        if typ == "P":
            n = np.asarray(n, float)
            if not np.isclose(np.linalg.norm(n), 1, atol=1e-5):
                raise ValueError("Expected an outward unit normal")
            n = n / np.linalg.norm(n)
            a = np.cross(n, np.eye(3)[abs(n).argmin()])
            a /= np.linalg.norm(a)
            b = np.cross(n, a)
            theta = np.arange(8) * np.pi / 4
            rays = n + task["mu"] * (np.outer(np.cos(theta), a) + np.outer(np.sin(theta), b))
            caps.append(slice(len(bounds), len(bounds) + 8))
            bounds.extend([(0, None)] * 8)
        elif typ == "G" and site is not None:
            rays = np.asarray(site["rotation"], float).T
            bounds.extend([(-v, v) for v in site["force_limits_n"]])
        else:
            raise ValueError("Missing or unsupported interface")
        block = np.column_stack((np.cross(p, rays), rays)).T
        if joint is not None:
            # A free hinge can transmit force and transverse moments. The
            # remaining torque component around its axis must balance independently.
            row = (
                np.cross(np.asarray(p) - joint["pivot"], rays) @ joint["axis"]
                if links[index] == 1
                else np.zeros(len(rays))
            )
            block = np.vstack((block, row))
        blocks.append(block)
    if joint is not None and task["joint"]["friction_nm"] > 0:
        limit = task["joint"]["friction_nm"]
        blocks.append(np.eye(7)[:, -1:])
        bounds.append((-limit, limit))
    w = np.concatenate(blocks, axis=1)
    cap = np.zeros((len(caps), len(bounds)))
    for i, columns in enumerate(caps):
        cap[i, columns] = 1
    ed = np.asarray(task["ED"], float)
    nominal = np.array(task["w_ext"], float)
    if joint is not None:
        ed = generalized(ed, joint)
        nominal = generalized(nominal, joint)
    dirs = np.asarray(list(product((-1, 1), repeat=ed.shape[1]))) @ ed.T
    k = len(dirs)
    # W lambda_v - rho ED v = w_ext, with the object-on-agent sign convention.
    eq = hstack((kron(eye(k), w, format="csr"), csr_matrix(-dirs.reshape(-1, 1))), format="csr")
    limits = np.full(len(caps), task["normal_cap_n"], dtype=float)
    if pinch is not None:
        from .pinch import finger_limits

        cap, limits = finger_limits(w, cap, limits, points, normals, pinch)
    ub = hstack((kron(eye(k), cap, format="csr"), csr_matrix((k * len(cap), 1)))) if caps else None
    rhs = np.tile(limits, k) if caps else None
    problem = dict(
        c=np.r_[np.zeros(k * w.shape[1]), -1.0],
        A_ub=ub,
        b_ub=rhs,
        A_eq=eq,
        b_eq=np.tile(nominal, k),
        bounds=bounds * k + [(0, None)],
    )
    # Nearly dependent contact rays can return HiGHS status "Unknown" for
    # dual simplex. Require a definite infeasibility or a checked primal solution.
    for method, presolve in (("highs", True), ("highs-ipm", True), ("highs-ipm", False)):
        opt = linprog(**problem, method=method, options={"presolve": presolve})
        if opt.status == 2:
            return None
        if opt.success and np.isfinite(opt.x).all():
            residual = max(
                np.max(np.abs(opt.eqlin.residual)),
                -opt.lower.residual.min(),
                -opt.upper.residual.min(),
                -opt.ineqlin.residual.min(initial=0.0),
            )
            if residual < 1e-6:
                return max(0.0, float(opt.x[-1]))
    raise RuntimeError(f"Unresolved LP for {profile}: {opt.message}; positions={points!r}")


def partitions(obs, m, budget, rng):
    """Bounded proposals. Canonical group order is by smallest active slot."""
    active = np.flatnonzero(obs["inputs"]["active"]).tolist()
    links = obs.get("slot_link")
    if len(active) < m or (links is not None and len(set(links[active])) > m):
        return []
    centers = obs["inputs"]["units"][:, :3]
    candidates = set()
    for it in range(8 * budget):
        groups = [[s] for s in active]
        while len(groups) > m:
            if links is not None:
                a1, a2 = np.triu_indices(len(groups), 1)
                ids = links[[g[0] for g in groups]]
                same = ids[a1] == ids[a2]
                a1, a2 = a1[same], a2[same]
            if it % 2 == 0:
                mean = np.array([centers[g].mean(0) for g in groups])
                i, j = np.triu_indices(len(groups), 1) if links is None else (a1, a2)
                distances = np.linalg.norm(mean[i] - mean[j], axis=1)
                if it:
                    distances += rng.gumbel(size=len(i)) * 0.2
                k = distances.argmin()
                a, b = i[k], j[k]
            elif links is None:
                a, b = sorted(rng.choice(len(groups), 2, replace=False))
            else:
                k = rng.integers(len(a1))
                a, b = a1[k], a2[k]
            groups[a].extend(groups.pop(b))
        label = [-1] * len(obs["inputs"]["active"])
        for j, group in enumerate(groups):
            for s in group:
                label[s] = j
        candidates.add(tuple(label))
        if len(candidates) == budget or len(active) == m:
            break
    return [list(p) for p in sorted(candidates)]


def network_wrench(wrench, origin, radius):
    """Match normalized positions x=(p-origin)/radius with their wrench moment arms.

    Accept a six-vector or a 6 x d matrix. The LP always retains the physical
    object-frame wrench, including the original SI moment about the object origin.
    """
    out = np.array(wrench, dtype=np.float64, copy=True)
    out[:3] = (out[:3] - np.cross(origin, out[3:].T).T) / radius
    return out


def condition(obs, task, profile):
    """Return a shallow copy so independent profile queries cannot change each other."""
    if profile not in task["profiles"]:
        raise ValueError("Unknown task profile")
    if "joint" in obs and "joint" not in task:
        raise ValueError("An articulated scene needs an explicit hinge task")
    oid = str(obs["meta"]["object_id"])
    surf = obs["surf"]
    sites = {}
    site_features = np.zeros((len(surf["xyz"]), 13), np.float32)
    for site in task.get("sites", {}).get(oid, []):
        j = site["point"]
        if not 0 <= j < len(site_features) or j in sites or site["surface"] != surf["fingerprint"]:
            raise ValueError("G site must be unique and match this point cloud fingerprint")
        sites[j] = site
        site_features[j] = np.r_[np.ravel(site["rotation"]), site["force_limits_n"], site["aperture_m"]]
    if profile.count("G") > len(sites):
        return None
    pids = np.zeros(4, np.int64)
    pids[: len(profile)] = [1 if p == "P" else 2 for p in profile]
    origin, radius = surf["origin"], surf["radius"]
    ed = network_wrench(task["ED"], origin, radius)
    twist = np.array(task.get("desired_twist", [0.0] * 6), dtype=float)
    # Object-origin linear velocity to centroid velocity in normalized coordinates.
    twist[3:] = (twist[3:] + np.cross(twist[:3], origin)) / radius
    padded = np.zeros((6, 6))
    padded[:, : ed.shape[1]] = ed
    context = np.r_[
        network_wrench(task["w_ext"], origin, radius),
        padded.ravel(),
        task["mu"],
        task["normal_cap_n"],
        twist,
        task.get("phase", 0.0),
        float("phase" in task),
    ]
    inputs = dict(obs["inputs"], profile=pids, context=context.astype("f"))
    if "dist" in obs:
        return dict(obs, inputs=inputs, profile=profile, sites=sites, site_features=site_features)
    points = surf["features"]
    dist = np.full((len(inputs["active"]), len(points)), np.inf, np.float32)
    for u in np.flatnonzero(inputs["active"]):
        tree = cKDTree(obs["features"][obs["slot"] == u])
        if "slot_link" in obs:
            same = obs["slot_link"][u] == obs["point_link"]
            # A separate hard mask enforces eligibility. Finite values keep
            # learned distance features well-defined outside the valid link.
            dist[u] = 4.0
            dist[u, same] = tree.query(points[same])[0]
        else:
            dist[u] = tree.query(points)[0]
    return dict(
        obs, inputs=inputs, profile=profile, sites=sites, site_features=site_features, dist=dist
    )


def group_dist(q, part):
    return np.stack([q["dist"][np.asarray(part) == j].min(0) for j in range(len(q["profile"]))])


def eligible(q, group, prefix, part=None):
    mask = np.ones(len(q["surf"]["xyz"]), bool)
    if q["profile"][group] == "G":
        mask[:] = False
        mask[list(q["sites"])] = True
    elif q["profile"][group + 1 :].count("G") >= len(set(q["sites"]) - set(prefix)):
        mask[list(q["sites"])] = False
    mask[list(prefix)] = False
    if "pinch" in q and group:
        k = q["sites"].get(prefix[0])
        if k is None:
            raise ValueError("Unrecognized gripper pose")
        mask &= ~np.unpackbits(q["pinch"]["blocked"][k]).astype(bool)
    if "point_link" in q:
        if part is None:
            raise ValueError("Need a partition for link eligibility")
        mask &= q["point_link"] == group_links(q, part)[group]
    return mask


def score(q, anchors, task, part=None):
    if len(anchors) != len(q["profile"]) or any(
        not 0 <= j < len(q["surf"]["xyz"]) or not eligible(q, i, anchors[:i], part)[j]
        for i, j in enumerate(anchors)
    ):
        raise ValueError("Invalid or repeated anchor")
    surf = q["surf"]
    if "pinch" in q:
        from .pinch import score_pinch

        return score_pinch(q, anchors, task)
    return rho(
        surf["xyz"][list(anchors)],
        surf["normal"][list(anchors)],
        q["profile"],
        [q["sites"].get(j) for j in anchors],
        task,
        joint=q.get("joint"),
        links=q["point_link"][list(anchors)] if "joint" in q else None,
    )


def search_rng(q, seed, part=None):
    """Stable streams across different search budgets and candidate sort orders."""
    meta = q["meta"]
    clip_id = zlib.crc32(meta["clip"].encode())
    stream = [seed, clip_id, meta["row"], meta["object_id"]]
    if part is not None:
        stream.extend(j + 1 for j in part)
    return np.random.default_rng(stream)


def proposals(q, budget, seed):
    # This function is shared by the teacher and inference, without GT injection.
    rng = search_rng(q, seed)
    parts = partitions(q, len(q["profile"]), budget, rng)
    if "pinch" in q:
        from .pinch import assignments

        return assignments(q, parts, budget)
    return parts


def label(q, task, budget, trials, seed):
    rows = []
    memo = {}
    for part in proposals(q, budget, seed):
        rng = search_rng(q, seed, part)
        dist = group_dist(q, part)
        tuples = []
        seen = set()
        for attempt in range(trials):
            chosen = []
            for i, d in enumerate(dist):
                cost = (
                    d if not attempt else d + rng.gumbel(size=len(d)) * (0.08 if attempt % 3 else 0.25)
                )
                j = np.where(eligible(q, i, chosen, part), cost, np.inf).argmin()
                chosen.append(int(j))
            k = tuple(chosen)
            if k in seen:
                continue
            seen.add(k)
            if k not in memo:
                memo[k] = score(q, k, task, part)
            margin = memo[k]
            tuples.append(dict(anchors=chosen, feasible=margin is not None, rho=margin))
        rows.append(dict(part=part, tuples=tuples))
    return dict(meta=q["meta"], profile=q["profile"], candidates=rows)


def label_job(job):
    """Score the requested profiles of one observation in an isolated CPU worker."""
    from .data import observation

    root, item, config = job
    obs = observation(root, item)
    task = config["task"]
    rows = []
    for profile in task["profiles"]:
        if int(obs["inputs"]["active"].sum()) < len(profile):
            continue
        q = condition(obs, task, profile)
        if q is not None:
            rows.append(label(q, task, config["partitions"], config["trials"], config["seed"]))
    return rows
