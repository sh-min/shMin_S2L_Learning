"""One 2F-85 plus two or three round tips, using the two-finger model of v6.2 Eq. (11).

The paired point forces on a single body share the available closing budget.
The grasp center never acts as an independent external six-axis actuator.
"""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .data import key, observation
from .teacher import condition, rho, validate
from .articulated import group_links
from robotiq_preprocess.profile import ACTIVE as GEOM, NATIVE, PROFILE

ROOT = Path(__file__).resolve().parents[1]
VERSION = "robotiq_dual_pad_v1"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def native():
    with np.load(NATIVE, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["settings"] = json.loads(str(d["settings"]))
    d["hash"] = digest(NATIVE)
    return d


def gripper_settings(equal=False):
    settings = native()["settings"]
    cap = float(settings["declared_simulation_force_limit_per_jaw_N"])
    command = float(settings["nominal_force_command_per_jaw_N"])
    return dict(
        model="robotiq_2f85",
        schema=VERSION,
        normal_cap_n=(5.0 if equal else cap),
        sum_cap_n=(10.0 if equal else 2 * command),
        min_normal_n=1.0,
        moment_limits_nm=settings["external_moment_component_limits_Nm"],
        force_limit_n=settings["external_force_component_limit_N"],
        matched=bool(equal),
        source=settings["native_revision"],
        native_sha256=native()["hash"],
    )


def task_for(data, equal=False):
    name = "arctic_pilot.json" if data == "arctic" else "pilot.json"
    task = json.loads((ROOT / "contactnet" / name).read_text())
    validate(task)
    if task["profiles"] != ["PPP", "PPPP"] or task["normal_cap_n"] != 10 or task["mu"] != 0.6:
        raise ValueError("Expected matched point-only 10 N, mu=0.6 pilot")
    # Keep the original point profiles as the encoding template and record
    # the active equipment separately to preserve point checkpoint semantics.
    return dict(task, gripper=gripper_settings(equal), mixed_profiles=["GPP", "GPPP"])


def finger_limits(w, cap, limits, points, normals, pinch):
    """Apply the normal and closing limits and the gripper-frame resultant bounds."""
    spec, R = pinch
    if spec["schema"] != VERSION or np.any(np.asarray(spec["moment_limits_nm"]) <= 0):
        raise ValueError("Unknown 2F-85 constraints")
    if (
        not np.allclose(R.T @ R, np.eye(3), atol=2.0e-6)
        or np.linalg.det(R) < 0.99999
        or normals[0] @ R[:, 1] < 0.939
        or normals[1] @ R[:, 1] > -0.939
    ):
        raise ValueError("Mismatched pinch orientation")
    # Columns 0..7 and 8..15 are the two friction pyramids. Limit both the
    # surface normal magnitude and the actual closing-axis effort. A positive
    # preload rules out treating a detached finger as a bilateral hold.
    limit = spec["normal_cap_n"]
    floor = spec["min_normal_n"]
    if not 0.0 < floor <= limit or not 2 * floor <= spec["sum_cap_n"] <= 2 * limit:
        raise ValueError("Invalid jaw force envelope")
    limits[:2] = limit
    axial = np.zeros((2, w.shape[1]))
    axial[0, :8] = R[:, 1] @ w[3:6, :8]
    axial[1, 8:16] = -R[:, 1] @ w[3:6, 8:16]
    coupled = np.stack((cap[:2].sum(0), axial.sum(0)))
    # Translate the local wrench to the actual center of the pinch.
    center = (points[0] + points[1]) * 0.5
    load = np.zeros((6, w.shape[1]))
    f = w[3:6, :16]
    tau = w[:3, :16] - np.cross(center, f.T).T
    load[:3, :16] = R.T @ tau
    load[3:, :16] = R.T @ f
    bounds = np.r_[spec["moment_limits_nm"], [spec["force_limit_n"]] * 3]
    A = np.vstack((cap, -cap[:2], axial, -axial, coupled, load, -load))
    rhs = np.r_[
        limits, [-floor] * 2, [limit] * 2, [-floor] * 2, [spec["sum_cap_n"]] * 2, bounds, bounds
    ]
    return A, rhs


def score_pinch(q, anchors, task):
    if q["profile"] not in task["mixed_profiles"] or q["profile"][0] != "G":
        raise ValueError("Expected one leading 2F-85 proposal")
    s = q["surf"]
    pair = q["pinch"]
    j = q["sites"][anchors[0]]
    ids = list(anchors[1:])
    points = np.vstack((pair["xyz"][j], s["xyz"][ids]))
    normals = np.vstack((pair["normal"][j], s["normal"][ids]))
    links = None
    if "joint" in q:
        links = q["point_link"][[anchors[0], *anchors]]
    return rho(
        points,
        normals,
        "P" * len(points),
        [None] * len(points),
        task,
        joint=q.get("joint"),
        links=links,
        pinch=(task["gripper"], pair["rotation"][j]),
    )


@lru_cache(maxsize=10)
def catalog(oid, signature, mask_hash):
    path = GEOM / "sites" / f"obj_{oid:06d}.npz"
    mask = GEOM / "blocked" / path.name
    if digest(path) != signature or digest(mask) != mask_hash:
        raise ValueError("Site catalog changed")
    with np.load(path, allow_pickle=False) as z, np.load(mask, allow_pickle=False) as b:
        if b["hash"] != signature or z["native"] != native()["hash"] or int(z["oid"]) != oid:
            raise ValueError("Inconsistent 2F-85 catalog")
        return dict(
            **{k: z[k] for k in ("points", "index", "xyz", "normal", "rotation", "align", "surface")},
            blocked=b["packed"],
        )


def registry(data, split):
    path = GEOM / "frames" / f"{data}_{split}.jsonl"
    with path.open() as stream:
        header = json.loads(next(stream))
        if (
            header["dataset"] != data
            or header.get("catalog", "standard") != PROFILE
            or header["split"] != split
            or header["native"] != native()["hash"]
        ):
            raise ValueError("Invalid frame catalog")
        rows = {tuple(r["key"]): r for r in map(json.loads, stream)}
    return header, rows


def attach(obs, header, record, *, loader=catalog):
    """Transform reference jaw pairs into the current scene. No target labels are read."""
    meta = obs["meta"]
    if tuple(record["key"]) != key(meta) or record["signature"] != meta["signature"]:
        raise ValueError("Frame/pose mismatch")
    if record["links"] != meta.get("link_ids", [meta["object_id"]]):
        raise ValueError("Wrong link catalog")
    count = len(obs["surf"]["xyz"])
    if count != 2048 * len(record["links"]):
        raise ValueError("Unexpected surface size")
    layers = []
    for j, (oid, ids) in enumerate(zip(record["links"], record["poses"], strict=True)):
        if not ids:
            continue
        c = loader(oid, header["sites"][str(oid)], header["blocked"][str(oid)])
        if "joint" not in obs and str(c["surface"]) != meta["surface"]:
            raise ValueError("Surface changed")
        if "joint" in obs:
            t = obs["joint"]["transforms"][j]
            R, x = t[:3, :3], t[:3, 3]
        else:
            R, x = np.eye(3), np.zeros(3)
        blocked = np.zeros((len(ids), count // 8), np.uint8)
        blocked[:, j * 256 : (j + 1) * 256] = c["blocked"][ids]
        a = c["points"][ids] + 2048 * j
        layers.append(
            dict(
                anchor=a,
                index=c["index"][ids],
                catalog_id=ids,
                object_id=np.full(len(ids), oid),
                xyz=c["xyz"][ids] @ R.T + x,
                normal=c["normal"][ids] @ R.T,
                rotation=R @ c["rotation"][ids],
                blocked=blocked,
                align=c["align"][ids],
            )
        )
    if not layers:
        return None
    pair = {k: np.concatenate([l[k] for l in layers]) for k in layers[0]}
    ids = pair["anchor"]
    if (
        len(set(ids)) != len(ids)
        or not np.allclose(obs["surf"]["xyz"][ids], pair["xyz"][:, 0], atol=1.0e-6)
        or not np.allclose(obs["surf"]["normal"][ids], pair["normal"][:, 0], atol=1.0e-6)
    ):
        raise ValueError("Incorrect local-to-scene mapping")
    pair["width"] = native()["aperture"][pair["index"]]
    return pair


def query(obs, task, profile, pair):
    if profile not in task["mixed_profiles"] or pair is None:
        raise ValueError("Unavailable mixed query")
    q = condition(obs, task, "P" * len(profile))
    q["inputs"]["profile"][0] = 2
    ids = pair["anchor"]
    # 13 real-valued channels, active only at eligible grasp sites.
    # Force limits are shared across the task. Encode orientation, partner
    # normal and normalized width rather than a fictitious force-only box.
    site = q["site_features"]
    site[ids] = np.column_stack(
        (pair["rotation"].reshape(-1, 9), pair["normal"][:, 1], pair["width"] / 0.085)
    )
    return dict(
        q,
        profile=profile,
        pinch=pair,
        sites={int(a): j for j, a in enumerate(ids)},
        gripper=task["gripper"],
    )


def canonical_profile(part):
    """Recover the location of G in smallest-slot order, regardless of decoding order."""
    order = sorted(set(part) - {-1}, key=part.index)
    return "".join("G" if idx == 0 else "P" for idx in order)


def assignments(q, parts, budget):
    """Enumerate compatible holding groups, then retain up to budget balanced proposals.

    Internally G is decoded first so subsequent tips can respect its closing
    path. The remaining groups retain canonical order. Each partition's arm
    interface assignment is recoverable using canonical_profile().
    """
    m = len(q["profile"])
    slots = np.asarray(q["pinch"]["anchor"])
    available = set(q["point_link"][slots]) if "point_link" in q else {0}
    bins = [[] for _ in range(m)]
    for i, part in enumerate(parts):
        links = group_links(q, part) if "joint" in q else np.zeros(m, int)
        for g in range(m):
            if links[g] not in available:
                continue
            perm = [g] + [h for h in range(m) if h != g]
            assignment = [perm.index(h) if h >= 0 else -1 for h in part]
            ids = np.flatnonzero(np.asarray(part) == g)
            near = q["dist"][np.ix_(ids, slots)].min(1)
            bins[g].append((float(near.mean()), i, assignment))
    # Keep the nearest candidate for each legal G position first. Cycle
    # through positions, then stop at the original PRN proposal budget.
    for values in bins:
        values.sort()
    rows = []
    while len(rows) < budget and any(bins):
        for v in sorted([b for b in bins if b], key=lambda v: v[0][:2]):
            rows.append(v.pop(0)[2])
            if len(rows) == budget:
                break
    return rows


def export_grasp(q, anchor):
    pair = q["pinch"]
    j = q["sites"][anchor]
    k = int(pair["index"][j])
    d = native()
    obj_from_tcp = np.eye(4)
    obj_from_tcp[:3, :3] = pair["rotation"][j]
    obj_from_tcp[:3, 3] = pair["xyz"][j].mean(0)
    obj_from_native = obj_from_tcp @ np.linalg.inv(d["native_from_tcp"][k])
    return dict(
        object_id=int(pair["object_id"][j]),
        pose_index=int(pair["catalog_id"][j]),
        pair_xyz_m=pair["xyz"][j].tolist(),
        pair_normal=pair["normal"][j].tolist(),
        width_at_contact_m=float(pair["width"][j]),
        nominal_pad_center_width_m=float(d["width"][k]),
        T_object_from_tcp=obj_from_tcp.tolist(),
        T_object_from_native=obj_from_native.tolist(),
        joint_names=d["joint_names"].tolist(),
        qpos_rad=d["q"][k].tolist(),
    )
