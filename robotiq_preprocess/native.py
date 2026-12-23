"""Build a sampled parallel branch of the project's pinned 2F-85 linkage.

Run with the contact-transfer venv. The native tree, joint limits, pad geometry
and loop solver belong to contact_transfer. This script takes a read-only snapshot
of collision bounds and transforms for offline site generation.
"""

import argparse
import os
from pathlib import Path
import json
import hashlib
from itertools import product
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CT = Path(os.environ.get("CONTACT_TRANSFER", ROOT.parent / "scale-aware-contact-transfer"))
SIGNS = np.array(list(product([-1.0, 1.0], repeat=3)))


def generate(src, dest, distal_offset=0.010):
    import mujoco as mj
    from contact_transfer.robotiq import solve_native_aperture, calibration_id, settings

    cfg = settings()
    source = src / ".cache/robotiq_2f85"
    report = json.loads((src / "outputs/robotiq_2f85/report.json").read_text())
    manifest = json.loads(
        (src / "examples/recordings/full_tasks/panel/provenance/robotiq-provenance.json").read_text()
    )
    if (
        not report["passed"]
        or report["settings"] != cfg
        or report["input_id"] != calibration_id(source)
        or cfg["native_revision"] != manifest["revision"]
    ):
        raise ValueError("Unverified native clamp test")
    for rel, row in manifest["files"].items():
        if (
            rel.endswith((".stl", ".xml"))
            and hashlib.sha256((source / rel).read_bytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError(f"Unverified native geometry {rel}")
    m = mj.MjModel.from_xml_path(str(source / "2f85.xml"))
    d = mj.MjData(m)
    ids = np.flatnonzero(m.geom_group == 3)
    names = []
    vertices = []
    for i in ids:
        name = m.body(int(m.geom_bodyid[i])).name
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
            x = SIGNS * m.geom_size[i]
        elif m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            sub = int(m.geom_dataid[i])
            start = int(m.mesh_vertadr[sub])
            x = m.mesh_vert[start : start + m.mesh_vertnum[sub]].astype(float)
        else:
            raise ValueError("Unsupported collision primitive")
        vertices.append(x)
        names.append(name)
    widths = np.arange(round(cfg["manufacturer_stroke_m"] * 2000), 1, -1) / 2000.0
    items = []
    print("profile", cfg["id"], "boxes", names, flush=True)
    for k, width in enumerate(widths):
        q, g = solve_native_aperture(m, d, float(width))
        eq = d.efc_pos[d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY]
        if np.max(abs(eq)) > 1.0e-8:
            raise ValueError("Open native linkage")
        R = g["rotation"]
        points = np.array(
            [
                p + distal_offset * d.geom_xmat[geo[0]].reshape(3, 3)[:, 2]
                for p, geo in zip(g["points"], g["pad_geoms"])
            ]
        )
        center = points.mean(0)
        aperture = (points[0] - points[1]) @ R[:, 1]
        np.testing.assert_allclose(
            (points - center) @ R, [[0, aperture / 2, 0], [0, -aperture / 2, 0]], atol=1.0e-7
        )
        boxes = []
        for i, x in zip(ids, vertices):
            local = (x @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - center) @ R
            boxes.append([local.min(0), local.max(0)])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = center
        items.append(
            dict(
                width=width,
                aperture=aperture,
                q=q,
                boxes=np.array(boxes),
                native_from_tcp=T,
                pad_normals=g["normals"] @ R,
                loop_residual=max(abs(eq)),
            )
        )
        if k % 40 == 0:
            print(k, width, aperture, flush=True)
    packed = {key: np.stack([v[key] for v in items[::-1]]) for key in items[0]}
    if not (np.diff(packed["aperture"]) > 0).all():
        raise ValueError("Expected monotonic stroke")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f,
            **packed,
            names=np.array(names),
            settings=json.dumps(cfg),
            offset=distal_offset,
            joint_names=[m.joint(i).name for i in range(m.njnt)],
            calibration_id=report["input_id"],
            source_sha=manifest["files"]["2f85.xml"]["sha256"],
        )
    dest.with_suffix(".tmp").replace(dest)
    print("calibrated block only, mean N", report["mean_jaw_force_N"])
    print("sampled positions", len(items), "max loop residual", packed["loop_residual"].max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=CT)
    p.add_argument("--out", type=Path, default=ROOT / "processed/robotiq/native.npz")
    args = p.parse_args()
    generate(args.source, args.out)
