"""Recover the native 2F-85 mesh at the actual decoded postures on the laptop example."""

import argparse
from pathlib import Path
import json
import numpy as np
from .native import ROOT, CT

RUN = ROOT / "runs/robotiq_study"


def meshes(m, d, result):
    import mujoco as mj
    from contact_transfer.robotiq import grip_geometry

    g = result["gripper"]
    if list(g["joint_names"]) != [m.joint(i).name for i in range(m.njnt)]:
        raise ValueError("Joint order changed")
    d.qpos[:] = g["qpos_rad"]
    mj.mj_forward(m, d)
    T = np.asarray(g["T_object_from_native"])
    center = np.asarray(g["T_object_from_tcp"])
    a = grip_geometry(m, d)
    actual = np.asarray(
        [p + 0.010 * d.geom_xmat[i[0]].reshape(3, 3)[:, 2] for p, i in zip(a["points"], a["pad_geoms"])]
    )
    err = np.linalg.norm(actual @ T[:3, :3].T + T[:3, 3] - np.array(g["pair_xyz_m"]), axis=1).max()
    if err > 0.00015 or abs(a["aperture"] - g["nominal_pad_center_width_m"]) > 1.0e-7:
        raise ValueError("Predicted jaw pose differs from native linkage")
    print("pad center tolerance (mm)", err * 1000)
    vertices = []
    colors = []
    faces = []
    for i in np.flatnonzero(m.geom_group == 2):
        mesh = int(m.geom_dataid[i])
        if mesh < 0:
            continue
        name = m.mesh(mesh).name
        start = m.mesh_vertadr[mesh]
        a = m.mesh_vert[start : start + m.mesh_vertnum[mesh]].astype(float)
        a = a @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        xyz = a @ T[:3, :3].T + T[:3, 3]
        first = m.mesh_faceadr[mesh]
        tri = m.mesh_face[first : first + m.mesh_facenum[mesh]].astype(int)
        faces.append(tri + sum(map(len, vertices)))
        vertices.append(xyz)
        color = (237, 138, 64) if "pad" in name else (49, 75, 96) if "base" in name else (91, 113, 133)
        colors.append(np.tile(color, (len(xyz), 1)))
    return dict(
        vertices=np.concatenate(vertices), faces=np.concatenate(faces), colors=np.concatenate(colors)
    )


def run(name, method):
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(CT / ".cache/robotiq_2f85/2f85.xml"))
    d = mj.MjData(m)
    with np.load(ROOT / "runs/arctic_study/figures/scene-32.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
    rec = [r for r in map(json.loads, (RUN / name / "metrics.jsonl").open()) if r["meta"] == meta]
    if [r["profile"] for r in rec] != ["GPP", "GPPP"]:
        raise ValueError("Incorrect frame pair")
    for r in rec:
        s = r["out"][method]
        print(method, r["profile"], s["beam"], s["gdist"], s["dbest"], s["assignment"])
        data = meshes(m, d, s)
        np.savez_compressed(
            RUN / "figures" / f"{name}-{method}-{r['profile']}.npz", **data, record=json.dumps(r)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="mixed_eval")
    p.add_argument("--method", default="mixed")
    a = p.parse_args()
    run(a.name, a.method)
