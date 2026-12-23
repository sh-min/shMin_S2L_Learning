"""Render-ready local geometry of the paired ARCTIC laptop example."""

from pathlib import Path
import argparse
import json
import numpy as np
from .geometry import PARTS, mesh
from .mano import model, hands, SIDES
from .cli import ROOT, DEFAULT
from contactnet.data import observation, key

R = ROOT / "runs/arctic_study"


def prepare(root, index):
    rows = list(map(json.loads, (R / "before/metrics.jsonl").open()))
    meta = rows[index]["meta"]
    assert rows[index]["profile"] == "PPP" and rows[index + 1]["meta"] == meta
    q = observation(ROOT / "processed/arctic", key(meta))
    assert q["meta"] == meta
    raw = root / "arctic_data/data"
    name = meta["object_uid"].split(".")[0]
    tf = q["joint"]["transforms"]
    vertex = []
    faces = []
    cfg = json.loads((ROOT / "processed/arctic/config.json").read_text())
    for j, part in enumerate(PARTS):
        m = mesh(raw / "meta/object_vtemplates" / name / (part + ".obj"))
        center = cfg["links"][name + "." + part]["surface_center_m"]
        faces.append(np.asarray(m.faces) + sum(map(len, vertex)))
        vertex.append((m.vertices - center) @ tf[j, :3, :3].T + tf[j, :3, 3])
    mano = root / "body_models/mano"
    params = np.load(raw / "raw_seqs" / (meta["sequence"] + ".mano.npy"), allow_pickle=True).item()
    hand = hands(params, mano, [meta["frame"]])[0][0]
    tri = np.stack([model(mano / f"MANO_{s.upper()}.pkl")["f"] for s in SIDES])
    T = q["pose"]
    hand = (hand - T[:3, 3]) @ T[:3, :3]

    def orient(v):
        return v[..., [2, 1, 0]] * np.array([1, -1, 1])

    contact = q["x"] * q["surf"]["radius"] + q["surf"]["origin"]
    arm = q["joint"]["axis"] * 0.18
    hinge = orient(q["joint"]["pivot"] + np.stack((arm, -arm)))
    path = R / "figures"
    path.mkdir(exist_ok=True)
    np.savez_compressed(
        path / f"scene-{index}.npz",
        vertices=orient(np.concatenate(vertex)),
        faces=np.concatenate(faces),
        hands=orient(hand),
        hand_faces=tri,
        slots=q["slot"] % 12,
        links=q["slot"] // 12,
        contacts=orient(contact),
        lid_start=len(vertex[0]),
        surface=orient(q["surf"]["xyz"]),
        metadata=json.dumps(meta),
        hinge=hinge,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--index", type=int, default=32)
    args = p.parse_args()
    prepare(args.root, args.index)
