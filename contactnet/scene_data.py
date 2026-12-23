"""Recover visual geometry for a scored frame, using the exact HOT3D preprocessing transforms."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from hot3d_preprocess.clips import annotations
from hot3d_preprocess.geometry import hands_world,load_mesh

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"runs/hot3d_study"
F=R/"figures"
D=ROOT/"datasets/hot3d"
PROCESSED=ROOT/"processed/hot3d"


@lru_cache(maxsize=8)
def get_mesh(oid):
    mesh=load_mesh(D/"object_models"/f"obj_{oid:06d}.glb")
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return np.asarray(mesh.vertices),np.asarray(mesh.faces)


def prepare(meta):
    oid=meta["object_id"]
    v,f=get_mesh(oid)
    rel=Path(meta["clip"])
    with np.load(PROCESSED/rel) as z:
        row=meta["row"]
        frame=int(z["frame_index"][row])
        a,b=z["offsets"][row:row+2]
        T=z["T_world_from_object"][row]
        contacts=z["contact_xyz"][a:b]
        sides=z["hand_id"][a:b]
        hand_points=z["hand_xyz"][a:b]
        idx=z["vertex_id"][a:b]
        slots=z["slot_id"][a:b]
        assert meta["frame"]==int(z["frame_id"][frame])
        assert meta["object_uid"]==str(z["object_uid"][row])
    shape,_,_,hands,_=annotations((D/rel).with_suffix(".tar"),1)
    hv,_,present,_=hands_world(shape,[hands[frame]])
    hf=np.array(shape["mesh_triangles"],int)
    local=(hv[0]-T[:3,3]) @ T[:3,:3]
    if not present[0].all() or not np.allclose(local[sides,idx],hand_points,atol=2.e-6):
        raise ValueError("Hand/object alignment mismatch")
    with np.load(PROCESSED/"objects"/f"obj_{oid:06d}.npz") as z:
        anchors=z["object_xyz"]
        normals=z["object_normal"]
    return dict(vertices=v,faces=f,hands=local,hand_faces=hf,contacts=contacts,slots=slots,
                surface=anchors,normals=normals)


def generate(initial,improved,indices):
    data=[list(map(json.loads,(R/model/"metrics.jsonl").open())) for model in (initial,improved)]
    for i in indices:
        meta=data[0][i]["meta"]
        chosen=[]
        for j in range(2):
            for k in range(2):
                rec=data[j][i+k]
                if rec["meta"]!=meta or rec["profile"]!="P"*(3+k):
                    raise ValueError("Unpaired example")
                val=rec["out"]["base"]
                chosen.append(val["selected"][val["best"] if val["best"] is not None else 0])
        geom=prepare(meta)
        F.mkdir(exist_ok=True)
        np.savez_compressed(F/f"scene-{i}.npz",**geom,metadata=json.dumps(meta),
                            results=json.dumps(chosen),models=[initial,improved])
        print(i,meta["clip"],len(geom["contacts"]),[el["rho"] for el in chosen])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--initial",default="local_controls")
    p.add_argument("--improved",default="ahead_prior20")
    p.add_argument("--indices",nargs="+",type=int,default=[338,302])
    args=p.parse_args()
    generate(args.initial,args.improved,args.indices)
