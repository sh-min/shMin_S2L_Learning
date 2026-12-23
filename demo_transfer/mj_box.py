"""Recreate S2 in MuJoCo from the supplied rectangular CAD solids and the logged hinge."""
import ast,gzip,zipfile,json,xml.etree.ElementTree as ET
from functools import lru_cache
import numpy as np
from .common import SOURCE,DATA
from .mj_scene import pose,vals

@lru_cache(maxsize=1)
def box_reference():
    with zipfile.ZipFile(SOURCE/"demo_share_261127.zip") as z:
        path=next(p for p in z.namelist() if "/4_S2/" in p and p.endswith(".frames.jsonl.gz"))
        with z.open(path) as f,gzip.GzipFile(fileobj=f) as log:head=json.loads(next(log))
    c=head["crisp"]
    if c["part_density_kg_m3"]!=0 or c["part_mass_scale_power"]!=3 or head["twin_scale"]!=.4:
        raise ValueError("Missing unscaled mass convention")
    return dict(part_mass_kg=c["part_kg"],mu=round(c["part_mu"],6),hinge=head["joints"][0])

@lru_cache(maxsize=2)
def solids(part):
    folder=f"demo_share_261127_assets/S2_box_lid/{part}/"
    with zipfile.ZipFile(SOURCE/"demo_share_261127_assets.zip") as z:
        src=z.read(folder+"cad_source.txt").decode().split(":",1)[1].strip()
        T=np.asarray(json.loads(z.read(folder+"info.json"))["T_base_to_mesh_m"])
    boxes=np.array([np.fromstring(s,sep=",") for s in ast.literal_eval(src)],float).reshape(-1,2,3)/100.
    xyz=boxes@T[:3,:3].T+T[:3,3]
    lo=xyz.min(1);hi=xyz.max(1)
    lo=np.round(lo,8);hi=np.round(hi,8)
    with np.load(DATA/"draw"/(part+".npz")) as d:
        np.testing.assert_allclose(lo.min(0),d["v"].min(0),atol=1.e-5)
        np.testing.assert_allclose(hi.max(0),d["v"].max(0),atol=1.e-5)
    # Nonoverlapping rectangular cells give the uniform union's inertia exactly.
    edges=[np.unique(np.r_[lo[:,i],hi[:,i]]) for i in range(3)]
    pos=np.stack(np.meshgrid(*[(v[1:]+v[:-1])/2 for v in edges],indexing="ij"),-1).reshape(-1,3)
    size=np.stack(np.meshgrid(*[np.diff(v) for v in edges],indexing="ij"),-1).reshape(-1,3)
    on=((pos[:,None,:]>lo)&(pos[:,None,:]<hi)).all(2).any(1)
    pos,size=pos[on],size[on]
    weights=np.prod(size,axis=1)
    weights*=float(box_reference()["part_mass_kg"])/weights.sum()
    com=np.average(pos,axis=0,weights=weights)
    r=pos-com
    cov=(r.T*weights)@r+np.diag((size**2).T@weights)/12.
    inertia=np.eye(3)*np.trace(cov)-cov
    return lo,hi,com,inertia

def shape_geom(body,part):
    lo,hi,com,I=solids(part)
    ref=box_reference()
    ET.SubElement(body,"inertial",mass=str(ref["part_mass_kg"]),pos=vals(com),
             fullinertia=vals([I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]]))
    for i,(a,b) in enumerate(zip(lo,hi)):
        ET.SubElement(body,"geom",type="box",group="3",pos=vals((a+b)/2),size=vals((b-a)/2),
                 name=f"{part}_solid{i}",friction=f"{ref['mu']} .005 .0001",solref=".004 1")

def s2_parts(root,e,shift):
    # The native hand also has a body named base. Rename its internal XML references only.
    for elem in root.iter():
        if elem.tag=="body" and elem.get("name")=="base":elem.set("name","native_base")
        for field in ("body1","body2"):
            if elem.get(field)=="base":elem.set(field,"native_base")
    T=np.array(e["world_from_mesh"]["base"])
    H=np.linalg.inv(T)@np.array(e["world_from_mesh"]["lid"])
    T[:3,3]-=shift
    base=ET.SubElement(root.find("worldbody"),"body",name="base",**pose(T))
    ET.SubElement(base,"freejoint",name="floating_box")
    shape_geom(base,"base")
    lid=ET.SubElement(base,"body",name="lid",**pose(H))
    j=e["hinge"]
    if j!=box_reference()["hinge"]:raise ValueError("Changed hinge settings")
    pivot=H[:3,:3].T@(np.array(j["origin_cm"])/100-H[:3,3])
    axis=H[:3,:3].T@np.array(j["axis"])
    ET.SubElement(lid,"joint",name="box_hinge",type="hinge",pos=vals(pivot),axis=vals(axis),ref=str(e["angle_rad"]),
                  range=vals([j["lower_rad"],j["upper_rad"]]),damping=str(j["damping"]),frictionloss=str(j["friction"]))
    shape_geom(lid,"lid")
    return ["base","lid"]
