"""Reconstruct full-scale rigid objects or a pair of links without reading any target labels."""
from functools import lru_cache
import json
import numpy as np
from contactnet.data import key,observation
from contactnet.articulated import merge_links
from contactnet.pinch import attach,native
from .common import DATA,PARTS,obj,digest,SLOTS

def cases():
    for seq in json.loads((DATA/"index.json").read_text())["sequences"]:
        data=json.loads((DATA/(seq["name"]+".json")).read_text())
        if seq!=data["info"]:raise ValueError("Stale sequence")
        for event in data["frames"]:
            if event["scenario"]=="S2":
                yield event,"box",event["targets"]
            else:
                for target in event["targets"]: yield event,target["name"],[target]

def scene(event,targets,*,surface_path=None):
    if surface_path is not None and len(targets)!=1:
        raise ValueError("Expected a single custom mesh")
    rel=event["session"]+".npz"
    local=[observation(DATA,(rel,v["row"]),surface_path=surface_path) for v in targets]
    for link,t in zip(local,targets,strict=True):
        if (t["slot_ids"]!=link["slot"].tolist() or link["meta"]["object_uid"]!=t["name"]
             or event["keyframe"]!=link["meta"]["frame"]):
            raise ValueError("Mismatched hand contacts")
    if len(local)==1:return local[0]
    a,b=local
    pose=a["pose"].copy()
    pose[:3,3]=.5*(a["pose"][:3,3]+b["pose"][:3,3])
    transforms=np.linalg.inv(pose)@np.stack([a["pose"],b["pose"]])
    hinge=event["hinge"]
    if (hinge["parent"],hinge["child"],hinge["type"])!=("base","lid","revolute"):
        raise ValueError("Unexpected articulation")
    pivot=np.array(hinge["origin_cm"])/100-obj(PARTS["base"])["mesh_centroid"]+transforms[0,:3,3]
    return merge_links(local,transforms,pose,event["angle_rad"],np.array(hinge["axis"],float),pivot)

def key_name(event,name):return event["id"]+"_"+name

@lru_cache(maxsize=12)
def catalog(oid,sig,mask):
    path=DATA/"sites"/f"obj_{oid:06d}.npz"
    if digest(path)!=sig or sig!=mask:raise ValueError("Stale site geometry")
    with np.load(path,allow_pickle=False) as z:
        if z["native"]!=native()["hash"] or z["oid"]!=oid:raise ValueError("Changed gripper")
        return dict(z)

def load_sites():
    info=json.loads((DATA/"poses.json").read_text())
    return info["header"],info["records"]

def get_pair(obs,tag,sites):
    header,records=sites
    return attach(obs,header,records[tag],loader=catalog)

def slot_names(targets):
    return [t["name"]+":"+s for t in targets for s in SLOTS]
@lru_cache(maxsize=1)
def adaptive_index():
    info=json.loads((DATA/"adaptive/index.json").read_text())
    if info["source"]!=digest(DATA/"index.json"):raise ValueError("Changed inputs")
    return info["records"]

def adaptive_top(event,targets,mixed):
    if len(targets)!=1 or targets[0]["name"]!="top":raise ValueError("Only the tabletop is adaptively sampled")
    tag=key_name(event,"top")
    info=adaptive_index()[tag]
    folder=DATA/"adaptive"/tag
    surf=folder/"object.npz"
    if digest(surf)!=info["surface"]:raise ValueError("Updated point samples")
    obs=scene(event,targets,surface_path=surf)
    if obs["meta"]["signature"]!=info["inputs"]:raise ValueError("Changed episode source")
    if not mixed:return obs,None
    path=folder/"sites.npz"
    if digest(path)!=info["catalog"]:raise ValueError("Updated grasp sites")
    with np.load(path,allow_pickle=False) as z:d=dict(z)
    oid=PARTS["top"]
    if d["oid"]!=oid or d["native"]!=native()["hash"]:raise ValueError("Wrong native catalog")
    sig={str(oid):info["catalog"]}
    rec=dict(key=key(obs["meta"]),signature=info["inputs"],links=[oid],poses=[list(range(info["count"]))])
    pair=attach(obs,dict(sites=sig,blocked=sig),rec,loader=lambda *args:d)
    if pair is not None:pair["catalog_id"]=d["dense_pose_ids"][pair["catalog_id"]].tolist()
    return obs,pair

def observation_pair(event,name,targets,sites,mixed,adaptive=False):
    if sum(len(t["active"]) for t in targets)<3:return None,None
    if name=="top" and adaptive:return adaptive_top(event,targets,mixed)
    obs=scene(event,targets)
    return obs,get_pair(obs,key_name(event,name),sites) if mixed else None
