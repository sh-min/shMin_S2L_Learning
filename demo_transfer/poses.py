"""Reject gripper approaches obstructed by other assembly parts at the keyframe pose."""
from collections import Counter
import time
import numpy as np
from scipy.spatial import cKDTree
from robotiq_preprocess.frames import obstacle_clear,QUOTA
from contactnet.data import key
from .common import DATA,PARTS,digest,shape,save_json
from .meshes import obstacle,mesh
from .scenes import cases,scene,key_name,catalog

def obstacles(event,exclude,world):
    bodies=[]
    for name,pose in event["world_from_mesh"].items():
        if name==exclude:continue
        kind=shape(name,event["scenario"]=="S2")
        T=np.array(pose)
        m=mesh(kind)[0]
        T[:3,3]+=T[:3,:3]@m.centroid
        local=np.linalg.inv(T)@world
        bodies.append((kind,local))
    return bodies

def selected(event,target,obs,header):
    oid=PARTS[target["shape"]]
    sig=header["sites"][str(oid)]
    c=catalog(oid,sig,sig)
    return select_targets(event,target,obs,c)

def select_targets(event,target,obs,c):
    if not target["n"] or not len(c["points"]):return []
    xyz=np.array(target["surface_mesh_m"])-mesh(target["shape"])[0].centroid
    slot=np.array(target["slot_ids"])
    # Multiple roll options share the first pad position. Sort by contact region
    # and interleave all active slots before applying other-body collision tests.
    dist=np.stack([cKDTree(xyz[slot==s]).query(c["xyz"][:,0])[0] for s in np.unique(slot)])
    order=np.argsort(dist,axis=1,kind="stable").T.flatten()
    others=obstacles(event,target["name"],obs)
    kept={}
    used=set()
    for j in order:
        if j in used:continue
        used.add(j)
        anchor=int(c["points"][j])
        if anchor in kept:continue
        center=c["xyz"][j].mean(0)
        R=c["rotation"][j]
        if any(not obstacle_clear(obstacle(k),T[:3,:3]@center+T[:3,3],T[:3,:3]@R,int(c["index"][j])) for k,T in others):
            continue
        kept[anchor]=int(j)
        if len(kept)>=QUOTA:break
    return list(kept.values())

def main():
    sig={str(oid):digest(DATA/"sites"/f"obj_{oid:06d}.npz") for oid in list(PARTS.values())[:4]}
    header=dict(sites=sig,blocked=sig)
    records={}
    stats=Counter()
    start=time.monotonic()
    for event,name,targets in cases():
        m=sum(len(t["active"]) for t in targets)
        if m<3:continue
        obs=scene(event,targets)
        world=([obs["pose"]] if len(targets)==1 else obs["pose"]@obs["joint"]["transforms"])
        poses=[selected(event,t,w,header) for t,w in zip(targets,world,strict=True)]
        tag=key_name(event,name)
        if tag in records:raise ValueError("Duplicate input")
        records[tag]=dict(key=key(obs["meta"]),links=[PARTS[t["shape"]] for t in targets],
                          poses=poses,signature=obs["meta"]["signature"])
        stats[targets[0]["shape"]+("_ok" if any(poses) else "_empty")]+=1
        if len(records)%25==0:print(len(records),dict(stats),round(time.monotonic()-start,2),flush=True)
    save_json(DATA/"poses.json",dict(header=header,records=records,stats=stats))
    print("done",len(records),stats,round(time.monotonic()-start,2))

if __name__=="__main__":main()
