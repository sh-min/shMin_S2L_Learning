"""Replace only 512 of 2048 tabletop queries, using the current input contacts and CAD."""
from hashlib import sha256
import time
import numpy as np
from scipy.spatial import cKDTree
from .common import DATA,PARTS,obj,digest,save_npz,save_json
from .scenes import cases,key_name,scene

def main():
    from .poses import select_targets
    from robotiq_preprocess.frames import obstruction_bits
    start=time.monotonic()
    oid=PARTS["top"]
    old=obj(oid)
    with np.load(DATA/"dense/top_poses.npz") as z:cat=dict(z)
    with np.load(DATA/"dense/top_cloud.npz") as z:cloud=dict(z)
    if cat["mesh"]!=old["mesh_sha256"] or cat["surface"]!=cloud["hash"]:raise ValueError("Stale dense cache")
    tree=cKDTree(cloud["xyz"])
    info={}
    for e,n,ts in cases():
        if n!="top" or len(ts[0]["active"])<3:continue
        t=ts[0]
        tag=key_name(e,n)
        orig=scene(e,ts)
        poses=np.array(select_targets(e,t,orig["pose"],cat),dtype=int)
        anchors=cat["points"][poses]
        from_human=np.array(t["surface_mesh_m"])-old["mesh_centroid"]
        # Cycle through all observed contacts. Candidates lie on the CAD mesh.
        extra=tree.query(from_human,k=512)[1].T.ravel()
        ids=np.array(list(dict.fromkeys(np.r_[anchors,extra].tolist()))[:512])
        if len(ids)!=512 or not np.array_equal(ids[:len(anchors)],anchors):raise ValueError(tag)
        x=np.vstack([old["object_xyz"][:1536],cloud["xyz"][ids]])
        normals=np.vstack([old["object_normal"][:1536],cloud["normal"][ids]])
        faces=np.r_[old["face"][:1536],cloud["tri"][ids]]
        fp=sha256(x.tobytes()+normals.tobytes()).hexdigest()
        folder=DATA/"adaptive"/tag
        dest=folder/"object.npz"
        site=folder/"sites.npz"
        save_npz(dest,object_id=oid,object_xyz=x,object_normal=normals,mesh_centroid=old["mesh_centroid"],
                 mesh_sha256=old["mesh_sha256"],face=faces,dense_ids=ids)
        local={k:(v[poses] if v.ndim else v) for k,v in cat.items()}
        local.update(surface=fp,points=np.arange(1536,1536+len(poses)),dense_pose_ids=poses)
        local["blocked"]=obstruction_bits(local,x.astype(float))
        save_npz(site,**local)
        demo_found=cKDTree(x).query(from_human)[0]*1000
        g_dist=cKDTree(from_human).query(local["xyz"][:,0])[0]*1000
        info[tag]=dict(surface=digest(dest),catalog=digest(site),count=len(poses),
            inputs=orig["meta"]["signature"],worst_surface=float(demo_found.max()),
            best_grip=float(g_dist.min()) if len(poses) else None)
        if len(info)==1 or len(info)%25==0:print(len(info),tag,len(poses),round(time.monotonic()-start,3),flush=True)
    save_json(DATA/"adaptive/index.json",dict(points=2048,unconditional=1536,source=digest(DATA/"index.json"),
           dense=digest(DATA/"dense/top_poses.npz"),records=info))
    print(len(info),sum(1 for v in info.values() if v["best_grip"] is not None and v["best_grip"]<=10),
          "within10 possible",round(time.monotonic()-start,2),flush=True)

if __name__=="__main__":main()
