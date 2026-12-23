"""Geometry-only tabletop library for a contact-conditioned resampling experiment."""
import numpy as np
from hashlib import sha256
import time
import trimesh
from .meshes import centered, mesh, obstacle
from .common import PARTS,DATA,save_npz,save_json
from robotiq_preprocess.geometry import candidates_for

def main():
    start=time.monotonic()
    name="top"
    m=centered(name)
    x,tri=trimesh.sample.sample_surface(m,131072,seed=10121)
    n=m.face_normals[tri].astype("f")
    x=x.astype("f")
    # A uniform high-resolution mesh sample, collected once with no demonstration inputs.
    edge=np.minimum(m.bounds[1,:2]-x[:,:2],x[:,:2]-m.bounds[0,:2]).min(-1)
    ids=np.flatnonzero(edge<.045)
    d=sha256(x.tobytes()+n.tobytes()).hexdigest()
    save_npz(DATA/"dense/top_cloud.npz",xyz=x,normal=n,tri=tri,hash=d)
    print("dense cloud",len(x),"edge sites",len(ids),flush=True)
    cat,stats=candidates_for(PARTS[name],m,mesh(name)[1],obstacle(name),x[ids].astype(float),
        n[ids].astype(float),d,0,2,principal=True)
    cat["points"]=ids[cat["points"]]
    save_npz(DATA/"dense/top_poses.npz",**cat)
    stats.update(seconds=time.monotonic()-start,edge_points=len(ids),points=len(x))
    save_json(DATA/"dense/summary.json",stats)
    print(stats,flush=True)

if __name__=="__main__":main()
