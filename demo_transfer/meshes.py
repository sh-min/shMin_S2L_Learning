"""Prepare the original, unscaled demonstration meshes and Robotiq candidates."""
import argparse, io, time, zipfile
from functools import lru_cache
from hashlib import sha256
import numpy as np
import trimesh
import igl
from robotiq_preprocess.geometry import candidates_for, bvh
from robotiq_preprocess.frames import obstruction_bits
from .common import SOURCE, DATA, PARTS, save_npz, save_json

@lru_cache(maxsize=16)
def mesh(name):
    area = "S2_box_lid" if name in ("lid","base","s2_pedestal") else "S1_table_leg_kit"
    segment = "pedestal" if name.endswith("_pedestal") else name
    with zipfile.ZipFile(SOURCE/"demo_share_261127_assets.zip") as z:
        data=z.read(f"demo_share_261127_assets/{area}/{segment}/mesh_m_no_texture.ply")
    if name in ("top","leg","socket","stand","plate"):
        with zipfile.ZipFile(SOURCE/"demo_share_261209.zip") as z:
            if data!=z.read(f"demo_share_261209/assets/parts/{name}/mesh_m_no_texture.ply"):
                raise ValueError("Different geometry across sessions")
    m=trimesh.load(io.BytesIO(data),file_type="ply",force="mesh")
    if not m.is_winding_consistent or not m.is_watertight or m.volume<=0:
        raise ValueError(f"Inconsistent surface normals on {name}")
    return m,sha256(data).hexdigest()

@lru_cache(maxsize=8)
def centered(name):
    m=mesh(name)[0].copy()
    m.apply_translation(-m.centroid)
    return m

@lru_cache(maxsize=8)
def obstacle(name):
    return bvh(centered(name))

@lru_cache(maxsize=5)
def tree(name):
    m=mesh(name)[0]
    v=np.ascontiguousarray(m.vertices,dtype=np.float64)
    f=np.ascontiguousarray(m.faces,dtype=np.int64)
    t=igl.AABB()
    t.init(v,f)
    return t,v,f

def closest(name,raw):
    t,v,f=tree(name)
    d,tri,c=t.squared_distance(v,f,np.ascontiguousarray(raw,dtype=float))
    if (tri<0).any() or not np.isfinite(d).all():raise ValueError(name)
    return c,mesh(name)[0].face_normals[tri],np.sqrt(d),tri

def run(name):
    start=time.monotonic()
    oid=PARTS[name]
    src,sig=mesh(name)
    m=centered(name)
    xyz,tri=trimesh.sample.sample_surface(m,2048,seed=oid)
    x,n=xyz.astype("f"),m.face_normals[tri].astype("f")
    fingerprint=sha256(x.tobytes()+n.tobytes()).hexdigest()
    save_npz(DATA/"objects"/f"obj_{oid:06d}.npz",object_id=oid,object_xyz=x,object_normal=n,mesh_centroid=src.centroid,mesh_sha256=sig,face=tri)
    print(name,len(m.faces),src.bounds,src.centroid,flush=True)
    cat,stats=candidates_for(oid,m,sig,obstacle(name),x.astype(float),n.astype(float),fingerprint,0,2)
    cat["blocked"]=obstruction_bits(cat, x.astype(float))
    save_npz(DATA/"sites"/f"obj_{oid:06d}.npz",**cat)
    stats.update(name=name,oid=oid,centroid_m=src.centroid.tolist(),sha256=sig,surface=fingerprint,
                 extent_m=m.extents.tolist(),seconds=round(time.monotonic()-start,3))
    save_json(DATA/"sites"/(name+".json"),stats)
    print(name,stats,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names",nargs="*",default=["leg","base","lid","top"])
    for name in p.parse_args().names:run(name)
