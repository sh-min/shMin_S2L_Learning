"""Geometry-only common surface sensitivity, in the full-size object frame.

Draw alternative CAD samples before running any model. probe() uses the same
unscaled physical shapes as the hold experiment. Each tip is tested in isolation.
"""
import argparse
import numpy as np
from .common import DATA,PARTS,save_npz,save_json,digest
OUT=DATA/"tip_clear"
N=2048

def pool(name):
    from .meshes import mesh,centered,trimesh
    oid=PARTS[name]
    path=DATA/"objects"/f"obj_{oid:06d}.npz"
    with np.load(path) as z:source=dict(z)
    m=centered(name)
    if str(source["mesh_sha256"])!=mesh(name)[1]:raise ValueError("Changed CAD")
    seed=17000+oid
    p,f=trimesh.sample.sample_surface(m,N*2,seed=seed)
    for key,x in (("object_xyz",p),("object_normal",m.face_normals[f]),("face",f)):
        source[key]=np.concatenate((source[key],np.asarray(x).astype(source[key].dtype)))
    source.update(seed=seed,original_sha=digest(path))
    save_npz(OUT/(name+"_pool.npz"),**source)
    print(name,len(source["object_xyz"]),seed)

def probe(name,data):
    from .mj_scene import mj,ET,initial_scene,s1_part,source_scene,TIP_RADIUS
    root=initial_scene(None,np.zeros(3),.0005)
    body="leg4" if name=="leg" else name
    s1_part(root,body,np.zeros(3),np.eye(4),True)
    tip=ET.SubElement(root.find("worldbody"),"body",name="probe")
    ET.SubElement(tip,"freejoint")
    ET.SubElement(tip,"geom",type="sphere",size=str(TIP_RADIUS),mass=".035",name="probe_tip")
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    state=mj.MjData(model)
    t=model.geom("probe_tip").id
    sock={i for i in range(model.ngeom) if model.geom(i).name.startswith("sock")}
    x=data["object_xyz"].astype(float)+data["mesh_centroid"]
    n=data["object_normal"].astype(float)
    n/=np.linalg.norm(n,axis=1,keepdims=True)
    markers=np.full(len(x),-1,dtype=int)
    depths=np.zeros(len(x))
    # Use the same 10 mm normal retraction as clear_start. Initial CAD and the
    # convex collision surface may differ slightly. Never cross another hull.
    def contact(i,offset):
        state.qpos[-7:-4]=x[i]+n[i]*(TIP_RADIUS+offset)
        mj.mj_fwdPosition(model,state)
        deepest=0.
        socket=False
        for j in range(state.ncon):
            c=state.contact[j]
            a,b=int(c.geom1),int(c.geom2)
            if t not in (a,b):raise ValueError("Unexpected body")
            if c.dist<0.:
                deepest=max(deepest,-float(c.dist))
                if a in sock or b in sock:socket=True
        return deepest,socket
    for i in range(len(x)):
        depth,socket=contact(i,0.)
        depths[i]=depth
        if socket or (depth>1.e-8 and contact(i,.010)[0]>1.e-8):
            markers[i]=1
            continue
        overlap,socket=contact(i,-.00025)
        if overlap<1.e-6 or socket:
            markers[i]=2
            continue
        markers[i]=0
        clear=depth<=1.e-8
        for off in np.arange(.0005,.0101,.0005):
            pen,hit=contact(i,off)
            if hit or (clear and pen>1.e-8):
                markers[i]=3
                break
            clear=clear or pen<=1.e-8
    if (markers<0).any():raise ValueError("Unprocessed probes")
    return markers,depths,source_scene()[1],mj.__version__

def publish():
    out={}
    for name in ("leg","top"):
        oid=PARTS[name]
        path=OUT/(name+"_pool.npz")
        with np.load(path) as z:data=dict(z)
        status,depth,xml,mujoco=probe(name,data)
        bad=np.flatnonzero(status[:N])
        fresh=np.flatnonzero(status[N:]==0)+N
        idx=np.arange(N)
        if len(fresh)<len(bad):raise ValueError((name,len(fresh),len(bad)))
        idx[bad]=fresh[:len(bad)]
        if len(set(idx))!=N or status[idx].any():raise ValueError("Invalid replacements")
        file=OUT/f"obj_{oid:06d}.npz"
        save_npz(file,**{k:v[idx] if v.ndim and len(v)==len(status) else v for k,v in data.items()},
                 pool_indices=idx)
        all_info=OUT/(name+"_probe.npz")
        save_npz(all_info,code=status,penetration_m=depth)
        info=dict(seed=int(data["seed"]),pool=digest(path),original=str(data["original_sha"]),
                  counts=np.bincount(status[:N],minlength=4).tolist(),changed=len(bad),
                  max_overlap_mm=1000*depth[:N].max(),source_xml=xml,mujoco=mujoco,
                  surface=digest(file),probes=digest(all_info))
        print(name,info,flush=True)
        out[name]=info
    save_json(OUT/"index.json",dict(objects=out,policy="independent 3 mm sphere; allow the standard 10 mm retraction, check every 0.5 mm for a second hit, require contact at 0.25 mm inward",codes=["valid","unresolved_overlap_or_socket","gap_or_socket","approach_blocked"]))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",action="store_true")
    if p.parse_args().pool:
        for name in ("leg","top"):pool(name)
    else:publish()
