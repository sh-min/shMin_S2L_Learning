"""Offline preview geometry. Original, full-resolution meshes alone drive collision checks."""
import argparse, time
import numpy as np
from .common import DATA,save_npz

def simplify():
    import igl
    from .meshes import mesh
    start=time.monotonic()
    for name in ("leg","socket","stand","base","lid","top"):
        m=mesh(name)[0]
        v=np.array(m.vertices,dtype=float)
        f=np.array(m.faces,dtype=np.int32)
        if name=="top":
            v,f,_,_=igl.decimate(np.asfortranarray(v),np.asfortranarray(f),46000,False)
            if not len(f):raise ValueError("Empty preview")
        save_npz(DATA/"draw"/(name+".npz"),v=v.astype("f"),f=f.astype("i"))
        print(name,len(v),len(f),round(time.monotonic()-start,2),flush=True)

def native():
    import mujoco as mj
    from robotiq_preprocess.native import CT
    from contact_transfer.robotiq import grip_geometry
    m=mj.MjModel.from_xml_path(str(CT/".cache/robotiq_2f85/2f85.xml"))
    d=mj.MjData(m)
    with np.load(DATA.parent/"robotiq/native.npz",allow_pickle=False) as z:
        qpos=z["q"];ap=z["aperture"];tcp=z["native_from_tcp"]
        if list(z["joint_names"])!=[m.joint(i).name for i in range(m.njnt)]:
            raise ValueError("Unexpected native model joint order")
    ids=[i for i in np.flatnonzero(m.geom_group==2) if m.geom_dataid[i]>=0]
    ids_mesh=np.array([m.geom_dataid[i] for i in ids])
    poses=[]
    worst=0.0
    for j,q in enumerate(qpos):
        d.qpos[:]=q
        mj.mj_forward(m,d)
        g=grip_geometry(m,d)
        pads=np.array([p+.010*d.geom_xmat[i[0]].reshape(3,3)[:,2] for p,i in zip(g["points"],g["pad_geoms"])])
        delta=np.linalg.norm((pads-tcp[j,:3,3])@tcp[j,:3,:3]-np.array([[0.,ap[j]/2,0.],[0.,-ap[j]/2,0.]]),axis=1)
        worst=max(worst,float(delta.max()))
        poses.append(np.stack([np.column_stack((d.geom_xmat[i].reshape(3,3),d.geom_xpos[i])) for i in ids]))
    if worst>1.e-6:raise ValueError(f"TCP error {worst}")
    for index in sorted(set(ids_mesh)):
        start=m.mesh_vertadr[index]; first=m.mesh_faceadr[index]
        save_npz(DATA/"draw"/("grip_"+m.mesh(index).name+".npz"),v=m.mesh_vert[start:start+m.mesh_vertnum[index]],
            f=m.mesh_face[first:first+m.mesh_facenum[index]])
    save_npz(DATA/"draw/arm.npz",parts=np.array(["grip_"+m.mesh(j).name for j in ids_mesh]),poses=np.array(poses),
            q=qpos,width=ap)
    print(len(ids),len(poses),worst)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=["assets","native"])
    if p.parse_args().kind=="assets":simplify()
    else:native()
