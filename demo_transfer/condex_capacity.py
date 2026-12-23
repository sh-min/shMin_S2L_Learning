"""Upper bounds on gravity support near recorded regions, independent of predictions.

For each point k, f_k = a_k n_k + t_k, n inward, 0 <= a_k and
||t_k|| <= mu*a_k. Every k-tip grasp obeys sum(a_i) <= 10*k.
Relax group membership, tip interference and the number of active locations.
For any force multiplier v with v . u = 1 (u upward) and any moment multiplier
w, balance through the center of mass implies

    weight <= 10*k * max_i [0, g_i . n_i + mu * ||g_i x n_i||],
    g_i = v + w x (x_i - COM).

Find useful multipliers by LP and independently check the continuous circular
cone in closed form. An upper bound below gravity certifies infeasibility on
this point cloud. A larger upper bound is inconclusive.
"""
import json
from collections import defaultdict
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from .common import RUN,DATA,PARTS,digest,save_json
from .gravity import s1_inertia
from .condex_tables import read
from .tables import write_csv

BASE=RUN/"condex"
MU=.6
CAP=10.
CUTS=(5,10,15,20,30,50,75,100,150,200,None)

def evaluate(points,inward,up,multiplier):
    v,w=multiplier[:3],multiplier[3:]
    project=up@v
    if not project>.99:raise ValueError("Wrong support direction")
    if not len(points):return 0.
    g=v+np.cross(w,points)
    ratio=(g*inward).sum(1)+MU*np.linalg.norm(np.cross(g,inward),axis=1)
    return max(0.,float(ratio.max()/project))

def certificate(points,inward,up):
    z=np.r_[up,np.zeros(3)]
    if not len(points):return 0.,z
    if not np.allclose(np.linalg.norm(inward,axis=1),1.,atol=1e-12,rtol=0.):raise ValueError("Unit normals required")
    radius=max(.01,np.linalg.norm(points,axis=1).max())
    # A circumscribed eight-ray cone only proposes the dual multiplier.
    # Its LP value is never used to classify an observation.
    ref=np.eye(3)[np.argmin(np.abs(inward),axis=1)]
    x=np.cross(inward,ref);x/=np.linalg.norm(x,axis=1,keepdims=True)
    y=np.cross(inward,x)
    phi=(np.arange(8)*np.pi/4)[None,:,None]
    f=inward[:,None]+MU/np.cos(np.pi/8)*(x[:,None]*np.cos(phi)+y[:,None]*np.sin(phi))
    m=np.cross(points[:,None]/radius,f)
    a=np.concatenate([f,m,-np.ones((*f.shape[:2],1))],axis=2).reshape(-1,7)
    res=linprog(np.r_[np.zeros(6),1.],A_ub=a,b_ub=np.zeros(len(a)),A_eq=np.r_[z,0.][None],b_eq=[1.],
                bounds=[(-100,100)]*6+[(0,None)],method="highs")
    if not res.success:raise ValueError(res.message)
    candidate=np.r_[res.x[:3],res.x[3:6]/radius]
    ratio=evaluate(points,inward,up,candidate)
    if ratio>evaluate(points,inward,up,z):
        candidate=z;ratio=evaluate(points,inward,up,z)
    if not np.isfinite(ratio):raise ValueError("Nonfinite bound")
    return ratio,candidate

def sample(surface,kind,tag):
    if surface=="adaptive" and kind=="top":path=DATA/"adaptive"/tag/"object.npz"
    else:path=DATA/("tip_clear" if surface=="clear" else "objects")/f"obj_{PARTS[kind]:06d}.npz"
    with np.load(path) as z:
        xyz=z["object_xyz"].astype(float)+z["mesh_centroid"]
        inward=-z["object_normal"].astype(float)
    inward/=np.linalg.norm(inward,axis=1,keepdims=True)
    if xyz.shape!=(2048,3):raise ValueError("Point count")
    return xyz,inward,digest(path)

def main():
    source=DATA/"261209_S1A2.json"
    known=json.loads(source.read_text())["frames"]
    lookup={e["id"]+"_"+t["name"]:(e,t) for e in known for t in e["targets"]}
    results=[];proof=[];cfg={}
    for stage in ("fixed","clear","adaptive"):
        b=BASE/stage
        config=json.loads((b/"verified.json").read_text())
        cfg[stage]=config["sha256"]
        by=defaultdict(list)
        for r in read(b/"verified.jsonl",config):
            if r["session"]=="261209_S1A2":by[r["id"]].append(r)
        for tag,trials in by.items():
            e,t=lookup[tag]
            name=t["name"];kind=t["shape"]
            mass,com=s1_inertia()[name]
            weight=mass*9.81
            world=np.array(e["world_from_mesh"][name],float)
            up=world[:3,:3].T@np.array([0.,0.,1.])
            xyz,inward,sig=sample(stage,kind,tag)
            human=np.array(t["surface_mesh_m"])
            dist=cKDTree(human).query(xyz)[0]*1000
            for cut in CUTS:
                # Include all sites within a small tolerance at the boundary.
                mask=np.ones(len(xyz),bool) if cut is None else dist<=cut+.001
                ratio,z=certificate(xyz[mask]-com,inward[mask],up)
                proof.append(dict(surface=stage,id=tag,signature=sig,limit_mm=cut,n=int(mask.sum()),up=up.tolist(),
                                  com=com.tolist(),dual=z.tolist(),ratio=ratio))
                for r in trials:
                    p=r["profile"]
                    bound=CAP*len(p)*ratio
                    impossible=bool(bound+1.e-5<weight)
                    if impossible:
                        for candidate in r["results"].values():
                            sol=candidate["selected"]
                            if sol and (cut is None or sol["max_mm"]<=cut) and candidate["x1_rho"] is not None:
                                raise AssertionError(("Known witness contradicts bound",tag,stage,p,cut))
                    results.append(dict(surface=stage,id=tag,kind=kind,profile=p,limit_mm=cut,n=int(mask.sum()),
                              gravity_N=weight,upper_N=bound,ratio_to_weight=bound/weight,excluded=impossible))
        print(stage,len(by),len(results),flush=True)
    summaries=[]
    for surface in cfg:
        for cut in CUTS:
            for kind in ("top","leg"):
                for p in ("all","PPP","PPPP"):
                    g=[r for r in results if r["surface"]==surface and r["limit_mm"]==cut and r["kind"]==kind and p in ("all",r["profile"])]
                    summary=dict(surface=surface,kind=kind,profile=p,limit_mm=cut,n=len(g),
                        empty=sum(not r["n"] for r in g),excluded=sum(r["excluded"] for r in g),
                        median_sites=float(np.median([r["n"] for r in g])),
                        median_upper_N=float(np.median([r["upper_N"] for r in g])),weight_N=g[0]["gravity_N"])
                    summaries.append(summary)
                    if kind=="top" and p=="all":print(surface,cut,summary["empty"],summary["excluded"],round(summary["median_upper_N"],3))
    write_csv(BASE/"gravity-bounds.csv",summaries)
    write_csv(BASE/"gravity-bounds-trials.csv",results)
    save_json(BASE/"gravity-certificates.json",dict(source=digest(source),verified=cfg,mu=MU,cap=CAP,records=proof))

if __name__=="__main__":main()
