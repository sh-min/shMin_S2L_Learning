"""Independent checks for the 10-mm exhaustions and gravity upper bounds.

This code uses one 3-vector per selected point, tangential half-space
constraints, and exact balance of gravity. It does not call the box metric.
"""
import csv,json,itertools
from collections import Counter,defaultdict
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from .common import DATA,digest,save_json
from .gravity import s1_inertia
from .condex_capacity import BASE,sample

def primal(x,n,u,weight,mu=.6,cap=10.):
    """Direct force-on-object balance with regular octagonal friction bounds."""
    k=len(n)
    A=np.zeros((10*k,3*k))
    b=np.zeros(10*k)
    moment=[]
    for j,(p,inward) in enumerate(zip(x,n,strict=True)):
        t=np.cross(inward,np.eye(3)[np.abs(inward).argmin()])
        t/=np.linalg.norm(t)
        s=np.cross(inward,t)
        mids=(np.arange(8)+.5)*np.pi/4
        edges=np.outer(np.cos(mids),t)+np.outer(np.sin(mids),s)-np.cos(np.pi/8)*mu*inward
        A[10*j:10*j+10,3*j:3*j+3]=np.vstack([edges,-inward,inward])
        b[10*j+9]=cap
        a1,a2,a3=p
        moment.append([[0,-a3,a2],[a3,0,-a1],[-a2,a1,0]])
    eq=np.vstack([np.tile(np.eye(3),(1,k)),np.hstack(moment)])
    rhs=np.r_[u*weight,np.zeros(3)]
    sol=linprog(np.zeros(3*k),A,b,eq,rhs,bounds=(None,None),method="highs-ds")
    if sol.status==2:return False
    if not sol.success or abs(eq@sol.x-rhs).max()>1e-6 or (A@sol.x-b).max()>1e-6:raise ValueError(sol.message)
    return True

def main():
    cert=json.loads((BASE/"gravity-certificates.json").read_text())
    source=DATA/"261209_S1A2.json"
    if cert["source"]!=digest(source):raise ValueError("Changed source")
    a=json.loads((BASE/"gravity-oracle.json").read_text())
    if digest(BASE/"gravity-oracle.jsonl")!=a["sha256"]:raise ValueError("Changed enumeration")
    by=defaultdict(dict)
    with (BASE/"gravity-oracle.jsonl").open() as f:
        for r in map(json.loads,f):
            item=by[r["surface"],r["id"],r["profile"]]
            ids=tuple(r["indices"])
            if ids in item:raise ValueError("Duplicate set")
            item[ids]=r
    events={e["id"]+"_"+t["name"]:(e,t) for e in json.loads(source.read_text())["frames"] for t in e["targets"]}
    reports=[]
    with (BASE/"gravity-bounds-trials.csv").open(encoding="utf-8-sig") as f:
        cases={(r["surface"],r["id"],r["profile"],r["limit_mm"]):r for r in csv.DictReader(f)}
    count=Counter()
    for r in cert["records"]:
        stage,tag,cut=r["surface"],r["id"],r["limit_mm"]
        e,t=events[tag]
        pts,normals,signature=sample(stage,t["shape"],tag)
        if r["signature"]!=signature:raise ValueError("Different surface")
        mass,com=s1_inertia()[t["name"]]
        up=np.array(e["world_from_mesh"][t["name"]])[2,:3]
        np.testing.assert_allclose(up,r["up"],atol=1e-10)
        np.testing.assert_allclose(com,r["com"],atol=1e-10)
        dist=cdist(pts,t["surface_mesh_m"])*1000.
        idx=np.arange(len(pts)) if cut is None else np.flatnonzero(dist.min(1)<=cut+.001)
        if len(idx)!=r["n"]:raise ValueError("Wrong neighborhood")
        z=np.array(r["dual"])
        nx=normals[idx]
        v=z[:3]-np.cross(pts[idx]-com,z[3:])
        direction=(nx*v).sum(1)
        tangential=np.linalg.norm(v-direction[:,None]*nx,axis=1)
        upper=max(0.,(direction+cert["mu"]*tangential).max(initial=0.))/(z[:3]@up)
        if not np.isclose(upper,r["ratio"],atol=1.e-9):raise ValueError("Certificate mismatch")
        count["certificates"]+=1
        for p in ("PPP","PPPP"):
            k=stage,tag,p,str(cut) if cut is not None else ""
            prev=cases.pop(k,None)
            if not prev:continue
            bound=upper*cert["cap"]*len(p)
            if (bound+1.e-5<mass*9.81)!=(prev["excluded"]=="True"):raise ValueError("Classification")
            count["profile_bounds"]+=1
            if stage=="adaptive" or t["shape"]!="top" or cut!=10:continue
            working=by.pop((stage,tag,p),{})
            slots=np.array(t["slot_ids"])
            active=t["active"]
            min_by_slot=np.stack([dist[:,slots==s].min(1) for s in active],axis=1)
            orders=np.asarray(list(itertools.permutations(range(len(active)),len(p))))
            okay=loose=0
            for ids in itertools.combinations(idx,len(p)):
                record=working.pop(ids)
                assignable=(min_by_slot[list(ids)][np.arange(len(p))[None,:],orders]<=10.001).all(1).any()
                if bool(assignable)!=record["can_assign"]:raise ValueError("Mismatch in group assignments")
                support=primal(pts[list(ids)]-com,normals[list(ids)],up,mass*9.81)
                if support!=(record["rho"] is not None):raise ValueError(("Force equilibrium mismatch",ids,tag))
                count["sets"]+=1
                okay+=int(assignable and support)
                loose+=int(support)
            if working:raise ValueError("Extraneous combinations")
            count["profile_trials"]+=1
            count["with_assignment"]+=int(okay>0)
            count["without_assignment"]+=int(loose>0)
        if count["certificates"]%300==0:print(dict(count),flush=True)
    if by or cases:raise ValueError("Residual observations")
    if count["sets"]!=sum(r["combinations"] for r in a["summary"] if r["profile"]=="all"):raise ValueError("Set count mismatch")
    save_json(BASE/"gravity-recheck.json",dict(counts=count,sources={name:digest(BASE/name) for name in
        ["gravity-oracle.jsonl","gravity-bounds-trials.csv","gravity-certificates.json"]}))
    print(dict(count))

if __name__=="__main__":main()
