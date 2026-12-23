"""Upper-limit check for static support after adding local tabletop samples.

A binary variable assigns a surface index to one distinct represented hand
slot. Each assigned index has eight nonnegative friction-cone weights. There
are k assignments in total. A single observed slot cannot witness two groups.
The remaining active slots can be placed into any of the k groups. This
relaxes adjacency, decoder masks, arm reach and inter-tip collision checks.
The MILP checks nominal gravity feasibility only. Re-score every witness
independently for an eight-vertex force-box margin. Do not feed this test into
predictions, training or hyperparameter selection.
"""
import argparse,json,time
from collections import Counter
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix,csr_matrix,eye,hstack,kron,vstack
from .condex_capacity import BASE,MU,CAP,certificate
from .condex_oracle import menu
from .condex_recheck import primal
from .tables import write_csv
from .common import save_json,digest
from contactnet.teacher import rho

def matrices(x,n,task,k,regions):
    """Return the balance system in object coordinates, SI units."""
    m=len(x)
    a=np.cross(n,np.eye(3)[np.argmin(abs(n),axis=1)])
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    b=np.cross(n,a)
    angle=np.arange(8)*np.pi/4
    f=n[:,None]+MU*(a[:,None]*np.cos(angle)[None,:,None]+b[:,None]*np.sin(angle)[None,:,None])
    scale=max(.01,np.linalg.norm(x,axis=1).max())
    w=np.concatenate((np.cross(x[:,None]/scale,f),f),axis=2).reshape(-1,6).T
    rhs=task["w_ext"].copy();rhs[:3]/=scale
    slots=sorted(set.union(*regions))
    links=[(i,s) for i,labels in enumerate(regions) for s in sorted(labels)]
    ne=len(links)
    def incidence(key,count):
        return coo_matrix((np.ones(ne),([key(e) for e in links],np.arange(ne))),shape=(count,ne)).tocsr()
    point=incidence(lambda e:e[0],m)
    region=incidence(lambda e:slots.index(e[1]),len(slots))
    cap=kron(eye(m),np.ones((1,8)))
    zero=csr_matrix((m,8*m))
    mat=vstack([hstack([csr_matrix(w),csr_matrix((6,ne))]),
           hstack([cap,-CAP*point]),hstack([zero,point]),
           hstack([csr_matrix((len(slots),8*m)),region]),
           hstack([csr_matrix((1,8*m)),csr_matrix(np.ones((1,ne)))])],format="csc")
    lo=np.r_[rhs,np.full(2*m+len(slots),-np.inf),k]
    hi=np.r_[rhs,np.zeros(m),np.ones(m+len(slots)),k]
    c=np.zeros(8*m+ne)
    integer=np.r_[np.zeros(8*m),np.ones(ne)]
    bounds=Bounds(np.zeros_like(c),np.r_[np.full(8*m,CAP),np.ones(ne)])
    return c,LinearConstraint(mat,lo,hi),integer,bounds,links

def solve(x,n,task,p,options,seconds):
    ids=sorted(options)
    m=len(ids);k=len(p)
    if m<k or len(set().union(*options.values()))<k:return dict(status="no matching")
    u=-task["w_ext"][3:];weight=np.linalg.norm(u);u=u/weight
    ratio,_=certificate(x[ids],-n[ids],u)
    if ratio*CAP*k+1e-5<weight:return dict(status="continuous upper bound")
    c,con,binary,bounds,links=matrices(x[ids],n[ids],task,k,[options[i] for i in ids])
    result=milp(c,integrality=binary,bounds=bounds,constraints=con,
            options=dict(presolve=True,time_limit=seconds,mip_rel_gap=0.))
    if result.status==2:return dict(status="integer infeasible")
    if result.x is None:
        return dict(status="unresolved",reason=result.message)
    pick=[(int(ids[i]),int(s)) for (i,s),z in zip(links,result.x[8*m:],strict=True) if z>.5]
    anchors=[i for i,s in pick]
    if len(set(anchors))!=k or len({s for i,s in pick})!=k or len(anchors)!=k:
        raise AssertionError("Wrong cardinality")
    if not primal(x[anchors],-n[anchors],u,weight):raise ValueError("Witness failed direct force equilibrium")
    margin=rho(x[anchors],n[anchors],p,[None]*k,task)
    if margin is None:raise ValueError("Witness failed force-box LP")
    return dict(status="witness",assignments=pick,margin=margin)

def main(surfaces,seconds,tag,resume_from=None):
    stats=[];records=[]
    start=time.monotonic()
    dest=BASE/(tag+".jsonl")
    saved={}
    if resume_from:
        previous=BASE/(resume_from+".jsonl")
        cfg=json.loads(previous.with_suffix(".json").read_text())
        if digest(previous)!=cfg["sha256"] or cfg["mu"]!=MU or cfg["normal_cap_n"]!=CAP or cfg["cut_mm"]!=10.001:
            raise ValueError("Changed settings or interrupted search")
        with previous.open() as src:
            saved={(e["surface"],e["id"],e["profile"]):e for e in map(json.loads,src) if e["status"]!="unresolved"}
    with dest.with_suffix(".tmp").open("w") as fp:
        for i,(stage,r,x,n,task,options,sig) in enumerate(menu(surfaces),1):
            before=time.monotonic()
            old=saved.get((stage,r["id"],r["profile"]))
            if old is not None:
                if old["cloud"]!=sig or old["sites"]!=len(options):raise ValueError("Changed geometry")
                if old["status"]=="witness":
                    ids=[j for j,s in old["assignments"] if s in options[j]]
                    if len(ids)!=len(r["profile"]) or len({s for j,s in old["assignments"]})!=len(ids):
                        raise ValueError("Invalid previous contact assignment")
                    recomputed=rho(x[ids],n[ids],r["profile"],[None]*len(ids),task)
                    if recomputed is None or abs(old["margin"]-recomputed)>1.e-6:raise ValueError("Invalid witness")
                fp.write(json.dumps(old,separators=(",",":"),allow_nan=False)+"\n")
                records.append(old)
                continue
            res=solve(x,n,task,r["profile"],options,seconds)
            row=dict(surface=stage,id=r["id"],profile=r["profile"],sites=len(options),cloud=sig,
                     seconds=time.monotonic()-before,**res)
            fp.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n");fp.flush()
            records.append(row)
            if i==1 or i%10==0 or row["status"]=="unresolved":
                print(i,r["id"],r["profile"],res["status"],round(row["seconds"],1),round(time.monotonic()-start,1),flush=True)
    dest.with_suffix(".tmp").replace(dest)
    for stage in surfaces:
        for p in ("all","PPP","PPPP"):
            g=[r for r in records if r["surface"]==stage and p in ("all",r["profile"])]
            counts=Counter(r["status"] for r in g)
            stats.append(dict(surface=stage,profile=p,n=len(g),unresolved=counts["unresolved"],witness=counts["witness"],
                 upper_excluded=counts["continuous upper bound"],no_matching=counts["no matching"],
                 mip_infeasible=counts["integer infeasible"]))
            print(stats[-1])
    write_csv(BASE/(tag+".csv"),stats)
    save_json(dest.with_suffix(".json"),dict(sha256=digest(dest),seconds=time.monotonic()-start,summary=stats,
                           budget_s=seconds,cut_mm=10.001,rays=8,normal_cap_n=CAP,mu=MU,resume_from=resume_from))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--surfaces",nargs="+",default=["fixed","clear","adaptive"],choices=["fixed","clear","adaptive"])
    p.add_argument("--seconds",type=float,default=8.)
    p.add_argument("--tag",default="gravity-integer")
    p.add_argument("--resume-from")
    main(**vars(p.parse_args()))
