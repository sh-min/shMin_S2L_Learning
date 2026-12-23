"""Exhaust every top contact tuple within 10 mm on fixed and tip-filtered surfaces.

This diagnostic upper bound is separate from inference. No solution found by
this script is used to train, generate, rank or simulate model predictions.
"""
import itertools,json,time
from collections import Counter
import numpy as np
from contactnet.teacher import rho
from .condex_capacity import BASE,sample,MU,CAP
from .common import DATA,save_json,digest
from .condex_tables import read
from .gravity import s1_inertia
from .tables import write_csv

def distinct_regions(options,ids):
    """Each tip has a witness in its assigned group, so witnesses use distinct slots."""
    sets=sorted((options[i] for i in ids),key=len)
    def feasible(i,used):
        return i==len(sets) or any(feasible(i+1,used|{s}) for s in sets[i]-used)
    return feasible(0,set())

def menu(surfaces=("fixed","clear")):
    path=DATA/"261209_S1A2.json"
    known=json.loads(path.read_text())["frames"]
    lookup={e["id"]+"_"+t["name"]:(e,t) for e in known for t in e["targets"]}
    for stage in surfaces:
        b=BASE/stage
        cfg=json.loads((b/"verified.json").read_text())
        for r in read(b/"verified.jsonl",cfg):
            if r["session"]!="261209_S1A2" or r["kind"]!="top":continue
            e,t=lookup[r["id"]]
            mass,com=s1_inertia()[t["name"]]
            rot=np.array(e["world_from_mesh"][t["name"]])[:3,:3]
            up=rot[2]
            xyz,inward,sig=sample(stage,"top",r["id"])
            contact=np.asarray(t["surface_mesh_m"])
            delta=np.linalg.norm(xyz[:,None]-contact[None],axis=2)
            # Include an additional micron for rounding, to enlarge the search region.
            near=delta<=.010001
            slots=np.array(t["slot_ids"])
            options={j:set(map(int,slots[near[j]]))for j in np.flatnonzero(near.any(1))}
            task=dict(w_ext=np.r_[np.zeros(3),-up*mass*9.81],ED=np.vstack([np.zeros((3,3)),rot.T]),mu=MU,normal_cap_n=CAP)
            yield stage,r,xyz-com,-inward,task,options,sig

def main():
    rows=[];audit=[]
    start=time.monotonic()
    out=BASE/"gravity-oracle.jsonl"
    with out.with_suffix(".tmp").open("w") as f:
        for z,(stage,r,xyz,normal,task,options,sig) in enumerate(menu(),1):
            p=r["profile"]
            report=dict(surface=stage,id=r["id"],profile=p,sites=len(options),
                   combinations=0,assigned=0,supported=0,assigned_supported=0,avg_best=0.)
            best=None;all_best=None
            for ids in itertools.combinations(options,len(p)):
                good=distinct_regions(options,ids)
                margin=rho(xyz[list(ids)],normal[list(ids)],p,[None]*len(p),task)
                report["combinations"]+=1
                report["assigned"]+=int(good)
                if margin is not None:
                    report["supported"]+=1
                    all_best=max(all_best or 0.,margin)
                    if good:
                        report["assigned_supported"]+=1
                        best=max(best or 0.,margin)
                f.write(json.dumps(dict(surface=stage,id=r["id"],profile=p,indices=list(map(int,ids)),
                      can_assign=good,rho=margin),separators=(",",":"),allow_nan=False)+"\n")
            report.update(best_unassigned=all_best,avg_best=best)
            rows.append(report)
            audit.append(dict(id=r["id"],surface=stage,profile=p,cloud=sig))
            if z==1 or z%20==0:print(z,r["id"],report["combinations"],round(time.monotonic()-start,1),flush=True)
    out.with_suffix(".tmp").replace(out)
    stats=[]
    for surface in ("fixed","clear"):
        for p in ("all","PPP","PPPP"):
            g=[r for r in rows if r["surface"]==surface and p in ("all",r["profile"])]
            s=dict(surface=surface,profile=p,n=len(g),combinations=sum(r["combinations"] for r in g),
                   count_possible=sum(r["combinations"]>0 for r in g),assignable=sum(r["assigned"]>0 for r in g),
                   supported_any=sum(r["supported"]>0 for r in g),
                   supported_assignable=sum(r["assigned_supported"]>0 for r in g),
                   mean_best=sum(r["avg_best"] or 0. for r in g)/len(g))
            stats.append(s);print(s,flush=True)
    write_csv(BASE/"gravity-oracle.csv",stats)
    write_csv(BASE/"gravity-oracle-cases.csv",rows)
    save_json(BASE/"gravity-oracle.json",dict(sha256=digest(out),summary=stats,inputs=audit,limit_mm=10.001,
        load="world gravity around actual COM",weight_kg=s1_inertia()["top"][0],mu=MU,cap=CAP,rays=8))

if __name__=="__main__":main()
