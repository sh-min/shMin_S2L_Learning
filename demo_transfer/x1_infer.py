"""Frozen proposal and quality networks under the x1 mass and orientation.

Keep one set of network candidates and test two separate up-to-eight LP budgets
for proximity-prioritized and unconstrained ranking. This diagnostic is outside
the original training load distribution.
"""
import argparse, json, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from contactnet.pinch import query,task_for
from contactnet.teacher import proposals,score
from contactnet.decoding import draw,geometry
from contactnet.pinch_metrics import nearest
from contactnet.pinch_quality import features,components
from contactnet.pinch_refine import children,plans
from .common import RUN,DATA,ROOT,digest,save_json
from .gravity import x1_task
from .scenes import cases,key_name,observation_pair,load_sites
from .infer import model,solution,PATHS

def estimate(net,q,task,pool):
    """The frozen two-budget head encodes rigid objects via zero hinge features."""
    if not pool:return
    if "joint" in q:raise ValueError("x1 rigid body only")
    ids=np.asarray([c["anchors"] for c in pool])
    device=next(net.parameters()).device
    values=[torch.as_tensor(v,device=device) for v in components(q,q["pinch"],ids)]
    formulation=dict(task,joint=task_for("arctic")["joint"])
    x,edge=features(*values,formulation)
    values=net.utility(*net(x,edge)).tolist()
    if not np.isfinite(values).all():raise ValueError("Invalid ranker output")
    for c,(full,low) in zip(pool,values,strict=True):c.update(full=full,low=low)

def choices(net,quality,q,task,batch):
    parts=proposals(q,8,3)
    raw=net.predict(q,parts,beam=4,top=2)
    samples=draw(net,q,parts,128,3,4,1.15,20.,batch=batch,keep=64)
    pool=raw+samples+nearest(q,parts,len(parts))
    geometry(q,pool)
    estimate(quality,q,task,pool)
    extra=children(q,pool,"full",64,73)
    estimate(quality,q,task,extra)
    pool+=extra
    planned=plans(pool,"full")
    return raw,pool,{key:planned[key] for key in ["local","combined"]}

def finalize(r,chosen,e,ts,q,task):
    if not 1<=len(chosen)<=8:raise ValueError("Invalid budget")
    checked=[dict(c,rho=score(q,c["anchors"],task,c["part"])) for c in chosen]
    winner=max((i for i,c in enumerate(checked) if c["rho"] is not None),key=lambda i:checked[i]["rho"],default=None)
    selected=solution(e,ts,q,checked[winner if winner is not None else 0],True)
    return dict(r,status="no_equilibrium" if winner is None else "supported",winner=winner,checked=checked,
          rho=None if winner is None else checked[winner]["rho"],selected=selected,
          near_supported=bool(winner is not None and selected["within10"]))

def emit(name,rows,config):
    d=RUN/name
    d.mkdir(exist_ok=True,parents=True)
    dest=d/"predictions.jsonl"
    if (d/"config.json").exists() and json.loads((d/"config.json").read_text())!=config:
        raise ValueError("Configuration changed")
    counts=Counter()
    with dest.with_suffix(".tmp").open("w") as f:
        for r in rows:
            counts[r["kind"]+"_"+r["profile"]+"_"+r["status"]]+=1
            f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
    dest.with_suffix(".tmp").replace(dest)
    save_json(d/"config.json",config)
    save_json(d/"summary.json",dict(predictions=sum("checked" in r for r in rows),counts=counts,
                                   supported_near=sum(r.get("near_supported",False) for r in rows),sha256=digest(dest)))
    print(name,counts,flush=True)

@torch.no_grad()
def run(mode="axis8",session="261209_S1A2",device="cpu",batch=8,kind="top",adaptive=False):
    if mode not in PATHS:raise ValueError(mode)
    start=time.monotonic()
    torch.manual_seed(3)
    profiles=["GPP","GPPP"]
    config=dict(model=mode,session=session,device=device,batch=batch,
           models={mode:[dict(path=str(path.relative_to(ROOT)),sha256=digest(path)) for path in PATHS[mode]]},
           index=digest(DATA/"index.json"),catalog=digest(DATA/"poses.json"),profiles=profiles,
           kind=kind,task="x1_COM_gravity",max_lp=8,draws=128,keep=64,children=64,seed=3)
    if adaptive:config["adaptive_top"]=digest(DATA/"adaptive/index.json")
    sites=load_sites()
    net,quality,_=model(mode,device)
    by_plan={"local":[],"combined":[]}
    for e,n,ts in cases():
        if e["session"]!=session or n=="box" or ts[0]["shape"]!=kind:continue
        active=sum(len(t["active"]) for t in ts)
        tag=key_name(e,n)
        obs,pair=observation_pair(e,n,ts,sites,True,adaptive)
        for p in profiles:
            r=dict(id=tag,event=e["id"],session=session,k=e["keyframe"],phase=e["phase"],
                   st=e["contact_st"],target=n,kind=kind,profile=p,active_slots=active,model=mode,
                   available_poses=len(pair["anchor"]) if pair else 0)
            if active<len(p) or pair is None:
                r["status"]="not_enough_regions" if active<len(p) else "no_gripper_site"
                for rows in by_plan.values():rows.append(r)
                continue
            task,mass,com=x1_task(e,n,obs["pose"])
            q=query(obs,task,p,pair)
            raw,pool,plans=choices(net,quality,q,task,batch)
            r.update(task=task,mass_kg=mass,com_m=com.tolist(),T_world_from_object=obs["pose"].tolist(),
                     first_raw=solution(e,ts,q,raw[0],True),pool=len(pool))
            for name,selected in plans.items():
                by_plan[name].append(finalize(r,selected,e,ts,q,task))
            print(tag,p,*[v[-1]["rho"] for v in by_plan.values()],round(time.monotonic()-start,1),flush=True)
    for name,rows in by_plan.items():
        if not rows:raise ValueError("No queries")
        emit("x1_"+kind+"_"+("adaptive_" if adaptive else "")+mode+"_"+name,rows,dict(config,search=name))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",default="axis8")
    p.add_argument("--session",default="261209_S1A2")
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--kind",choices=["leg","top"],default="top")
    p.add_argument("--adaptive",action="store_true")
    run(**vars(p.parse_args()))
