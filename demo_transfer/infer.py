"""Frozen Middle inference on the two private demonstration bundles, without any optimizer."""
from pathlib import Path
import argparse, json, time
from types import SimpleNamespace
from functools import lru_cache
from collections import Counter
import numpy as np
import torch

from contactnet.experiment import create_model
from contactnet.teacher import condition,proposals,score
from contactnet.quality import load_scorer as point_scorer
from contactnet.decoding import draw,geometry,estimate,select
from contactnet.pinch import task_for, query, export_grasp, canonical_profile
from contactnet.pinch_model import load_mixed
from contactnet.pinch_metrics import nearest
from contactnet.pinch_quality import load_scorer
from contactnet.pinch_rerank import generate
from contactnet.pinch_refine import refine
from .common import ROOT,DATA,RUN,digest,save_json
from .scenes import cases,key_name,observation_pair,load_sites,slot_names

GR=ROOT/"runs/robotiq_study"
HOT=ROOT/"runs/hot3d_study"
AR=ROOT/"runs/arctic_study"
PATHS={
 "mixed":(GR/"mixed/mixed.best.pt",GR/"quality/score.best.pt"),
 "enriched":(GR/"enriched_fit/mixed.best.pt",GR/"quality_enriched/score.best.pt"),
 "axis8":(GR/"axis8/mixed.best.pt",GR/"quality_enriched/score.best.pt"),
 "focus8":(GR/"focus8/mixed.best.pt",GR/"quality_enriched/score.best.pt"),
 "round":(HOT/"prn_stats/fit.best.pt",HOT/"quality/quality.best.pt"),
 "round_base":(HOT/"pre_mix/fit.best.pt",HOT/"quality/quality.best.pt"),
 "hinge":(AR/"transfer/fit.best.pt",AR/"ar_quality/quality.best.pt"),
 "hinge_base":(HOT/"ahead/fit.best.pt",AR/"ar_quality/quality.best.pt"),
}
P_MODES=("round","round_base")

@lru_cache(maxsize=4)
def model(name,device):
    path,rank=PATHS[name]
    if name not in P_MODES and name not in ("hinge","hinge_base"):
        net,c=load_mixed(path,device)
        if any(task_for(d)!=c["tasks"][d] for d in ("hot3d","arctic")):raise ValueError("Changed mixed task")
        return net,load_scorer(rank,device),None
    ckpt=torch.load(path,weights_only=True,map_location="cpu")
    spec=dict(test_people=[],test_objects=[])
    spec.update(ckpt["split"])
    net=create_model(SimpleNamespace(**spec,command="predict",init=path,device=device)).eval()
    ref=ckpt if name!="hinge_base" else torch.load(PATHS["hinge"][0],map_location="cpu",weights_only=True)
    task=ref["details"]["task"]
    if ref["details"]["seed"]!=3 or ref["details"]["partitions"]!=8:
        raise ValueError("Unexpected point model search")
    return net,point_scorer(rank,task,ref["split"],device),task

def apply(T,x,point=True):
    y=np.asarray(x)@T[:3,:3].T
    return (y+T[:3,3] if point else y).tolist()

def solution(e,targets,q,c,mixed):
    ids=c["anchors"]
    groups=np.array(c["part"])
    assignment=canonical_profile(c["part"]) if mixed else q["profile"]
    T=q["pose"]
    xyz=q["surf"]["xyz"][ids]
    nx=q["surf"]["normal"][ids]
    world=apply(T,xyz)
    local=[]
    gripper=None
    items=[]
    slots=slot_names(targets)
    for i,idx in enumerate(ids):
        link=idx//2048
        part=targets[link]["name"]
        pos=np.array(world[i])
        W=np.array(e["world_from_mesh"][part])
        mask=groups[q["slot"]]==i
        demo=q["x"][mask]*q["surf"]["radius"]+q["surf"]["origin"]
        diff=float(np.linalg.norm(demo-xyz[i],axis=1).min()*1000)
        valid=np.flatnonzero(groups==i).tolist()
        items.append(dict(tool=q["profile"][i],part=part,anchor=idx,index_in_mesh_samples=idx%2048,
                       source_slots=valid,regions=[slots[j] for j in valid],distance_mm=diff,
                       mesh_xyz_m=apply(np.linalg.inv(W),pos),
                       mesh_normal=(W[:3,:3].T@T[:3,:3]@nx[i]).tolist(),
                       world_xyz_m=pos.tolist(),world_normal=apply(T,nx[i],False),
                       session_ue_cm=(pos*[100,-100,100]*e["scale"]).tolist()))
    if mixed:
        gripper=export_grasp(q,ids[0])
        W=np.array(e["world_from_mesh"][items[0]["part"]])
        gripper.update(part=items[0]["part"],world_pair_m=apply(T,gripper["pair_xyz_m"]),
                       mesh_pair_m=apply(np.linalg.inv(W)@T,gripper["pair_xyz_m"]),
                       T_world_from_tcp=(T@np.asarray(gripper["T_object_from_tcp"])).tolist(),
                       T_world_from_native=(T@np.asarray(gripper["T_object_from_native"])).tolist())
    return dict(assignment=assignment,groups=items,gripper=gripper,mean_mm=c["distance_mm"],max_mm=c["max_distance_mm"],
                within10=c["max_distance_mm"]<=10.0)

def point_near(pool,budget):
    """Rank the in-band proposals with no access to LP outcomes."""
    if not pool or not 1<=budget<=8:raise ValueError("Empty or invalid search")
    if any("rho" in c or "feasible" in c for c in pool):raise ValueError("No LP outcomes allowed")
    band=[c for c in pool if c["max_distance_mm"]<=10]
    if not band:
        limit=min(c["max_distance_mm"] for c in pool)+1.
        band=[c for c in pool if c["max_distance_mm"]<=limit]
    return select(band,budget,4,deduplicate=True)

def predict(e,name,targets,obs,pair,mode,p,device,batch,distance_first=False):
    mixed=mode not in P_MODES
    name_model=mode if mixed or "joint" not in obs else ("hinge" if mode=="round" else "hinge_base")
    net,quality,task=model(name_model,device)
    if mixed:
        task=task_for("arctic" if "joint" in obs else "hot3d")
        q=query(obs,task,p,pair)
    else:
        q=condition(obs,task,p)
    parts=proposals(q,8,3)
    if not parts:raise ValueError("Empty partition set")
    if mixed:
        a=SimpleNamespace(beam=4,top=2,draws=128,seed=3,sample_top=4,temperature=1.15,extra_prior=20.,batch=batch)
        raw,samples,near=generate(net,quality,q,parts,a,keep=64)
        shortlist=refine(quality,q,raw+samples+near,"full",64,73,1)["local"]
    else:
        raw=net.predict(q,parts,4,2)
        samples=draw(net,q,parts,128,3,4,1.15,20.0,batch=batch)
        pool=raw+samples+(nearest(q,parts,len(parts)) if distance_first else [])
        geometry(q,pool)
        estimate(q,pool,task,quality)
        shortlist=point_near(pool,len(raw)) if distance_first else select(pool,len(raw),4,deduplicate=True)
    if not 1<=len(shortlist)<=8:raise ValueError("Invalid shortlist length")
    # Save the network's first raw prediction separately, then verify just the chosen shortlist.
    raw0=solution(e,targets,q,raw[0],mixed)
    verified=[dict(c,rho=score(q,c["anchors"],task,c["part"])) for c in shortlist]
    best=max((i for i,x in enumerate(verified) if x["rho"] is not None),key=lambda i:verified[i]["rho"],default=None)
    chosen=solution(e,targets,q,shortlist[best if best is not None else 0],mixed)
    return dict(status="no_equilibrium" if best is None else "supported",model=name_model,
                T_world_from_object=obs["pose"].tolist(),first_raw=raw0,checked=verified,winner=best,
                rho=None if best is None else verified[best]["rho"],selected=chosen,
                near_supported=bool(best is not None and chosen["within10"]))

@torch.no_grad()
def run(a):
    start=time.monotonic()
    torch.manual_seed(3)
    mixed=a.model not in P_MODES
    profiles=["GPP","GPPP"] if mixed else ["PPP","PPPP"]
    sites=load_sites() if mixed else None
    if mixed and a.distance_first:raise ValueError("Gripper already uses a distance band")
    out=a.out or RUN/(("local_" if a.adaptive_top else "")+a.model+("_near" if a.distance_first else ""))
    out.mkdir(exist_ok=True,parents=True)
    final=out/"predictions.jsonl"
    if final.exists():raise ValueError("Choose another output directory")
    models=[a.model] if mixed else [a.model,"hinge" if a.model=="round" else "hinge_base"]
    sources={k:[dict(path=str(path.relative_to(ROOT)),sha256=digest(path)) for path in PATHS[k]] for k in models}
    config=dict(model=a.model,device=a.device,batch=a.batch,models=sources,index=digest(DATA/"index.json"),
              catalog=digest(DATA/"poses.json") if mixed else None,profiles=profiles,
              task="pilot_object_fixed_1N",max_lp=8,draws=128,search="step_local" if mixed else "sample128",
              coordinates="unscaled CAD metres, right-handed, world positions divided by scene scale")
    if a.adaptive_top:config["adaptive_top"]=digest(DATA/"adaptive/index.json")
    if a.distance_first:config["search"]="sample128_nearest_band"
    save_json(out/"config.json",config)
    counts=Counter()
    n=0
    with final.with_suffix(".tmp").open("w") as f:
        for e,name,targets in cases():
            if a.only and e["id"] not in a.only:continue
            active=sum(len(t["active"]) for t in targets)
            tag=key_name(e,name)
            obs,pair=observation_pair(e,name,targets,sites,mixed,a.adaptive_top)
            for p in profiles:
                row=dict(id=tag,event=e["id"],session=e["session"],k=e["keyframe"],phase=e["phase"],
                       st=e["contact_st"],target=name,kind=targets[0]["shape"] if name!="box" else "box",
                       profile=p,active_slots=active,available_poses=len(pair["anchor"]) if pair else 0)
                if active<len(p):row["status"]="not_enough_regions"
                elif mixed and pair is None:row["status"]="no_gripper_site"
                else:
                    row.update(predict(e,name,targets,obs,pair,a.model,p,a.device,a.batch,a.distance_first))
                    n+=1
                    if n==1 or n%30==0:print(n,tag,p,row["status"],row["rho"],round(time.monotonic()-start,2),flush=True)
                counts[p+"_"+row["status"]]+=1
                f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
            f.flush()
    final.with_suffix(".tmp").replace(final)
    print(n,counts,round(time.monotonic()-start,2),flush=True)
    save_json(out/"summary.json",dict(predictions=n,counts=counts,seconds=time.monotonic()-start,sha256=digest(final)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=[m for m in PATHS if not m.startswith("hinge")])
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--out",type=Path)
    p.add_argument("--only",nargs="+")
    p.add_argument("--adaptive-top",action="store_true")
    p.add_argument("--distance-first",action="store_true")
    run(p.parse_args())
