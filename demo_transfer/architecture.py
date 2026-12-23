"""Run matched ablations with saved T-RO weights on the common validation observations.

No teacher or LP result is visible when decoding.  Checkpoint selection is from
the official HOT3D training validation split only.  Original Net1 predictions
are read from the frozen ConDexScale comparison for the shared-group control.
"""
import argparse
import json
import time
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
from contactnet.decoding import geometry
from contactnet.experiment import create_model
from contactnet.teacher import condition, proposals, score
from .common import ROOT, digest, save_json
from .condex_eval import checked_source
from .condex_hot3d import examples,config
from .condex_original import compatible
from .condex_predict import eligible_cases
from .condex_tables import BASE,read
from .scenes import key_name

HOT=ROOT/"runs"/"hot3d_study"
OUT=BASE/"architecture"
VARIANTS=("focused","closure","ahead","prn_stats")
FLAGS=("closure","lookahead","partition_mechanics")

def load(name,device="cpu"):
    path=HOT/name/"fit.best.pt"
    if path.resolve().parent.parent!=HOT.resolve():raise ValueError("Expected a HOT3D run")
    ck=torch.load(path,weights_only=True,map_location="cpu")
    cfg=config()
    if ck["split"]!=cfg["split"] or ck["details"]["task"]!=cfg["task"]:raise ValueError("Population or load mismatch")
    opts=ck["options"]
    if name in VARIANTS:
        baseline=json.loads((HOT/VARIANTS[0]/"fit.jsonl").read_text().splitlines()[0])["options"]
        shared=lambda o:{k:v for k,v in o.items() if k not in ("out",*FLAGS)}
        if ck["details"]!=cfg or shared(opts)!=shared(baseline):raise ValueError("Uncontrolled training change")
        if any(bool(ck.get(k,False))!=(j<VARIANTS.index(name)) for j,k in enumerate(FLAGS)):
            raise ValueError("Unexpected model flags")
    net=create_model(SimpleNamespace(**cfg["split"],init=path,command="predict",device=device)).eval()
    meta=dict(name=name,checkpoint=str(path.relative_to(ROOT)),checkpoint_sha256=digest(path),epoch=ck["epoch"],
        options=opts,params=sum(p.numel() for p in net.parameters()),flags={k:bool(ck.get(k,False)) for k in FLAGS})
    return net,meta

def queries(dataset):
    folder=BASE/dataset
    if dataset=="fixed":
        cfg,by,_=checked_source(folder)
        if cfg["tro"]["task"]!=config()["task"]:raise ValueError("Pilot task changed")
        for e,name,ts,obs in eligible_cases(False,False):
            tag=key_name(e,name)
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                r=by.pop((tag,p))
                if obs["meta"]["surface"]!=r["surface"]:raise ValueError("CAD mismatch")
                yield tag,r["session"],r["kind"],p,obs,r["methods"]
    elif dataset=="hot3d_val":
        manifest=json.loads((folder/"blind.json").read_text())
        by={(r["meta"]["clip"],r["meta"]["row"],r["profile"]):r for r in read(folder/"blind.jsonl",manifest)}
        for z,e,t,obs,cad in examples():
            for p in ("PPP","PPPP"):
                if compatible(t,p)!="eligible":continue
                rec=by.pop((z["clip"],z["row"],p))
                if rec["meta"]!=obs["meta"]:raise ValueError("HOT3D mismatch")
                yield z["clip"]+"#"+str(z["row"]),rec["meta"]["sequence"],str(z["object_id"]),p,obs,rec["candidates"]
    else:raise ValueError(dataset)
    if by:raise ValueError("Unpaired observation")

def verify_predictions(paths,ref):
    for key,reference in [("greedy","tro"),("shared","tro_net2"),("beam","tro_beam")]:
        if [(v["part"],v["anchors"]) for v in paths[key]]!=[(v["part"],v["anchors"]) for v in ref[reference]][:len(paths[key])]:
            raise ValueError("Reference replay differs "+reference)

def signature(dataset):
    return digest(BASE/dataset/"blind.jsonl")

def output_file(name,dataset):return OUT/(dataset+"-"+name+".jsonl")

@torch.inference_mode()
def generate(variant,dataset,device):
    OUT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    net,meta=load(variant,device)
    task=config()["task"]
    meta.update(source=signature(dataset),device=device,dataset=dataset)
    path=output_file(variant,dataset)
    old={}
    if path.is_file():
        status=json.loads(path.with_suffix(".json").read_text())
        if any(status.get(k)!=v for k,v in meta.items()) or digest(path)!=status["sha256"]:
            raise ValueError("Unexpected existing run")
        print("checked",path,flush=True)
        return
    temp=path.with_suffix(".tmp")
    spec=path.with_suffix(".progress.json")
    if temp.exists():
        if json.loads(spec.read_text())!=meta:raise ValueError("Partial data uses other settings")
        with temp.open() as fp:
            for r in map(json.loads,fp):old[r["id"],r["profile"]]=r
    else:save_json(spec,meta)
    count=Counter(); start=time.monotonic()
    with temp.open("a") as f:
        for num,(tag,block,kind,p,obs,ref) in enumerate(queries(dataset),1):
            count[p]+=1
            if (tag,p) in old:
                old.pop((tag,p))
                continue
            q=condition(obs,task,p)
            parts=proposals(q,8,3)
            limit=min(len(ref["original_beam"]),len(ref["tro_beam"]))
            shared=ref["original"][0]["part"]
            paths=dict(greedy=net.predict(q,parts,1,1),shared=net.predict(q,[shared],1,1),beam=net.predict(q,parts,4,2)[:limit])
            if not 1<=limit<=8 or len(paths["beam"])!=limit:raise ValueError("Mismatch in candidate counts")
            if variant=="prn_stats" and device=="cpu":verify_predictions(paths,ref)
            if paths["shared"][0]["part"]!=shared:raise ValueError("Lost assignment")
            all_candidates=sum(paths.values(),[])
            geometry(q,all_candidates)
            row=dict(id=tag,block=block,kind=kind,profile=p,budget=limit,paths=paths)
            # All three lists are final before the first physical query.
            memo={}
            for c in all_candidates:
                if "rho" in c or len(set(c["anchors"]))!=len(p) or not np.isfinite(c["log_probability"]):raise ValueError("Invalid tuple")
                key=tuple(c["anchors"])
                if key not in memo:memo[key]=score(q,c["anchors"],task,c["part"])
                c["rho"]=memo[key]
            f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            f.flush()
            if num==1 or num%50==0:print(variant,dataset,num,round(time.monotonic()-start,1),flush=True)
    if old:raise ValueError("Unexpected retained rows")
    meta.update(sha256=digest(temp),n=sum(count.values()),counts=count,seconds=time.monotonic()-start)
    temp.replace(path)
    save_json(path.with_suffix(".json"),meta)
    spec.unlink()
    print("done",variant,dataset,meta["n"],round(meta["seconds"],1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",nargs="+",default=["prn_stats","focused","closure","ahead"])
    p.add_argument("--datasets",nargs="+",choices=["fixed","hot3d_val"],default=["fixed","hot3d_val"])
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    for ds in a.datasets:
        for v in a.models:generate(v,ds,a.device)
