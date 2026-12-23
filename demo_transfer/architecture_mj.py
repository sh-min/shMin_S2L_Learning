"""Export T-RO ablations for the exact 108 x1 comparisons under gravity."""
import argparse
import json
import time
import torch
from contactnet.decoding import geometry
from contactnet.teacher import condition,proposals,score
from .architecture import load,VARIANTS,OUT,output_file
from .condex_eval import checked_source
from .condex_original import compatible
from .condex_predict import eligible_cases
from .condex_tables import BASE,read
from .common import digest,save_json
from .scenes import key_name
from .infer import solution
from .gravity import x1_task

@torch.inference_mode()
def generate(ds,variants=None,label='steps'):
    start=time.monotonic()
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    folder=BASE/ds
    cfg,raw,signature=checked_source(folder)
    pilot=cfg["tro"]["task"]
    meta=json.loads((folder/"verified.json").read_text())
    verified={(r["id"],r["profile"]):r for r in read(folder/"verified.jsonl",meta)}
    if not label.replace("_","").isalnum() or (label=="steps" and variants):raise ValueError("Choose a new surface output")
    models={v:load(v) for v in (variants or VARIANTS[:-1])}
    if any(v in {"tro","original"} for v in models):raise ValueError("Reserved method")
    archive={}
    if ds=="fixed":
        for v in models:
            path=output_file(v,ds)
            info=json.loads(path.with_suffix(".json").read_text())
            if info["source"]!=signature or info["checkpoint_sha256"]!=models[v][1]["checkpoint_sha256"]:raise ValueError("Changed ablation")
            archive[v]={(r["id"],r["profile"]):r for r in read(path,info)}
    path=folder/(label+".jsonl")
    n=0
    with path.with_suffix(".tmp").open("w") as fp:
        for e,name,ts,obs in eligible_cases(False,ds=="clear"):
            if e["session"]!="261209_S1A2":continue
            tag=key_name(e,name)
            gravity=x1_task(e,name,obs["pose"])[0]
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                key=tag,p
                src=raw.pop(key)
                r=verified.pop(key)
                if src["surface"]!=obs["meta"]["surface"] or src["surface"]!=r["surface"]:raise ValueError("Wrong CAD input")
                budget=r["matched_beam"]
                q=condition(obs,pilot,p)
                parts=proposals(q,8,3)
                paths={}
                for v,(net,_) in models.items():
                    if ds=="fixed":
                        saved=archive[v][key]
                        paths[v]=saved["paths"]["greedy"];paths[v+"_lp"]=saved["paths"]["beam"]
                    else:
                        paths[v]=net.predict(q,parts,1,1)
                        paths[v+"_lp"]=net.predict(q,parts,4,2)[:budget]
                    if len(paths[v+"_lp"])!=budget:raise ValueError("Mismatched beam size")
                geometry(q,sum(paths.values(),[]))
                memo={}
                for v,candidates in paths.items():
                    for c in candidates:
                        a=tuple(c["anchors"])
                        if len(set(a))!=len(p):raise ValueError("Repeated tip")
                        if a not in memo:memo[a]=score(q,a,pilot,c["part"])
                        if "rho" in c and c["rho"]!=memo[a]:raise ValueError("LP mismatch")
                        c["rho"]=memo[a]
                    i=max(range(len(candidates)),key=lambda j:candidates[j]["rho"] if candidates[j]["rho"] is not None else -1.)
                    c=candidates[i]
                    selected=solution(e,ts,q,c,False)
                    r["results"][v]=dict(index=i,unique=True,selected=selected,rho=c["rho"],
                        x1_rho=score(q,c["anchors"],gravity,c["part"]),checked=candidates)
                fp.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
                n+=1
                if n==1 or n%10==0:print(ds,n,tag,p,round(time.monotonic()-start,1),flush=True)
    if n!=108:raise ValueError("Unpaired x1 cases")
    path.with_suffix(".tmp").replace(path)
    save_json(path.with_suffix(".json"),dict(n=n,sha256=digest(path),base=meta["sha256"],
              models={k:v[1]["checkpoint_sha256"] for k,v in models.items()}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--surface",choices=["clear","fixed"],required=True)
    p.add_argument("--models",nargs="+")
    p.add_argument("--label",default="steps")
    opt=p.parse_args()
    generate(opt.surface,opt.models,opt.label)
