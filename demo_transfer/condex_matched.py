"""Controlled Net2 comparison under one sampling and ranking policy.

Freeze ConDexScale's first partition, surface, anchor order, sampling noise,
temperature, extra distance weight, quality network and LP budget for both
conditional point generators. Preserve each model's learned logits and masks.
"""
import argparse,json,time
from collections import Counter
import numpy as np
import torch
from contactnet.decoding import draw,geometry,estimate,select
from contactnet.teacher import group_dist,condition,score
from .common import digest,save_json
from .condex_original import Original,compatible
from .condex_predict import OUT,eligible_cases
from .condex_eval import checked_source,distinct,aggregate
from .infer import model,PATHS,solution
from .scenes import key_name
from .gravity import x1_task
from .tables import write_csv

ARGS=dict(draws=128,seed=3,top=1,temperature=1.15,extra_prior=20.,batch=16)
class OriginalSampler:
    """Adapter implementing the same autoregressive sampler interface as T-RO."""
    def __init__(self,net,features,cid):
        self.net=net
        self.cond,self.z,self.h,self.part,*_=net.encoded(features,cid)
    def prepare(self,q,parts):
        if parts!=[self.part]:raise ValueError("Unmatched conditional partition")
        return dict(rank=torch.zeros(1),dist=torch.as_tensor(group_dist(q,self.part))[None])
    def step(self,z,pid,k,prefix,previous=None):
        lp=self.net.logprobs(self.cond,self.z,self.h,prefix,k)
        if not torch.isfinite(lp).any(1).all():raise ValueError("Empty conditional support")
        return lp,None

def shortlist(net,part,q,scorer,task):
    pool=draw(net,q,[part],**ARGS)
    if not all(c["part"]==part and np.isfinite(c["log_probability"]) for c in pool):raise ValueError("Inconsistent draws")
    geometry(q,pool)
    estimate(q,pool,task,scorer)
    clean=[c for c in pool if distinct(c)]
    if not clean:raise ValueError("No valid draws")
    for j,c in enumerate(pool):c["draw"]=j
    ranked=select(clean,8,4,deduplicate=True)
    return dict(samples=[c["anchors"] for c in pool],unique=len({tuple(sorted(c["anchors"])) for c in clean}),
                ranked=ranked,first=clean[:8])

@torch.inference_mode()
def generate(folder,clear):
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    cfg,by,sig=checked_source(folder)
    orig=Original("cpu")
    net,quality,task=model("round","cpu")
    if cfg["tro"]["sha256"]!=digest(PATHS["round"][0]) or task!=cfg["tro"]["task"]:raise ValueError("Checkpoint changed")
    out=folder/"matched-blind.jsonl"
    n=0
    with out.with_suffix(".tmp").open("w") as f:
        for e,name,ts,obs in eligible_cases(False,clear):
            tag=key_name(e,name)
            x=orig.inputs(e,ts[0],obs)
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                rec=by.pop((tag,p))
                q=condition(obs,task,p)
                frozen=rec["methods"]["original"][0]
                cid=orig.partitions(x,len(p))[0][0]
                if cid!=frozen["partition_id"]:raise ValueError("Net1 mismatch")
                original=OriginalSampler(orig,x,cid)
                if original.part!=frozen["part"] or obs["meta"]["surface"]!=rec["surface"]:
                    raise ValueError("Condition mismatch")
                # Replay both top-1 paths to catch a different checkpoint or ordering.
                for method,c in [("original",orig.decode(x,cid)[0]),("tro_net2",net.predict(q,[original.part],1,1)[0])]:
                    if c["anchors"]!=rec["methods"][method][0]["anchors"]:raise ValueError(("Greedy replay",tag,p,method))
                blind={}
                for m,decoder in [("original",original),("tro",net)]:
                    blind[m]=shortlist(decoder,original.part,q,quality,task)
                budget=min(len(a["ranked"]) for a in blind.values())
                record=dict(id=tag,profile=p,blind=blind,budget=budget,partition=cid)
                f.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
                n+=1
                if n==1 or n%20==0:print(n,tag,p,budget,round(time.monotonic()-start,2),flush=True)
            f.flush()
    if by:raise ValueError("Missing queries")
    out.with_suffix(".tmp").replace(out)
    save_json(out.with_suffix(".json"),dict(sha256=digest(out),condition=sig,n=n,args=ARGS,selection_penalty=4.,
        quality_sha256=digest(PATHS["round"][1]),nominal_lp=8,seconds=time.monotonic()-start))

def evaluate(folder,clear):
    cfg,by,sig=checked_source(folder)
    pilot=cfg["tro"]["task"]
    path=folder/"matched-blind.jsonl"
    meta=json.loads(path.with_suffix(".json").read_text())
    if digest(path)!=meta["sha256"] or sig!=meta["condition"]:raise ValueError("Stale blind generation")
    with path.open() as f:proposed={(r["id"],r["profile"]):r for r in map(json.loads,f)}
    table=[];counts=Counter()
    out=folder/"matched.jsonl"
    with out.with_suffix(".tmp").open("w") as f:
        for e,name,ts,obs in eligible_cases(False,clear):
            tag=key_name(e,name)
            task=x1_task(e,name,obs["pose"])[0] if e["session"]=="261209_S1A2" else None
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                rec=by.pop((tag,p));blind=proposed.pop((tag,p))
                group=rec.pop("methods")["original"][0]["part"]
                q=condition(obs,pilot,p);budget=blind["budget"]
                counts[budget]+=1
                results={}
                memo={}
                def lp(c,gravity=False):
                    key=gravity,tuple(c["anchors"])
                    if key not in memo:memo[key]=score(q,c["anchors"],task if gravity else pilot,group)
                    return memo[key]
                for m,r in blind["blind"].items():
                    for order in ("first","ranked"):
                        chosen=r[order][:budget]
                        if len(chosen)!=budget or any(c["part"]!=group or "rho" in c for c in chosen):raise ValueError("Invalid shared sample")
                        checked=[dict(c,rho=lp(c)) for c in chosen]
                        best=max(range(len(checked)),key=lambda j:checked[j]["rho"] if checked[j]["rho"] is not None else -1.)
                        for label,i in ([(m+"_random",best)] if order=="first" else [(m,0),(m+"_lp",best)]):
                            c=checked[i];selected=solution(e,ts,q,c,False)
                            full=lp(c,True) if task else None
                            results[label]=dict(rho=c["rho"],index=i,selected=selected,unique=True,x1_rho=full)
                            if label==m:results[label]["checked"]=checked
                            table.append(dict(method=label,id=tag,session=e["session"],st=rec["st"],target=name,
                                kind=rec["kind"],profile=p,rho=c["rho"],within10=selected["within10"],unique=True,
                                mean_mm=selected["mean_mm"],max_mm=selected["max_mm"],x1_applicable=task is not None,x1_rho=full,
                                budget=budget,unique_samples=r["unique"],draw=c["draw"]))
                f.write(json.dumps(dict(rec,results=results),separators=(",",":"),allow_nan=False)+"\n")
    if by or proposed:raise ValueError("Missing outputs")
    out.with_suffix(".tmp").replace(out)
    stats=aggregate(table)
    save_json(out.with_suffix(".json"),dict(sha256=digest(out),source=digest(path),lp_budget=counts))
    write_csv(folder/"matched-summary.csv",stats)
    write_csv(folder/"matched-trials.csv",table)
    for r in stats:
        if r["kind"]==r["profile"]==r["session"]=="all":print(r["method"],r["n"],r["feasible"],r["near_feasible"],r["avg_rho"],r["median_max_mm"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clear-surface",action="store_true")
    p.add_argument("--reuse",action="store_true")
    args=p.parse_args()
    folder=OUT/("clear" if args.clear_surface else "fixed")
    if not args.reuse:generate(folder,args.clear_surface)
    evaluate(folder,args.clear_surface)
