"""Independent distributed decoder replay and an additional, system-level comparison.

Use the original bridge's full probability beam over all observed partitions.
Compare the existing T-RO deployed shortlist at the identical number of LP calls.
Keep the network-first evaluation in a separate file.
"""
import json,time,argparse
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from contactnet.teacher import condition,score
from contactnet.decoding import geometry
from .common import RUN,LABELS,digest,save_json
from .condex_original import Original,BRIDGE,verified,compatible
from .condex_predict import OUT,eligible_cases
from .condex_eval import checked_source,aggregate,distinct
from .scenes import key_name
from .gravity import x1_task
from .tables import write_csv
from .infer import solution

def make_candidate(groups,side,ids,lp,cid):
    part=[-1]*12
    for i,group in enumerate(groups):
        for name in group:part[side*6+LABELS.index(name)]=i
    return dict(part=part,anchors=list(ids),log_probability=lp,partition_id=cid)

@torch.inference_mode()
def decode(folder,clear):
    start=time.monotonic()
    _,by,source=checked_source(folder)
    orig=Original("cpu")
    import predict as ref
    if Path(ref.__file__).resolve()!=BRIDGE/"predict.py":raise ValueError("Wrong reference")
    vocab=ref.PartitionVocab.load(verified(BRIDGE/"data/partition_vocab.json","data/partition_vocab.json"))
    net1=ref.Stage1Net(len(vocab))
    net2=ref.Stage2CondNet(vocab,d_pf=11,d_ptf=10)
    for name,module in (("stage1_v11",net1),("stage2_cond_v1",net2)):
        ref.load_weights(verified(BRIDGE/"checkpoints"/name/"best.pt",name),module)
        module.eval()
    if ref.BEAM_WIDTH!=8 or ref.SEED!=17:raise ValueError("Unexpected decoder")
    output=folder/"reference-beam.jsonl"
    total=0
    n_parts=0
    error=[]
    with output.with_suffix(".tmp").open("w") as f:
        for e,n,ts,obs in eligible_cases(False,clear):
            tag=key_name(e,n)
            x=orig.inputs(e,ts[0],obs)
            logits=net1(x["net1"])[0][0]
            torch.testing.assert_close(logits,x["logits"])
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                record=by.pop((tag,p))
                prior=record["methods"]["original"][0]
                classes=sorted(vocab.id_of(g) for g in ref.enumerate_valid(x["info"]["active_units"],"thumb",len(p)))
                pr=logits[classes].log_softmax(0).tolist()
                ranking=sorted(zip(classes,pr),key=lambda a:(-a[1],a[0]))
                if not ranking or int(ranking[0][0])!=prior["partition_id"]:raise ValueError("Net1 mismatch")
                proposals=[]
                for i,(cid,logprior) in enumerate(ranking):
                    groups,counts,_,beam,(greedy,terms)=ref.decode_partition(net2,x["features"],x["info"],vocab.classes[cid],np.zeros(2048,bool))
                    if i==0:
                        direct=make_candidate(groups,x["side"],greedy,logprior+sum(terms),int(cid))
                        if counts!=prior["n_mask"] or any(direct[k]!=prior[k] for k in ("anchors","part","partition_id")):
                            raise ValueError(("Greedy mismatch",tag,p,prior,direct))
                        diff=abs(direct["log_probability"]-prior["log_probability"])
                        if diff>2.e-5:raise ValueError(("Score mismatch",diff))
                        error.append(diff)
                    proposals.extend(make_candidate(groups,x["side"],ids,logprior+sum(terms),int(cid)) for ids,terms in beam)
                proposals.sort(key=lambda c:(-c["log_probability"],c["partition_id"],c["anchors"]))
                row=dict(id=tag,profile=p,greedy=direct,eligible=len(classes),generated=len(proposals),beam=proposals[:8])
                f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
                total+=1;n_parts+=len(classes)
                if total==1 or total%40==0:print(total,n_parts,round(time.monotonic()-start,1),flush=True)
    if by:raise ValueError("Reference coverage")
    output.with_suffix(".tmp").replace(output)
    dep={str(p.relative_to(BRIDGE)):digest(p) for p in [BRIDGE/"predict.py",*sorted((BRIDGE/"models").glob("*.py"))]}
    save_json(output.with_suffix(".json"),dict(adapter=dep,source=source,n=total,classes=n_parts,width=8,
         greedy_agree=len(error),max_logprob_error=max(error),sha256=digest(output)))
    print("Net1 and Net2 reference match",total,n_parts,max(error))

def evaluate(folder):
    config,by,source=checked_source(folder)
    pilot=config["tro"]["task"]
    ref=folder/"reference-beam.jsonl"
    meta=json.loads(ref.with_suffix(".json").read_text())
    if meta["sha256"]!=digest(ref) or source!=meta["source"]:raise ValueError("Stale beam")
    with ref.open() as f:full={(r["id"],r["profile"]):r for r in map(json.loads,f)}
    frozen=RUN/"round/predictions.jsonl"
    if digest(frozen)!=json.loads((frozen.parent/"summary.json").read_text())["sha256"]:raise ValueError("Stale T-RO")
    with frozen.open() as f:deployed={(r["id"],r["profile"]):r for r in map(json.loads,f) if "checked" in r}
    output=folder/"runtime.jsonl"
    trials=[];budget=Counter()
    with output.with_suffix(".tmp").open("w") as fp:
        for e,name,ts,obs in eligible_cases():
            tag=key_name(e,name)
            grav=x1_task(e,name,obs["pose"])[0] if e["session"]=="261209_S1A2" else None
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                q=condition(obs,pilot,p)
                r=by.pop((tag,p));refbeam=full.pop((tag,p));dep=deployed[(tag,p)]
                r.pop("methods")
                limit=len(dep["checked"])
                if not 1<=limit<=len(refbeam["beam"]):raise ValueError("Unmatched budget")
                budget[limit]+=1
                res={}
                def solve(c,task):
                    return score(q,c["anchors"],task,c["part"]) if task and distinct(c) else None
                for m,seq in [("original",refbeam["beam"][:limit]),("tro",dep["checked"])]:
                    geometry(q,seq)
                    checked=[dict(c,rho=solve(c,pilot)) for c in seq]
                    if m=="tro":
                        for a,b in zip(seq,checked,strict=True):
                            if a["rho"]!=b["rho"] and (a["rho"] is None or b["rho"] is None or abs(a["rho"]-b["rho"])>1.e-5):
                                raise ValueError("T-RO solver replay mismatch")
                    best=max(range(limit),key=lambda i:checked[i]["rho"] if checked[i]["rho"] is not None else -1.)
                    for key,i in ((m,0),(m+"_lp",best)):
                        c=checked[i]
                        sol=solution(e,ts,q,c,False)
                        if key=="tro_lp" and [g["anchor"]for g in sol["groups"]]!=[g["anchor"]for g in dep["selected"]["groups"]]:
                            raise ValueError("Deployed prediction mismatch")
                        x1=solve(c,grav)
                        res[key]=dict(selected=sol,index=i,rho=c["rho"],unique=distinct(c),x1_rho=x1)
                        if not i and key==m:res[key]["checked"]=checked
                        trials.append(dict(id=tag,session=e["session"],st=r["st"],target=name,kind=r["kind"],profile=p,
                            method=key,unique=distinct(c),rho=c["rho"],within10=sol["within10"],mean_mm=sol["mean_mm"],max_mm=sol["max_mm"],
                            x1_applicable=grav is not None,x1_rho=x1,limit=limit,index=i))
                fp.write(json.dumps(dict(r,results=res),separators=(",",":"),allow_nan=False)+"\n")
    if full or by:raise ValueError("Missing runtime outputs")
    output.with_suffix(".tmp").replace(output)
    table=aggregate(trials)
    write_csv(folder/"runtime-trials.csv",trials)
    write_csv(folder/"runtime-summary.csv",table)
    save_json(folder/"runtime.json",dict(sha256=digest(output),reference=digest(ref),tro=digest(frozen),lp_budget=budget,
                methods="original=full beam head, tro=quality shortlist head. _lp=best rho at matched LP counts"))
    for a in table:
        if a["session"]==a["kind"]==a["profile"]=="all":print(a)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clear-surface",action="store_true")
    p.add_argument("--reuse",action="store_true")
    args=p.parse_args()
    folder=OUT/("clear" if args.clear_surface else "fixed")
    if not args.reuse:decode(folder,args.clear_surface)
    if not args.clear_surface:evaluate(folder)
