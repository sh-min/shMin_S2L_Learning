"""Swap learned partition scores while keeping the point decoder fixed.

For the two T-RO checkpoints that differ by partition physics, separate the
effects of choosing groups from changes to the end-to-end trained decoder.
Keep the original number of LP checks for each comparison. No refitting.
"""
import argparse
from collections import defaultdict
import json
from statistics import fmean
import time
import torch
from contactnet.model import ContactNet
from contactnet.teacher import condition,proposals,score
from contactnet.decoding import geometry
from .architecture import queries,load,OUT,output_file,config
from .architecture_table import choose
from .condex_tables import read
from .common import save_json,digest
from .tables import write_csv

class Reordered:
    def __init__(self,net,state,rank):
        self.state=dict(state,rank=rank)
        self.step=net.step
    def prepare(self,q,parts):return self.state
    predict=ContactNet.predict

def valid_observations(ds,name):
    path=output_file(name,ds)
    info=json.loads(path.with_suffix(".json").read_text())
    by={(r["id"],r["profile"]):r for r in read(path,info)}
    return by,info

@torch.inference_mode()
def run(ds):
    start=time.monotonic()
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    saved={};nets={};sources={}
    for variant in ("ahead","prn_stats"):
        net,meta=load(variant)
        saved[variant],stamp=valid_observations(ds,variant)
        if stamp["checkpoint_sha256"]!=meta["checkpoint_sha256"]:raise ValueError("Changed weights")
        sources[variant]=stamp["sha256"]
        nets[variant]=net
    task=config()["task"]
    out=OUT/(ds+"-swap.jsonl")
    n=0
    with out.with_suffix(".tmp").open("w") as fp:
        for tag,block,kind,p,obs,ref in queries(ds):
            q=condition(obs,task,p)
            parts=proposals(q,8,3)
            old={k:v.pop((tag,p)) for k,v in saved.items()}
            budget=old["ahead"]["budget"]
            if budget!=old["prn_stats"]["budget"]:raise ValueError("Paired counts changed")
            z={k:net.prepare(q,parts) for k,net in nets.items()}
            ranks={k:v["rank"] for k,v in z.items()}
            net=nets["prn_stats"]
            net.partition_mechanics=False
            try:ranks["disabled"]=net.prepare(q,parts)["rank"]
            finally:net.partition_mechanics=True
            memo={}
            decisions=[]
            for decoder,base in nets.items():
                for selector,rank in ranks.items():
                    if selector=="disabled" and decoder!="prn_stats":continue
                    predictor=Reordered(base,z[decoder],rank)
                    for policy,beam,top in (("greedy",1,1),("beam",4,2)):
                        vals=predictor.predict(q,parts,beam,top)[:budget]
                        if (beam>1 and len(vals)!=budget) or not vals:raise ValueError("Empty shortlist")
                        if selector==decoder and [(c["part"],c["anchors"]) for c in vals]!=[(c["part"],c["anchors"]) for c in old[decoder]["paths"][policy]]:
                            raise ValueError("Self replay mismatch")
                        decisions.append((decoder,selector,policy,vals))
            geometry(q,[v for _,_,_,vs in decisions for v in vs])
            row=dict(id=tag,profile=p,cluster=block,kind=kind,n_partitions=len(parts),checks=budget,choices=[])
            for dec,sel,mode,vals in decisions:
                for c in vals:
                    ids=tuple(c["anchors"])
                    if ids not in memo:memo[ids]=score(q,ids,task,c["part"])
                    c["rho"]=memo[ids]
                best=choose(vals)
                if sel==dec and best["rho"]!=choose(old[dec]["paths"][mode])["rho"]:raise ValueError("Stale LP")
                row["choices"].append(dict(decoder=dec,partition=sel,policy=mode,part=best["part"],anchors=best["anchors"],
                    max_mm=best["max_distance_mm"],rho=best["rho"]))
            n+=1
            fp.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
            if n==1 or n%50==0:print(ds,n,round(time.monotonic()-start,1),flush=True)
    if any(saved.values()):raise ValueError("Unpaired observations")
    out.with_suffix(".tmp").replace(out)
    save_json(out.with_suffix(".json"),dict(sha256=digest(out),n=n,sources=sources))

def summarize(ds):
    out=OUT/(ds+"-swap.jsonl")
    groups=defaultdict(list);effect=defaultdict(list)
    for r in read(out,json.loads(out.with_suffix(".json").read_text())):
        for v in r["choices"]:
            for k in ("all",r["kind"]):
                for p in ("all",r["profile"]):groups[k,p,v["policy"],v["partition"],v["decoder"]].append(v)
        for mode in ("greedy","beam"):
            # The two orders of changing factors are equally weighted.
            val={(v["partition"],v["decoder"]):v["rho"] or 0. for v in r["choices"] if v["policy"]==mode}
            a,b="ahead","prn_stats"
            group=((val[b,a]-val[a,a])+(val[b,b]-val[a,b]))*.5
            decoder=((val[a,b]-val[a,a])+(val[b,b]-val[b,a]))*.5
            total=val[b,b]-val[a,a]
            if abs(group+decoder-total)>1e-8:raise ValueError("Effect sum")
            for k in ("all",r["kind"]):
                for p in ("all",r["profile"]):effect[k,p,mode].append((total,group,decoder))
    stats=[]
    for (k,p,mode,partition,decoder),rows in sorted(groups.items()):
        d=dict(dataset=ds,kind=k,profile=p,policy=mode,selector=partition,decoder=decoder,n=len(rows),
               rho=fmean(c["rho"] or 0. for c in rows),feasible=sum(c["rho"] is not None for c in rows),
               near=sum(c["rho"] is not None and c["max_mm"]<=10 for c in rows))
        stats.append(d)
        if k==p=="all":print(ds,mode,partition,decoder,d["n"],round(d["rho"],4),d["feasible"],d["near"])
    result=[]
    for (k,p,mode),arr in sorted(effect.items()):
        total,selection,decoder=map(fmean,zip(*arr))
        result.append(dict(dataset=ds,kind=k,profile=p,policy=mode,n=len(arr),delta=total,selection=selection,decoder=decoder))
    write_csv(OUT/(ds+"-swap.csv"),stats)
    write_csv(OUT/(ds+"-swap-effects.csv"),result)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",required=True,choices=["fixed","hot3d_val"])
    parser.add_argument("--reuse",action="store_true")
    a=parser.parse_args()
    if not a.reuse:run(a.dataset)
    summarize(a.dataset)
