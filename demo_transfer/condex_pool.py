"""Audit the full pool after freezing the 8-check comparison.

This is a diagnostic search ceiling over 128 samples, not an eight-check
prediction. All signs, positions and profiles are identical to matched.jsonl.
"""
import json,time
from collections import defaultdict
from statistics import fmean
import numpy as np
from scipy.spatial.distance import cdist
from contactnet.teacher import rho
from .condex_tables import BASE,read
from .common import DATA,PARTS,digest,save_json
from .tables import write_csv

def score_pool(surface="fixed"):
    folder=BASE/surface
    if surface not in ("fixed","clear"):raise ValueError("Unknown surface")
    cfg=json.loads((folder/"config.json").read_text())
    pilot=cfg["tro"]["task"]
    baseline=json.loads((folder/"matched.json").read_text())
    blind=json.loads((folder/"matched-blind.json").read_text())
    if baseline["source"]!=blind["sha256"]:raise ValueError("Stale matched results")
    refs=read(folder/"matched.jsonl",baseline)
    guesses=read(folder/"matched-blind.jsonl",blind)
    clouds={}
    for name in ("leg","top"):
        p=DATA/("objects" if surface=="fixed" else "tip_clear")/f"obj_{PARTS[name]:06d}.npz"
        with np.load(p) as z:clouds[name]=z["object_xyz"],z["object_normal"],z["mesh_centroid"]
    lookup={}
    for seq in json.loads((DATA/"index.json").read_text())["sequences"]:
        for event in json.loads((DATA/(seq["name"]+".json")).read_text())["frames"]:
            if event["session"].endswith("S2"):continue
            for t in event["targets"]:lookup[event["id"]+"_"+t["name"]]=t
    start=time.monotonic()
    output=folder/"pool.jsonl"
    memo={}
    rejected=[]
    with output.with_suffix(".tmp").open("w") as f:
        for num,(r,a) in enumerate(zip(refs,guesses,strict=True),1):
            p=r["profile"];tag=r["id"]
            if (tag,p)!=(a["id"],a["profile"]) or a["budget"]!=8:raise ValueError("Unexpected sample count")
            kind=r["kind"]
            pos,norm,center=clouds[kind]
            t=lookup[tag]
            outs={}
            group=None
            for name,item in a["blind"].items():
                ids=np.array(item["samples"])
                if ids.shape!=(128,len(p)):raise ValueError("Invalid draw count")
                part=item["ranked"][0]["part"]
                if group is not None and group!=part:raise ValueError("Unmatched groups")
                group=part
                belong=np.array(part)[t["slot_ids"]]
                dist=np.stack([cdist(pos+center,np.array(t["surface_mesh_m"])[belong==j]).min(1)*1000 for j in range(len(p))])
                mm=dist[np.arange(len(p)),ids].max(1)
                margins=[]
                for j,anchors in enumerate(ids):
                    if len(set(anchors))!=len(p):
                        rejected.append(dict(id=tag,profile=p,method=name,draw=j,indices=anchors.tolist()))
                        margins.append(None)
                        continue
                    key=kind,tuple(anchors.tolist())
                    if key not in memo:memo[key]=rho(pos[anchors],norm[anchors],p,[None]*len(p),pilot)
                    margins.append(memo[key])
                top=r["results"][name]["checked"]
                for c in top:
                    j=c["draw"]
                    if c["anchors"]!=ids[j].tolist():raise ValueError("Lost draw indices")
                    if abs(c["max_distance_mm"]-mm[j])>.001:raise ValueError("Distance mismatch")
                    if c["rho"]!=margins[j]:raise ValueError("Rho mismatch")
                outs[name]=dict(rho=margins,max_mm=mm.tolist(),rank=[c["draw"] for c in top],unique=item["unique"])
            rec=dict(id=tag,profile=p,session=r["session"],kind=kind,results=outs)
            f.write(json.dumps(rec,separators=(",",":"),allow_nan=False)+"\n")
            if num==1 or num%20==0:
                f.flush();print(num,len(memo),round(time.monotonic()-start,1),flush=True)
    output.with_suffix(".tmp").replace(output)
    save_json(output.with_suffix(".json"),dict(sha256=digest(output),verified=baseline["sha256"],unique=len(memo),
                draws=128,seconds=time.monotonic()-start,repeated_indices=rejected))

def aggregate(surface="fixed"):
    folder=BASE/surface
    groups=defaultdict(list)
    for r in read(folder/"pool.jsonl",json.loads((folder/"pool.json").read_text())):
        for m,values in r["results"].items():
            for policy,size in [("draw",s) for s in (1,4,8,16,32,64,128)]+[("quality",s) for s in (1,4,8)]:
                indices=range(size) if policy=="draw" else values["rank"][:size]
                for threshold in (None,10,20):
                    good=[j for j in indices if values["rho"][j] is not None and
                            (threshold is None or values["max_mm"][j]<=threshold)]
                    best=max(good,key=values["rho"].__getitem__) if good else None
                    fields=(best is not None,values["rho"][best] if best is not None else 0.,
                            best is not None and values["max_mm"][best]<=10)
                    for p in ("all",r["profile"]):
                        for k in ("all",r["kind"]):groups[k,p,m,policy,size,threshold].append(fields)
    table=[]
    for (k,p,m,policy,size,threshold),values in groups.items():
        ok,margin,close=zip(*values)
        rec=dict(kind=k,profile=p,method=m,order=policy,limit_mm=threshold,checks=size,n=len(ok),
                 available=sum(ok),near_support=sum(close),avg_rho=fmean(margin))
        if k==p=="all" and size in (8,128) and threshold in (None,10):print(m,policy,size,threshold,sum(ok),sum(close),round(rec["avg_rho"],4))
        table.append(rec)
    write_csv(folder/"pool-curve.csv",table)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--surface",choices=["fixed","clear"],default="fixed")
    p.add_argument("--reuse",action="store_true")
    opts=p.parse_args()
    if not opts.reuse:score_pool(opts.surface)
    aggregate(opts.surface)
