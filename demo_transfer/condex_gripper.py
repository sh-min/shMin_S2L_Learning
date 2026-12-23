"""Same deterministic nearest-site conversion applied to both raw P outputs.

This is an adapter diagnostic. The upstream Net2 has no Robotiq head.
"""
import argparse,json,time
import numpy as np
from collections import Counter
from .common import RUN,DATA,digest,save_json
from .condex_predict import OUT,eligible_cases
from .condex_eval import checked_source,distinct
from .condex_original import compatible
from .scenes import load_sites,get_pair,key_name,observation_pair
from .tables import write_csv
from .infer import solution
from .gravity import x1_task
from contactnet.teacher import score,eligible
from contactnet.pinch import query,task_for
from contactnet.decoding import geometry

def convert(q,c):
    """Convert exactly one predicted point to a G site. Never use physics/test outcomes."""
    ids=c["anchors"]
    if not distinct(c):return None
    pair=q["pinch"]
    sites=pair["anchor"]
    xyz=q["surf"]["xyz"]
    blocked=np.unpackbits(pair["blocked"],axis=1).astype(bool)
    best=None
    for i,source in enumerate(ids):
        rem=ids[:i]+ids[i+1:]
        good=~blocked[:,rem].any(1)&~np.isin(sites,rem)
        valid=np.flatnonzero(good)
        if not len(valid):continue
        shift=np.linalg.norm(xyz[sites[valid]]-xyz[source],axis=1)
        idx=shift.argmin()
        item=(float(shift[idx]),i,int(sites[valid[idx]]))
        if best is None or item<best:best=item
    if best is None:return None
    delta,i,anchor=best
    order=[i]+[k for k in range(len(ids)) if k!=i]
    candidate=dict(part=[order.index(s) if s>=0 else -1 for s in c["part"]],
        anchors=[anchor]+[ids[k] for k in order[1:]],old_index=i,old_anchor=ids[i],move_mm=delta*1000.)
    geometry(q,[candidate])
    for j,idx in enumerate(candidate["anchors"]):
        if not eligible(q,j,candidate["anchors"][:j],candidate["part"])[idx]:
            raise ValueError("Unavailable converted tool")
    return candidate

def main(adaptive=False):
    folder=OUT/("adaptive" if adaptive else "fixed")
    config,by,source=checked_source(folder)
    sites=load_sites()
    path=folder/"converted.jsonl"
    counts=Counter()
    metrics=[]
    with path.with_suffix(".tmp").open("w") as fp:
        for e,name,ts,obs in eligible_cases(adaptive):
            tag=key_name(e,name)
            if adaptive and name=="top":
                _,pair=observation_pair(e,name,ts,sites,True,True)
            else:pair=get_pair(obs,tag,sites)
            task=task_for("hot3d")
            gravity=x1_task(e,name,obs["pose"])[0] if e["session"]=="261209_S1A2" else None
            for p in ("PPP","PPPP"):
                if compatible(ts[0],p)!="eligible":continue
                r=by.pop((tag,p))
                r["profile"]="G"+p[1:]
                if obs["meta"]["surface"]!=r["surface"]:raise ValueError("Surface mismatch")
                q=query(obs,task,r["profile"],pair) if pair is not None else None
                methods=r.pop("methods")
                results={}
                for method in ("original","tro"):
                    c=convert(q,methods[method][0]) if q is not None else None
                    ok=c is not None
                    rho=score(q,c["anchors"],task,c["part"]) if ok else None
                    x1=score(q,c["anchors"],gravity,c["part"]) if ok and gravity else None
                    sel=solution(e,ts,q,c,True) if ok else None
                    counts[method+"_"+("converted" if ok else "no_site")]+=1
                    results[method]=dict(selected=sel,rho=rho,x1_rho=x1,unique=True,conversion=c)
                    metrics.append(dict(id=tag,session=r["session"],st=r["st"],profile=r["profile"],kind=r["kind"],
                        method=method,available=ok,move_mm=c["move_mm"] if ok else None,
                        changed_point=c["old_index"]+1 if ok else None,near=sel["within10"] if ok else False,
                        max_mm=sel["max_mm"] if ok else None,rho=rho,x1_rho=x1))
                fp.write(json.dumps(dict(r,results=results),separators=(",",":"),allow_nan=False)+"\n")
                if len(metrics)%100==0:print(len(metrics)//2,tag,flush=True)
    if by:raise ValueError("Missing hand observations")
    path.with_suffix(".tmp").replace(path)
    write_csv(folder/"conversion.csv",metrics)
    save_json(folder/"converted.json",dict(sha256=digest(path),counts=counts,source=source,
                   description="minimum shift from one P to collision-filtered G, fixed other P locations",
                   site_hash=digest(DATA/"poses.json"),adaptive=adaptive))
    print(counts,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adaptive",action="store_true")
    main(**vars(p.parse_args()))
